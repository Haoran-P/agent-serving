"""Regression unit tests for A800 probes, engine shims, adapters, model_profile, and engine_manager fixes."""
from __future__ import annotations

import asyncio
import atexit
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import threading
import time
import types
from typing import Any
import unittest
from unittest import mock

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.harness.adapters.base import (
    VllmEngineAdapter,
    compute_prometheus_deltas,
    default_omp_num_threads,
    parse_prometheus_sample,
)
from bench.harness.adapters import lmdeploy_adapter, sglang_adapter, trtllm_adapter
from bench.harness.engine_manager import EngineManager, values_from_metrics
from bench.model_profile import QWEN36_DEFAULT_PROFILE, profile_from_hf_config_dict, resolve_model_profile
from bench.probes.moe_probe_core import (
    STAGE_RING_DEPTH,
    ZeroCopyMoEProbeCore,
    _fill_deterministic_fallback,
    clamp_replay_max_tokens,
    extract_turn_valid_len,
    fill_moe_replay_stage_slice,
)


def _load_module(rel_path: str, mod_name: str, env_patch: dict[str, str] | None = None) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(REPO_ROOT / rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, env_patch or {}, clear=False):
        spec.loader.exec_module(mod)
    return mod


def _trigger_finder(finder: Any, fullname: str, fake_mod: Any) -> None:
    dummy_loader = types.SimpleNamespace(exec_module=lambda m: None)
    dummy_spec = types.SimpleNamespace(loader=dummy_loader)
    with mock.patch.object(sys, "meta_path", [finder, types.SimpleNamespace(find_spec=lambda *a: dummy_spec)]):
        sp_obj = finder.find_spec(fullname, None)
    assert sp_obj is not None, f"Finder did not match {fullname}"
    sp_obj.loader.exec_module(fake_mod)


class _DummyMgr:
    def __init__(
        self,
        run_dir: Path,
        profile: Any = QWEN36_DEFAULT_PROFILE,
        *,
        tp_size: int = 1,
        extra: list[str] | None = None,
        max_model_len: int = 65536,
        engram_offload: str | None = None,
    ) -> None:
        self.run_dir = run_dir
        self.model_path = Path("/tmp/dummy_model")
        self.model_id = "Qwen3.6-35B-A3B"
        self.model_profile = profile
        self.vllm_host = "127.0.0.1"
        self.vllm_port = 18220
        self.max_model_len = max_model_len
        self.max_num_seqs = 48
        self.max_num_batched_tokens = 8192
        self.gpu_memory_utilization = None
        self.extra_vllm_args = list(extra or [])
        self.tp_size = tp_size
        self.engram_offload = engram_offload if engram_offload is not None else profile.default_engram_offload
        self.cuda_visible_devices = "GPU-test-0"
        self.gpu_info = {"gpu_index": 0, "gpu_uuid": "GPU-test-0", "gpu_name": "NVIDIA A800 80GB PCIe"}


def _make_bundle(tdir: Path, *, cid: str = "chatcmpl-t0__turn0", p_rec: int = 6, c_len: int = 4, L: int = 3, K: int = 4, E: int = 32, valid_len: int | None = None) -> tuple[list[int], list[int], np.ndarray]:
    exp_X = list(range(100, 100 + p_rec))
    exp_Y = list(range(500, 500 + c_len))
    total = p_rec + c_len
    arr = np.arange(total * L * K, dtype=np.int32).reshape(total, L, K) % E
    arr = arr.astype(np.uint8)
    wt_entry: dict[str, Any] = {"X": exp_X, "Y": exp_Y, "completion_tokens": c_len}
    if valid_len is not None:
        wt_entry["valid_len"] = valid_len
    (tdir / "worker_tokens.pkl").write_bytes(pickle.dumps({cid: wt_entry}))
    (tdir / "turn_output_lens.json").write_text(
        json.dumps({cid: {"completion_tokens": c_len, "stopped_by_eos": False, "worker_sampled_len": c_len}}),
        encoding="utf-8",
    )
    np.save(tdir / "dense_experts.npy", arr)
    (tdir / "dense_offsets.json").write_text(json.dumps({cid: [0, total]}), encoding="utf-8")
    return exp_X, exp_Y, arr


class TestClampAndFallbackAndValidLen(unittest.TestCase):
    def test_clamp_replay_max_tokens_all_copies(self) -> None:
        from bench.probes.vllm_waveform_v3 import serving_probe

        v_mod = _load_module("bench/probes/vllm_shim/sitecustomize.py", "_paf_vllm_shim", {"BENCH_VLLM_REPLAY_SHIM_ACTIVE": "0"})
        s_mod = _load_module("bench/probes/sglang_shim/sitecustomize.py", "_paf_sglang_shim", {"BENCH_SGLANG_SHIM_ACTIVE": "0"})
        l_mod = _load_module("bench/probes/lmdeploy_shim/sitecustomize.py", "_paf_lmd_shim", {"BENCH_LMDEPLOY_SHIM_ACTIVE": "0"})
        t_mod = _load_module("bench/probes/trtllm_shim/sitecustomize.py", "_paf_trt_shim", {"BENCH_TRTLLM_SHIM_ACTIVE": "0"})

        fns = [
            clamp_replay_max_tokens,
            serving_probe._clamp_replay_max_tokens,
            v_mod._clamp_replay_max_tokens,
            s_mod._clamp_replay_max_tokens,
            l_mod._clamp_replay_max_tokens,
            t_mod._clamp_replay_max_tokens,
        ]
        for fn in fns:
            self.assertEqual(fn(200, 65535, 65536), 1)
            self.assertEqual(fn(200, 65536, 65536), 0)
            self.assertEqual(fn(200, 65537, 65536), 0)
            self.assertEqual(fn(0, 100, 65536), 1)

    def test_fill_deterministic_fallback_includes_layer_stride(self) -> None:
        stage = np.zeros((2, 4, 4), dtype=np.uint8)
        _fill_deterministic_fallback(stage, 0, 2, 10, 4, 4, 256, np.uint8)
        for t in range(2):
            for lid in range(4):
                for k in range(4):
                    self.assertEqual(int(stage[t, lid, k]), ((10 + t) * 13 + lid * 7 + k) % 256)

    def test_fill_moe_replay_stage_slice_valid_len(self) -> None:
        L, K, E = 2, 4, 64
        dense = np.full((20, L, K), 7, dtype=np.uint8)
        stage = np.zeros((12, L, K), dtype=np.uint8)

        # Override fast path: seq_cap=20, valid_len=12 -> reads [10..15) => 2 direct + 3 fallback
        fb, pre_a, dec_a = fill_moe_replay_stage_slice(
            stage_np=stage,
            dense=dense,
            base_off=0,
            seq_cap=20,
            pos0=10,
            s_tok=5,
            r0=0,
            packed_np_dtype=np.uint8,
            num_layers=L,
            top_k=K,
            num_experts=E,
            prompt_replay_mode="override",
            valid_len=12,
        )
        self.assertEqual((fb, pre_a, dec_a), (3, 0, 0))
        self.assertTrue((stage[:2] == 7).all())

        # Live path with p_actual != p_rec: p_rec=10, p_actual=12, seq_cap=20, valid_len=13 -> decode [12..17) maps to moe [10..15) => 3 direct + 2 fallback
        fb2, pre_a2, dec_a2 = fill_moe_replay_stage_slice(
            stage_np=stage,
            dense=dense,
            base_off=0,
            seq_cap=20,
            pos0=12,
            s_tok=5,
            r0=0,
            packed_np_dtype=np.uint8,
            num_layers=L,
            top_k=K,
            num_experts=E,
            prompt_replay_mode="live",
            p_rec=10,
            p_actual=12,
            valid_len=13,
        )
        self.assertEqual((fb2, pre_a2, dec_a2), (2, 0, 3))

        # Live path with valid_len < p_rec: p_rec=10, p_actual=12, valid_len=8 -> prefill [6..10) => 2 direct + 2 fallback
        fb3, pre_a3, dec_a3 = fill_moe_replay_stage_slice(
            stage_np=stage,
            dense=dense,
            base_off=0,
            seq_cap=20,
            pos0=6,
            s_tok=4,
            r0=0,
            packed_np_dtype=np.uint8,
            num_layers=L,
            top_k=K,
            num_experts=E,
            prompt_replay_mode="live",
            p_rec=10,
            p_actual=12,
            valid_len=8,
        )
        self.assertEqual((fb3, pre_a3, dec_a3), (2, 0, 0))

    def test_extract_turn_valid_len(self) -> None:
        self.assertEqual(extract_turn_valid_len([0, 20, 15]), 15)
        self.assertEqual(extract_turn_valid_len({"offset": 0, "len": 20, "valid_len": 14}), 14)
        self.assertEqual(extract_turn_valid_len([0, 20], wt_rec={"moe_valid_len": 13}), 13)
        self.assertEqual(extract_turn_valid_len([0, 20], lens_rec={"valid_len": 12}), 12)
        self.assertIsNone(extract_turn_valid_len([0, 20]))


class TestProbeCoreBranchlessMaskRingsAndRollback(unittest.TestCase):
    def _exercise_unmatched_mask(self, device: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cid = "chatcmpl-m0__turn0"
            exp_X, exp_Y, dense = _make_bundle(tdir, cid=cid, p_rec=6, c_len=4, L=3, K=4, E=32, valid_len=8)
            env = {
                "MOE_PROBE_MODE": "replay_moe",
                "MOE_PROMPT_REPLAY_MODE": "live",
                "MOE_TRACE_DIR": str(tdir),
                "MOE_MAX_ROWS": "32",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                core = ZeroCopyMoEProbeCore(
                    engine_name="sglang",
                    device=device,
                    num_layers=3,
                    top_k=4,
                    num_experts=32,
                    pad_expert_mode="valid_template",
                )
                try:
                    self.assertFalse(hasattr(core, "moe_pad_template"))
                    self.assertEqual(len(core._stage_u8_ring), STAGE_RING_DEPTH)
                    self.assertEqual(len(core._unmatched_mask_stage_ring), STAGE_RING_DEPTH)
                    self.assertIsNotNone(core._unmatched_mask_gpu)

                    core.resolve_and_admit_request("r0", exp_X, explicit_canonical_rid=cid)
                    # Run 6 steps (> STAGE_RING_DEPTH) alternating matched-only and mixed matched+unmatched
                    for step_i in range(6):
                        if step_i % 2 == 0:
                            slices = [(cid, 0, 6, 0, 6), (None, 0, 2, 6, 8)]
                            n_tok = 8
                        else:
                            slices = [(cid, 0, 6, 0, 6)]
                            n_tok = 6
                        core.on_step_begin(slices, n_tok, num_padded=12)
                        native = torch.full((12, 4), 29, dtype=torch.int32, device=device)
                        out = core.record_or_replay_layer_topk(1, native)
                        if device.startswith("cuda"):
                            torch.cuda.synchronize()
                        exp_matched = torch.from_numpy(dense[:6, 1, :].astype(np.int32)).to(device)
                        self.assertTrue(torch.equal(out[:6], exp_matched))
                        if step_i % 2 == 0:
                            self.assertTrue(torch.equal(out[6:8], native[6:8]))
                        else:
                            self.assertFalse(bool(core._unmatched_mask_gpu[:12].any().item()))

                    # Test valid_len=8 clamping via bundle: pos0=6, s_tok=4 -> 2 direct + 2 fallback
                    core.on_step_begin([(cid, 6, 4, 0, 4)], 4, num_padded=8)
                    self.assertEqual(core.replay_moe_fallback_rows, 2)
                    self.assertEqual(core.replay_moe_total_tokens, 3 * 8 + 3 * 6 + 4)

                    # Test output overrun tracking
                    for _ in range(len(exp_Y)):
                        core.apply_sampled_tokens_hook([cid], torch.tensor([0], dtype=torch.int64, device=device))
                    core.apply_sampled_tokens_hook([cid], torch.tensor([0], dtype=torch.int64, device=device))
                    self.assertEqual(core.output_overrun_tokens, 1)

                    audit = core.build_replay_audit_dict()
                    self.assertEqual(audit["replay_moe_total_tokens"], 46)
                    self.assertEqual(audit["output_overrun_tokens"], 1)
                finally:
                    core.flush_audit()

    def test_unmatched_mask_cpu(self) -> None:
        self._exercise_unmatched_mask("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_unmatched_mask_cuda(self) -> None:
        self._exercise_unmatched_mask("cuda:0")

    def test_replay_non_moe_skips_moe_buffers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            _make_bundle(tdir)
            with mock.patch.dict(
                os.environ,
                {"MOE_PROBE_MODE": "replay_non_moe", "MOE_TRACE_DIR": str(tdir), "MOE_MAX_ROWS": "32"},
                clear=False,
            ):
                core = ZeroCopyMoEProbeCore(engine_name="sglang", device="cpu", num_layers=3, top_k=4, num_experts=32)
                try:
                    self.assertFalse(core._moe_buffers_allocated)
                    self.assertIsNone(core.moe_static_buf)
                    self.assertIsNone(core.moe_gpu_u8_scratch)
                    self.assertEqual(core._stage_u8_ring, [])
                finally:
                    core.flush_audit()

    def test_stage_and_copy_token_overrides_grows_past_4096_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cid = "chatcmpl-rb__turn0"
            exp_X, exp_Y, _ = _make_bundle(tdir, cid=cid, p_rec=5, c_len=5)
            with mock.patch.dict(
                os.environ,
                {"MOE_PROBE_MODE": "replay_non_moe", "MOE_PROMPT_REPLAY_MODE": "live", "MOE_TRACE_DIR": str(tdir)},
                clear=False,
            ):
                core = ZeroCopyMoEProbeCore(engine_name="sglang", device="cpu")
                try:
                    # Dynamic growth > 4096
                    n_ov = 5000
                    idx_t, val_t = core.stage_and_copy_token_overrides("cpu", torch.int32, list(range(n_ov)), list(range(10, 10 + n_ov)))
                    self.assertEqual(idx_t.shape[0], n_ov)
                    self.assertEqual(val_t.dtype, torch.int32)
                    self.assertEqual(int(val_t[-1].item()), 5009)
                    self.assertGreaterEqual(int(core._pin_tok_ring[0].shape[0]), n_ov)

                    # Preemption cursor rollback
                    core.resolve_and_admit_request("r0", exp_X, explicit_canonical_rid=cid)
                    core._replay_y_cursor[cid] = 3
                    # Prompt-only re-entry (is_resumed=False) preserves cursor=3
                    core.resolve_and_admit_request("r0_re", exp_X, explicit_canonical_rid=cid, is_resumed=False)
                    self.assertEqual(core._replay_y_cursor[cid], 3)
                    # Resume with 1 committed token rolls back 3 -> 1
                    core.resolve_and_admit_request("r0_res1", exp_X + exp_Y[:1], explicit_canonical_rid=cid)
                    self.assertEqual(core._replay_y_cursor[cid], 1)
                    # Explicit is_resumed=True with 0 committed tokens rolls back 1 -> 0
                    core.resolve_and_admit_request("r0_res0", exp_X, explicit_canonical_rid=cid, is_resumed=True)
                    self.assertEqual(core._replay_y_cursor[cid], 0)
                finally:
                    core.flush_audit()


class TestServingProbeAndShims(unittest.TestCase):
    def test_serving_probe_header_allowlist_and_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            http_trace = tdir / "http.jsonl"
            mod = _load_module(
                "bench/probes/vllm_waveform_v3/serving_probe.py",
                "_paf_sp",
                {"MOE_PROBE_MODE": "record_solo", "MOE_TRACE_DIR": str(tdir), "AGENT_HTTP_TRACE": str(http_trace)},
            )

            async def _fake_app(scope, receive, send):
                await send({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": b'{"id":"chatcmpl-1"}', "more_body": False})

            with mock.patch.dict(os.environ, {"AGENT_HTTP_TRACE": str(http_trace)}, clear=False):
                mw = mod.ChatTiming(_fake_app)
            scope = {
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "headers": [
                    (b"x-task-id", b"t1"),
                    (b"x-request-id", b"r1"),
                    (b"x-branch-idx", b"2"),
                    (b"content-type", b"application/json"),
                ],
            }

            async def _recv():
                return {"type": "http.request", "body": b"{}", "more_body": False}

            async def _send(msg):
                pass

            asyncio.run(mw(scope, _recv, _send))
            rec = json.loads((tdir / "http_turns.jsonl").read_text(encoding="utf-8").strip())
            self.assertEqual(rec["headers"].get("x-branch-idx"), "2")

            # _force_sampling_params_len respects 0 budget
            sp = types.SimpleNamespace(max_tokens=99, min_tokens=0, ignore_eos=False, stop=[], stop_token_ids=[])
            mod._force_sampling_params_len(sp, {"completion_tokens": 50, "stopped_by_eos": False}, max_tokens_budget=0)
            self.assertEqual(sp.max_tokens, 0)

    def test_lmdeploy_shim_reset_cache_and_skip_tolist(self) -> None:
        mod = _load_module("bench/probes/lmdeploy_shim/sitecustomize.py", "_paf_lmd2", {"BENCH_LMDEPLOY_SHIM_ACTIVE": "0"})
        captured_mw: list[Any] = []

        class _FakeApp:
            def add_middleware(self, cls):
                captured_mw.append(cls)

        fake_api = types.SimpleNamespace(mount_metrics=lambda app, cfg: app)
        saved_meta = list(sys.meta_path)
        try:
            with mock.patch.dict(os.environ, {"MOE_PROBE_MODE": "off"}, clear=False):
                mod._install_lmdeploy_lazy_hooks()
                finder = sys.meta_path[0]
                _trigger_finder(finder, "lmdeploy.serve.openai.api_server", fake_api)
                app = _FakeApp()
                fake_api.mount_metrics(app, None)
                mw = captured_mw[0](lambda *a: None)
                msgs: list[dict[str, Any]] = []

                async def _send(m):
                    msgs.append(m)

                asyncio.run(mw({"type": "http", "method": "POST", "path": "/__bench_reset_cache"}, None, _send))
                self.assertEqual(msgs[0]["status"], 500)
                body = json.loads(msgs[1]["body"].decode("utf-8"))
                self.assertFalse(body["ok"])
                self.assertIn("block_trie", body["error"])

                # Verify history_cache.tolist() is skipped once sid is admitted
                class _FakeInputsMaker:
                    def _make_forward_inputs(self, prefill, enable_empty=False):
                        return self._payload

                class _FakeModelAgent:
                    def build_graph_runner(self, *a, **kw):
                        return None
                    def warmup(self, *a, **kw):
                        return None
                    async def _async_step(self, *a, **kw):
                        return "ok"
                    async def _async_model_forward(self, inp, *a, **kw):
                        return "fwd"
                    async def async_sampling_logits(self, *a, **kw):
                        return None, None, None, None

                _trigger_finder(finder, "lmdeploy.pytorch.engine.inputs_maker", types.SimpleNamespace(InputsMakerAsync=_FakeInputsMaker))
                _trigger_finder(finder, "lmdeploy.pytorch.engine.model_agent.agent", types.SimpleNamespace(BaseModelAgent=_FakeModelAgent))

                ma = _FakeModelAgent()
                ma.device = "cpu"
                ma.build_graph_runner()
                im = _FakeInputsMaker()

                class _SpyHist:
                    def __init__(self) -> None:
                        self.calls = 0
                    def __len__(self) -> int:
                        return 3
                    def __getitem__(self, s):
                        return self
                    def tolist(self):
                        self.calls += 1
                        return [1, 2, 3]

                spy = _SpyHist()
                seq = types.SimpleNamespace(session_id="chatcmpl-s1", output_start_pos=0, history_cache=spy)
                im._payload = {"running": [seq], "inputs": None, "delta": object()}
                p1 = im._make_forward_inputs(False)
                self.assertEqual(spy.calls, 1)
                asyncio.run(ma._async_step(_bench_seq_specs=p1["_bench_seq_specs"]))
                p2 = im._make_forward_inputs(False)
                self.assertEqual(spy.calls, 1)
                self.assertIsNone(p2["_bench_seq_specs"][1][0][1])
        finally:
            sys.meta_path[:] = saved_meta

    def test_trtllm_shim_env_keys(self) -> None:
        mod = _load_module("bench/probes/trtllm_shim/sitecustomize.py", "_paf_trt2", {"BENCH_TRTLLM_SHIM_ACTIVE": "0"})
        for k in (
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "CUDA_CACHE_PATH",
            "FLASHINFER_WORKSPACE_BASE",
            "TMPDIR",
            "BENCH_MAX_MODEL_LEN",
        ):
            self.assertIn(k, mod._BENCH_WORKER_ENV_KEYS)

    def test_sglang_shim_eff_padded_uses_env_and_forward_batch(self) -> None:
        mod = _load_module("bench/probes/sglang_shim/sitecustomize.py", "_paf_sgl_pad", {"BENCH_SGLANG_SHIM_ACTIVE": "0"})
        recorded_padded: list[int] = []

        class _FakeCore:
            max_rows = 65536
            probe_mode = "replay_moe"
            def resolve_and_admit_request(self, rid, x):
                return f"chatcmpl-{rid}"
            def on_step_begin(self, slices, num_tokens, num_padded=None):
                recorded_padded.append(int(num_padded or 0))
                return 123
            def on_step_end(self, **kw):
                pass

        class _FakeMr:
            server_args = types.SimpleNamespace(cuda_graph_max_bs=0, cuda_graph_max_bs_decode=0)
            def initialize(self, *a, **kw):
                return None
            def sample(self, *a, **kw):
                return None
            def forward(self, fb, *a, **kw):
                return fb

        class _FakeTpw:
            def __init__(self) -> None:
                self.model_runner = _FakeMr()
            def forward_batch_generation(self, batch, forward_batch=None, *a, **kw):
                return self.model_runner.forward(forward_batch)

        saved_meta = list(sys.meta_path)
        fake_runner_mod = types.SimpleNamespace(get_is_capture_mode=lambda: False)
        try:
            with mock.patch.dict(sys.modules, {"sglang.srt.model_executor.runner": fake_runner_mod}):
                mod._install_sglang_lazy_hooks()
                finder = sys.meta_path[0]
                _trigger_finder(finder, "sglang.srt.model_executor.model_runner", types.SimpleNamespace(ModelRunner=_FakeMr))
                _trigger_finder(finder, "sglang.srt.managers.tp_worker", types.SimpleNamespace(TpModelWorker=_FakeTpw))
            tpw = _FakeTpw()
            mr = tpw.model_runner
            with mock.patch.dict(os.environ, {"MOE_PROBE_MODE": "off", "SGLANG_BENCH_CUDA_GRAPH_MAX_BS": "512"}, clear=False):
                with mock.patch("bench.probes.moe_probe_core.ZeroCopyMoEProbeCore", side_effect=lambda **kw: _FakeCore()):
                    mr.initialize = _FakeMr.initialize.__get__(mr, _FakeMr)
                    with mock.patch("torch.cuda.current_device", return_value=0):
                        # Bypass warmup via _FakeCore having no warmup_triton_kernels
                        _FakeCore.warmup_triton_kernels = lambda self: None
                        mr.initialize()
                fm = types.SimpleNamespace(is_decode=lambda: True, is_idle=lambda: False)
                req = types.SimpleNamespace(rid="r1", origin_input_ids=[1, 2], output_ids=[])
                batch = types.SimpleNamespace(reqs=[req], forward_mode=fm, seq_lens_cpu=None)
                fb = types.SimpleNamespace(input_ids=torch.zeros((64,), dtype=torch.int64))
                tpw.forward_batch_generation(batch, fb)
                self.assertEqual(recorded_padded[-1], 512)
                fb_big = types.SimpleNamespace(input_ids=torch.zeros((1024,), dtype=torch.int64))
                tpw.forward_batch_generation(batch, fb_big)
                self.assertEqual(recorded_padded[-1], 1024)
        finally:
            sys.meta_path[:] = saved_meta


class TestMetricsAdaptersProfileAndEngineManager(unittest.TestCase):
    def test_values_from_metrics_explicit_engine_override(self) -> None:
        sgl_body = 'sglang:prompt_tokens_total{model_name="vllm:fake"} 123.0\n'
        vllm_body = 'vllm:prompt_tokens_total{model_name="vllm:fake"} 45.0\n'
        mixed = sgl_body + vllm_body
        # Without engine kwarg, "vllm:" in label breaks naive substring check on sgl_body
        self.assertEqual(values_from_metrics(sgl_body), {})
        # Explicit engine dispatches directly
        self.assertEqual(values_from_metrics(sgl_body, engine="sglang")["prompt_tokens_total"], 123.0)
        self.assertEqual(values_from_metrics(mixed, engine="sglang")["prompt_tokens_total"], 123.0)
        self.assertEqual(values_from_metrics(mixed, engine="vllm")["prompt_tokens_total"], 45.0)
        self.assertEqual(values_from_metrics(mixed, engine="trtllm"), {})

    def test_prometheus_deltas_reset_and_trailing_timestamp(self) -> None:
        parsed = parse_prometheus_sample('vllm:prompt_tokens_total{model="a } b"} 42.5 1700000000000')
        self.assertEqual(parsed, ("vllm:prompt_tokens_total", 'model="a } b"', 42.5))
        with self.assertLogs("bench.harness.adapters.base", level="WARNING"):
            deltas = compute_prometheus_deltas(
                {"prompt_tokens_total": 100.0, "generation_tokens_total": 20.0, "num_requests_running": 5.0},
                {"prompt_tokens_total": 10.0, "generation_tokens_total": 35.0, "num_requests_running": 2.0},
            )
        self.assertNotIn("prompt_tokens_total", deltas)
        self.assertEqual(deltas["generation_tokens_total"], 15.0)
        self.assertEqual(deltas["num_requests_running"], -3.0)

        # Trailing timestamps in vLLM / SGLang / LMDeploy
        self.assertEqual(values_from_metrics('vllm:prompt_tokens_total{m="x"} 7.0 1700000000\n', engine="vllm")["prompt_tokens_total"], 7.0)
        self.assertEqual(values_from_metrics('sglang:token_usage{m="x"} 0.5 1700000000\n', engine="sglang")["kv_cache_usage_perc"], 0.5)
        self.assertEqual(values_from_metrics('lmdeploy:gpu_cache_usage_perc{m="x"} 0.75 1700000000\n', engine="lmdeploy")["kv_cache_usage_perc"], 0.75)

    def test_sglang_lmdeploy_trtllm_vllm_adapters(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_py = td_p / "py"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            http_p, batch_p = td_p / "h.jsonl", td_p / "b.jsonl"

            # SGLang: FLASHINFER_WORKSPACE_BASE, SGLANG_BENCH_CUDA_GRAPH_MAX_BS, max_model_len, priority dedup, Qwen4
            q4_prof = profile_from_hf_config_dict(
                {
                    "architectures": ["Qwen4MoeForConditionalGeneration"],
                    "model_type": "qwen4_moe",
                    "text_config": {"num_hidden_layers": 40, "num_experts": 256, "num_experts_per_tok": 8, "ple_layer_ids": [2]},
                }
            )
            env_clean = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "SGLANG_BENCH_CUDA_GRAPH_MAX_BS")}
            env_clean["FLASHINFER_WORKSPACE_BASE"] = "/custom/fi_cache"
            with mock.patch.dict(os.environ, env_clean, clear=True), mock.patch("os.cpu_count", return_value=6), mock.patch.object(
                sglang_adapter, "SGLANG_PYTHON", fake_py
            ):
                mgr_s = _DummyMgr(td_p, profile=q4_prof, extra=["--cuda-graph-max-bs-decode=512"])
                s_cmd, s_env = sglang_adapter.SglangEngineAdapter().build_launch_cmd_and_env(mgr_s, http_p, batch_p)
                self.assertEqual(s_env["FLASHINFER_WORKSPACE_BASE"], "/custom/fi_cache")
                self.assertEqual(s_env["SGLANG_BENCH_CUDA_GRAPH_MAX_BS"], "512")
                self.assertEqual(s_env["OMP_NUM_THREADS"], "4")
                self.assertNotIn("--engram-config", s_cmd)
                self.assertIn("--trust-remote-code", s_cmd)

                # Space-separated flag
                mgr_s2 = _DummyMgr(td_p, extra=["--cuda-graph-max-bs", "384"])
                _, s_env2 = sglang_adapter.SglangEngineAdapter().build_launch_cmd_and_env(mgr_s2, http_p, batch_p)
                self.assertEqual(s_env2["SGLANG_BENCH_CUDA_GRAPH_MAX_BS"], "384")

            # Parameterized max_model_len
            cap_s = sglang_adapter.parse_sglang_kv_capacity("max_total_num_tokens=131072", max_model_len=32768)
            self.assertEqual(cap_s["kv_cache_max_concurrency"], 4.0)

            # Priority dedup on token_usage & num_requests_total
            sgl_prio = "\n".join([
                'sglang:token_usage{priority=""} 0.6',
                'sglang:token_usage{priority="0"} 0.4',
                'sglang:token_usage{priority="1"} 0.2',
                'sglang:num_requests_total{priority=""} 10.0',
                'sglang:num_requests_total{priority="0"} 6.0',
                'sglang:num_requests_total{priority="1"} 4.0',
            ])
            parsed_p = sglang_adapter.values_from_sglang_metrics(sgl_prio)
            self.assertAlmostEqual(parsed_p["kv_cache_usage_perc"], 0.6)
            self.assertEqual(parsed_p["request_success_total"], 10.0)

            # LMDeploy: --tp injection & OMP_NUM_THREADS & max_model_len & raw gpu_cache_usage_perc
            with mock.patch.dict(os.environ, env_clean, clear=True), mock.patch("os.cpu_count", return_value=6), mock.patch.object(
                lmdeploy_adapter, "LMDEPLOY_PYTHON", fake_py
            ):
                mgr_l = _DummyMgr(td_p, tp_size=4)
                l_cmd, l_env = lmdeploy_adapter.LmdeployEngineAdapter().build_launch_cmd_and_env(mgr_l, http_p, batch_p)
                self.assertIn("--tp", l_cmd)
                self.assertEqual(l_cmd[l_cmd.index("--tp") + 1], "4")
                self.assertEqual(l_env["OMP_NUM_THREADS"], "4")

                # No duplicate if already in extra
                mgr_l2 = _DummyMgr(td_p, tp_size=4, extra=["--tp", "2"])
                l_cmd2, _ = lmdeploy_adapter.LmdeployEngineAdapter().build_launch_cmd_and_env(mgr_l2, http_p, batch_p)
                self.assertEqual(l_cmd2.count("--tp"), 1)

            cap_l = lmdeploy_adapter.parse_lmdeploy_kv_capacity("[BENCH_LMDEPLOY_KV] num_gpu_blocks=100 block_size=64 kv_tokens=64000", max_model_len=32000)
            self.assertEqual(cap_l["kv_cache_max_concurrency"], 2.0)
            self.assertAlmostEqual(lmdeploy_adapter.values_from_lmdeploy_metrics("lmdeploy:gpu_cache_usage_perc 1.05\n")["kv_cache_usage_perc"], 1.05)

            # TRT-LLM: tighter KV token regex & OMP_NUM_THREADS
            self.assertIsNone(trtllm_adapter.parse_trtllm_kv_capacity("SamplingParams(max_tokens=128)\n")["kv_cache_tokens"])
            self.assertEqual(
                trtllm_adapter.parse_trtllm_kv_capacity("KV cache manager max_tokens=200000\n")["kv_cache_tokens"],
                200000,
            )
            with mock.patch.dict(os.environ, env_clean, clear=True), mock.patch("os.cpu_count", return_value=6), mock.patch.object(
                trtllm_adapter, "TRTLLM_PYTHON", fake_py
            ):
                mgr_t = _DummyMgr(td_p)
                _, t_env = trtllm_adapter.TrtllmEngineAdapter().build_launch_cmd_and_env(mgr_t, http_p, batch_p)
                self.assertEqual(t_env["OMP_NUM_THREADS"], "4")
                self.assertEqual(t_env["FLASHINFER_WORKSPACE_BASE"], "/custom/fi_cache")

            # vLLM: OMP_NUM_THREADS
            fake_conda = td_p / "conda"
            (fake_conda / "bin").mkdir(parents=True)
            with mock.patch.dict(os.environ, env_clean, clear=True), mock.patch("os.cpu_count", return_value=6), mock.patch(
                "bench.harness.adapters.base.CONDA_ENV_DIR", fake_conda
            ), mock.patch("bench.harness.adapters.base.VLLM_BIN", fake_py):
                _, v_env = VllmEngineAdapter().build_launch_cmd_and_env(_DummyMgr(td_p), http_p, batch_p)
                self.assertEqual(v_env["OMP_NUM_THREADS"], "4")

    def test_engine_manager_env_mamba_final_error_and_flush(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            run_dir = td_p / "run"
            run_dir.mkdir()
            fake_model = td_p / "Qwen3.6-35B-A3B"
            fake_model.mkdir()

            mgr = EngineManager(run_dir, engine="sglang", model_path=fake_model, max_model_len=32768)
            atexit.unregister(mgr.stop_all)

            # build_gateway_env strips MOE_TRACE_DIR in replay, preserves in record_solo for sglang
            with mock.patch.dict(os.environ, {"MOE_PROBE_MODE": "replay_moe", "MOE_TRACE_DIR": "/tmp/tr"}, clear=False):
                self.assertNotIn("MOE_TRACE_DIR", mgr.build_gateway_env())
            with mock.patch.dict(os.environ, {"MOE_PROBE_MODE": "record_solo", "MOE_TRACE_DIR": "/tmp/tr"}, clear=False):
                self.assertEqual(mgr.build_gateway_env()["MOE_TRACE_DIR"], "/tmp/tr")

            # _flush_active_replay_probe_if_needed returns immediately if engine not ready
            tdir = td_p / "trace"
            tdir.mkdir()
            mgr.vllm_proc = mock.MagicMock()
            mgr.vllm_proc.poll.return_value = None
            mgr._engine_ready = False
            with mock.patch.dict(os.environ, {"MOE_PROBE_MODE": "replay_moe", "MOE_TRACE_DIR": str(tdir)}, clear=False):
                t0 = time.monotonic()
                mgr._flush_active_replay_probe_if_needed()
                self.assertLess(time.monotonic() - t0, 1.0)
                self.assertFalse((tdir / "FLUSH_NOW_replay_moe").exists())

            # start_samplers preserves mamba_cache_gib/slots & extra_provenance, writes metrics-final.prom.error
            (run_dir / "vllm.log").write_text(
                "Mamba Cache is allocated. max_mamba_cache_size: 72, conv_state size: 0.10GB, ssm_state size: 4.28GB\n"
                "KV Cache is allocated. dtype: torch.bfloat16, #tokens: 131072, K size: 2.0 GB, V size: 2.0 GB\n",
                encoding="utf-8",
            )
            mgr.gpu_info = {"gpu_index": 0, "gpu_uuid": "GPU-0", "gpu_name": "NVIDIA A800 80GB PCIe"}
            mgr.gpu_infos = [mgr.gpu_info]
            mgr.vllm_port = 19999
            mgr.gateway_port = 19998

            def _fake_popen(*a, **kw):
                (run_dir / "gpu-samples.jsonl").write_text('{"type":"sample"}\n', encoding="utf-8")
                p = mock.MagicMock()
                p.pid = os.getpid()
                p.poll.return_value = None
                return p

            call_count = {"n": 0}
            def _fake_http_get(url, timeout=5.0):
                call_count["n"] += 1
                if call_count["n"] == 1:
                    return 200, 'sglang:token_usage 0.1\n'
                raise RuntimeError("connection refused on final")

            with mock.patch.dict(os.environ, {"BENCH_EXTRA_PROVENANCE_JSON": '{"tag":"wb_test"}'}, clear=False), mock.patch(
                "bench.harness.engine_manager.subprocess.Popen", side_effect=_fake_popen
            ), mock.patch("bench.harness.engine_manager.http_get_text", side_effect=_fake_http_get), mock.patch(
                "bench.harness.engine_manager._terminate_process_group"
            ):
                mgr.metrics_interval_s = 60.0
                mgr.start_samplers()
                dev_doc = json.loads((run_dir / "run-device.json").read_text(encoding="utf-8"))
                self.assertEqual(dev_doc["mamba_cache_gib"], 4.38)
                self.assertEqual(dev_doc["mamba_cache_slots"], 72)
                self.assertEqual(dev_doc["kv_cache_max_concurrency"], 4.0)
                self.assertEqual(dev_doc["extra_provenance"], {"tag": "wb_test"})
                with self.assertLogs("bench.harness.engine_manager", level="WARNING"):
                    mgr.stop_samplers()
                self.assertTrue((run_dir / "metrics-final.prom.error").is_file())
                self.assertTrue(any("metrics-final.prom" in m for m in mgr.metrics_failures))

    def test_resolve_model_profile_warns_on_malformed_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "config.json").write_text("{bad json", encoding="utf-8")
            with self.assertLogs("bench.model_profile", level="WARNING"):
                prof = resolve_model_profile(p)
            self.assertEqual(prof, QWEN36_DEFAULT_PROFILE)

    def test_start_engine_timeout_terminates_proc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            run_dir = td_p / "run"
            fake_model = td_p / "Qwen3.6-35B-A3B"
            fake_model.mkdir()
            mgr = EngineManager(run_dir, engine="vllm", model_path=fake_model, startup_timeout_s=0.05)
            atexit.unregister(mgr.stop_all)
            fake_proc = mock.MagicMock()
            fake_proc.pid = 99999
            fake_proc.poll.return_value = None
            with mock.patch("bench.harness.engine_manager.verify_cluster_execution_lock"), mock.patch(
                "bench.harness.engine_manager.select_idle_gpu",
                return_value={"gpu_index": 0, "gpu_uuid": "GPU-0", "gpu_name": "A800", "memory_used_mib": 0},
            ), mock.patch("bench.harness.engine_manager.pick_free_port", side_effect=[19001, 19002]), mock.patch.object(
                mgr.adapter, "build_launch_cmd_and_env", return_value=(["/bin/true"], {})
            ), mock.patch("bench.harness.engine_manager.subprocess.Popen", return_value=fake_proc), mock.patch(
                "bench.harness.engine_manager.http_get_text", side_effect=OSError("not ready")
            ), mock.patch("bench.harness.engine_manager.time.sleep", return_value=None), mock.patch(
                "bench.harness.engine_manager._terminate_process_group"
            ) as mock_term:
                with self.assertRaises(TimeoutError):
                    mgr.start_engine()
                mock_term.assert_called_once()
                self.assertIs(mock_term.call_args[0][0], fake_proc)
                self.assertFalse(mgr._engine_ready)

    def test_serving_batch_worker_cpu_branchless_rollback_and_overrun(self) -> None:
        try:
            from bench.probes.vllm_waveform_v3 import serving_batch_worker as sbw
        except Exception as exc:
            self.skipTest(f"serving_batch_worker import requires vLLM runtime: {exc}")

        self.assertTrue(sbw._ORIG_WORKER_PATH.is_file())
        with mock.patch.dict(os.environ, {"ORIG_SERVING_BATCH_WORKER": "/tmp/custom_orig.py"}, clear=False):
            self.assertEqual(sbw._resolve_orig_worker_path(), Path("/tmp/custom_orig.py"))

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cid = "chatcmpl-w0__turn0"
            exp_X = [1, 2, 3, 4]
            exp_Y = [10, 11, 12]
            L, K, E = 2, 4, 32
            dense = np.arange(7 * L * K, dtype=np.int32).reshape(7, L, K).astype(np.uint8) % E
            w = sbw.BatchTraceWorker.__new__(sbw.BatchTraceWorker)
            w._probe_mode = "replay_moe"
            w._prompt_replay_mode = "live"
            w._probe_trace_dir = tdir
            w._moe_num_layers = L
            w._moe_top_k = K
            w._moe_block_k = 4
            w._moe_num_experts = E
            w._moe_use_i16 = False
            w._moe_packed_torch_dtype = torch.uint8
            w._moe_packed_np_dtype = np.uint8
            w._moe_save_np_dtype = np.uint8
            w._moe_tp_size = 1
            w._moe_max_rows = 16
            w._moe_is_cuda = False
            w._moe_static_buf = torch.zeros((L, 16, K), dtype=torch.int32)
            w._moe_gpu_u8_scratch = torch.zeros((16, L, K), dtype=torch.uint8)
            w._stage_u8_ring = [torch.zeros((16, L, K), dtype=torch.uint8) for _ in range(4)]
            w._stage_u8_ring_np = [b.numpy() for b in w._stage_u8_ring]
            w._unmatched_mask_gpu = torch.zeros((16,), dtype=torch.bool)
            w._unmatched_mask_stage_ring = [torch.zeros((16,), dtype=torch.bool) for _ in range(4)]
            w._unmatched_mask_stage_ring_np = [b.numpy() for b in w._unmatched_mask_stage_ring]
            w._stage_events = []
            w._stage_event_recorded = [False] * 4
            w._stage_slot = 0
            w._dense_experts = dense
            w._dense_offsets = {cid: [0, 7]}
            w._worker_tokens = {cid: {"X": exp_X, "Y": exp_Y}}
            w._turn_output_lens = {}
            w._token_drift_mismatches = []
            w._token_verified_count = 0
            w._prompt_exact_match_count = 0
            w._prompt_drift_count = 0
            w._prompt_drift_details = []
            w._output_verified_count = 0
            w._output_token_drift_mismatches = []
            w._output_overrun_tokens = 0
            w._output_overrun_details = []
            w._replay_moe_steps = 0
            w._replay_moe_total_tokens = 0
            w._replay_moe_fallback_rows = 0
            w._replay_moe_prefill_anchored_tokens = 0
            w._replay_moe_decode_anchored_tokens = 0
            w._replay_moe_unmatched_tokens = 0
            w._recorded_prompt_lens = {}
            w._actual_prompt_lens = {}
            w._replay_y_cursor = {}
            w._seen_prompt_ids = set()
            w._step_unmatched_ranges = []
            w._step_has_unmatched = False
            w._cg_mode_counts = {}
            w._cmd_lock = threading.Lock()
            w._flushed = False
            w._trace_suppress_depth = 0
            w._tr_state = types.SimpleNamespace(
                trace_len=types.SimpleNamespace(np=np.zeros((4,), dtype=np.int32)),
                trace_token_ids=types.SimpleNamespace(stage_write=lambda *a: None),
                apply_staged_writes=lambda: None,
            )
            w_rid = f"{cid}-deadbeef"
            sample_q: list[Any] = []
            w.model_runner = types.SimpleNamespace(
                req_states=types.SimpleNamespace(
                    req_id_to_index={w_rid: 0},
                    prompt_len=types.SimpleNamespace(np=np.array([4], dtype=np.int32)),
                ),
                add_requests=lambda so: None,
                prepare_inputs=lambda so, brs, bd, nl: so,
                sample_tokens=lambda go: sample_q.pop(0),
            )
            w._install_runner_wrappers()

            # Initial admit, advance cursor to 3, rollback on preemption-resume to 1
            w.model_runner.add_requests(types.SimpleNamespace(scheduled_new_reqs=[types.SimpleNamespace(req_id=w_rid, prompt_len=4, prefill_token_ids=exp_X)]))
            w._replay_y_cursor[cid] = 3
            w.model_runner.add_requests(types.SimpleNamespace(scheduled_new_reqs=[types.SimpleNamespace(req_id=w_rid, prompt_len=4, prefill_token_ids=exp_X + exp_Y[:1])]))
            self.assertEqual(w._replay_y_cursor[cid], 1)

            # Branchless prepare_inputs + select_experts with matched [0..4) + unmatched [4..6)
            ib = types.SimpleNamespace(
                num_reqs=2,
                num_tokens=6,
                num_tokens_after_padding=8,
                req_ids=[w_rid, "chatcmpl-unm-12345678"],
                query_start_loc_np=np.array([0, 4, 6], dtype=np.int32),
                num_computed_tokens_np=np.array([0, 0], dtype=np.int32),
                num_scheduled_tokens=np.array([4, 2], dtype=np.int32),
            )
            w.model_runner.prepare_inputs(ib, None, types.SimpleNamespace(cg_mode=types.SimpleNamespace(name="NONE")), 0)
            native = torch.full((8, K), 27, dtype=torch.int32)
            _, out = w._zero_copy_replay_select_experts(0, lambda *a, **kw: (None, native), None, None, torch.int32)
            self.assertTrue(torch.equal(out[:4], torch.from_numpy(dense[:4, 0, :].astype(np.int32))))
            self.assertTrue(torch.equal(out[4:6], native[4:6]))

            # Output verification + overrun (exp_Y[1], exp_Y[2], then 2 overruns)
            mro = types.SimpleNamespace(req_ids=[w_rid], sampled_token_ids=[[11, 12, 99, 100]])
            sample_q.append(types.SimpleNamespace(get_output=lambda: mro))
            w.model_runner.sample_tokens(None).get_output()
            self.assertEqual(w._output_verified_count, 2)
            self.assertEqual(w._output_overrun_tokens, 2)

            w._flush_probe_data()
            audit = json.loads((tdir / "WORKER_FLUSH_DONE_replay_moe").read_text(encoding="utf-8"))
            self.assertEqual(audit["replay_moe_total_tokens"], 6)
            self.assertEqual(audit["output_overrun_tokens"], 2)



class TestF2ReviewerBlockersAndP2s(unittest.TestCase):
    def _exercise_core_mask_shrink_and_empty(self, device: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cid = "chatcmpl-sh__turn0"
            exp_X, _, _ = _make_bundle(tdir, cid=cid, p_rec=8, c_len=4, L=2, K=4, E=32)
            env = {
                "MOE_PROBE_MODE": "replay_moe",
                "MOE_PROMPT_REPLAY_MODE": "live",
                "MOE_TRACE_DIR": str(tdir),
                "MOE_MAX_ROWS": "32",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                core = ZeroCopyMoEProbeCore(
                    engine_name="sglang",
                    device=device,
                    num_layers=2,
                    top_k=4,
                    num_experts=32,
                )
                try:
                    self.assertEqual(core._last_unmatched_mask_end, 0)
                    core.resolve_and_admit_request("r0", exp_X, explicit_canonical_rid=cid)

                    # Step 1: 16 tokens, [0:8) matched, [8:16) unmatched
                    core.on_step_begin([(cid, 0, 8, 0, 8), (None, 0, 8, 8, 16)], 16, num_padded=16)
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    self.assertEqual(core._last_unmatched_mask_end, 16)
                    self.assertFalse(bool(core._unmatched_mask_gpu[:8].any().item()))
                    self.assertTrue(bool(core._unmatched_mask_gpu[8:16].all().item()))

                    # Step 2: shrink 16 -> 8, matched only -> stale [8:16) MUST be cleared
                    core.on_step_begin([(cid, 0, 8, 0, 8)], 8, num_padded=8)
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    self.assertEqual(core._last_unmatched_mask_end, 0)
                    self.assertFalse(bool(core._unmatched_mask_gpu[:16].any().item()))

                    # Step 3: set unmatched [4:16), then empty slices with num_tokens=8
                    core.on_step_begin([(cid, 0, 4, 0, 4), (None, 0, 12, 4, 16)], 16, num_padded=16)
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    self.assertTrue(bool(core._unmatched_mask_gpu[4:16].all().item()))
                    core.on_step_begin([], 8)
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    self.assertEqual(core._last_unmatched_mask_end, 0)
                    self.assertFalse(bool(core._unmatched_mask_gpu[:16].any().item()))

                    # Step 4: set unmatched [8:16), then num_tokens <= 0 and > max_rows
                    core.on_step_begin([(cid, 0, 8, 0, 8), (None, 0, 8, 8, 16)], 16, num_padded=16)
                    core.on_step_begin([(cid, 0, 1, 0, 1)], 0)
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    self.assertFalse(bool(core._unmatched_mask_gpu[:16].any().item()))

                    core.on_step_begin([(cid, 0, 8, 0, 8), (None, 0, 8, 8, 16)], 16, num_padded=16)
                    core.on_step_begin([(cid, 0, 1, 0, 1)], core.max_rows + 1)
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    self.assertEqual(core._last_unmatched_mask_end, 0)
                    self.assertFalse(bool(core._unmatched_mask_gpu[:16].any().item()))
                finally:
                    core.flush_audit()

    def test_core_unmatched_mask_shrink_and_empty_cpu(self) -> None:
        self._exercise_core_mask_shrink_and_empty("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_core_unmatched_mask_shrink_and_empty_cuda(self) -> None:
        self._exercise_core_mask_shrink_and_empty("cuda:0")

    def _make_worker_stub(self, tdir: Path, device: str, cid: str, exp_X: list[int], exp_Y: list[int], *, turn_lens: dict[str, Any] | None = None, stop_token_ids: set[int] | None = None) -> tuple[Any, str, list[Any]]:
        from bench.probes.vllm_waveform_v3 import serving_batch_worker as sbw

        is_cuda = device.startswith("cuda")
        L, K, E = 2, 4, 32
        max_rows = 32
        total = max(len(exp_X) + len(exp_Y), 16)
        dense = np.arange(total * L * K, dtype=np.int32).reshape(total, L, K).astype(np.uint8) % E
        w = sbw.BatchTraceWorker.__new__(sbw.BatchTraceWorker)
        w.device = device
        w._probe_mode = "replay_moe"
        w._prompt_replay_mode = "live"
        w._probe_trace_dir = tdir
        w._moe_num_layers = L
        w._moe_top_k = K
        w._moe_block_k = 4
        w._moe_num_experts = E
        w._moe_use_i16 = False
        w._moe_packed_torch_dtype = torch.uint8
        w._moe_packed_np_dtype = np.uint8
        w._moe_save_np_dtype = np.uint8
        w._moe_tp_size = 1
        w._moe_max_rows = max_rows
        w._moe_is_cuda = is_cuda
        w._moe_static_buf = torch.zeros((L, max_rows, K), dtype=torch.int32, device=device)
        w._moe_gpu_u8_scratch = torch.zeros((max_rows, L, K), dtype=torch.uint8, device=device)
        w._stage_u8_ring = [torch.zeros((max_rows, L, K), dtype=torch.uint8, pin_memory=is_cuda) for _ in range(4)]
        w._stage_u8_ring_np = [b.numpy() for b in w._stage_u8_ring]
        w._unmatched_mask_gpu = torch.zeros((max_rows,), dtype=torch.bool, device=device)
        w._unmatched_mask_stage_ring = [torch.zeros((max_rows,), dtype=torch.bool, pin_memory=is_cuda) for _ in range(4)]
        w._unmatched_mask_stage_ring_np = [b.numpy() for b in w._unmatched_mask_stage_ring]
        w._stage_events = [torch.cuda.Event() for _ in range(4)] if is_cuda else []
        w._stage_event_recorded = [False] * 4
        w._stage_slot = 0
        # Intentionally omit _last_unmatched_mask_end and _speculative_overrun_tokens to verify getattr safety on __new__ stubs.
        w._dense_experts = dense
        w._dense_offsets = {cid: [0, total]}
        w._worker_tokens = {cid: {"X": exp_X, "Y": exp_Y}}
        w._turn_output_lens = dict(turn_lens or {})
        if stop_token_ids is not None:
            w._stop_token_ids = frozenset(stop_token_ids)
        w._token_drift_mismatches = []
        w._token_verified_count = 0
        w._prompt_exact_match_count = 0
        w._prompt_drift_count = 0
        w._prompt_drift_details = []
        w._output_verified_count = 0
        w._output_token_drift_mismatches = []
        w._output_overrun_tokens = 0
        w._output_overrun_details = []
        w._replay_moe_steps = 0
        w._replay_moe_total_tokens = 0
        w._replay_moe_fallback_rows = 0
        w._replay_moe_prefill_anchored_tokens = 0
        w._replay_moe_decode_anchored_tokens = 0
        w._replay_moe_unmatched_tokens = 0
        w._recorded_prompt_lens = {cid: len(exp_X)}
        w._actual_prompt_lens = {cid: len(exp_X)}
        w._replay_y_cursor = {cid: 0}
        w._seen_prompt_ids = {cid}
        w._step_unmatched_ranges = []
        w._step_has_unmatched = False
        w._cg_mode_counts = {}
        w._cmd_lock = threading.Lock()
        w._flushed = False
        w._trace_suppress_depth = 0
        w._tr_state = None
        w_rid = f"{cid}-deadbeef"
        sample_q: list[Any] = []
        w.model_runner = types.SimpleNamespace(
            req_states=types.SimpleNamespace(
                req_id_to_index={w_rid: 0},
                prompt_len=types.SimpleNamespace(np=np.array([len(exp_X)], dtype=np.int32)),
            ),
            add_requests=lambda so: None,
            prepare_inputs=lambda so, brs, bd, nl: so,
            sample_tokens=lambda go: sample_q.pop(0),
        )
        w._install_runner_wrappers()
        return w, w_rid, sample_q

    def _exercise_worker_mask_shrink_and_empty(self, device: str) -> None:
        is_cuda = device.startswith("cuda")
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cid = "chatcmpl-wsh__turn0"
            w, w_rid, _ = self._make_worker_stub(tdir, device, cid, list(range(8)), [10, 11])
            bd = types.SimpleNamespace(cg_mode=types.SimpleNamespace(name="NONE"))

            ib16 = types.SimpleNamespace(
                num_reqs=2,
                num_tokens=16,
                num_tokens_after_padding=16,
                req_ids=[w_rid, "chatcmpl-unm-12345678"],
                query_start_loc_np=np.array([0, 8, 16], dtype=np.int32),
                num_computed_tokens_np=np.array([0, 0], dtype=np.int32),
                num_scheduled_tokens=np.array([8, 8], dtype=np.int32),
            )
            w.model_runner.prepare_inputs(ib16, None, bd, 0)
            if is_cuda:
                torch.cuda.synchronize()
            self.assertEqual(w._last_unmatched_mask_end, 16)
            self.assertFalse(bool(w._unmatched_mask_gpu[:8].any().item()))
            self.assertTrue(bool(w._unmatched_mask_gpu[8:16].all().item()))

            # Shrink 16 -> 8
            ib8 = types.SimpleNamespace(
                num_reqs=1,
                num_tokens=8,
                num_tokens_after_padding=8,
                req_ids=[w_rid],
                query_start_loc_np=np.array([0, 8], dtype=np.int32),
                num_computed_tokens_np=np.array([0], dtype=np.int32),
                num_scheduled_tokens=np.array([8], dtype=np.int32),
            )
            w.model_runner.prepare_inputs(ib8, None, bd, 0)
            if is_cuda:
                torch.cuda.synchronize()
            self.assertEqual(w._last_unmatched_mask_end, 0)
            self.assertFalse(bool(w._unmatched_mask_gpu[:16].any().item()))

            # Empty (num_reqs=0, num_tokens=0) & oversized (num_tokens > max_rows)
            w.model_runner.prepare_inputs(ib16, None, bd, 0)
            ib_empty = types.SimpleNamespace(
                num_reqs=0,
                num_tokens=0,
                num_tokens_after_padding=8,
                req_ids=[],
                query_start_loc_np=np.array([0], dtype=np.int32),
                num_computed_tokens_np=np.array([], dtype=np.int32),
                num_scheduled_tokens=np.array([], dtype=np.int32),
            )
            w.model_runner.prepare_inputs(ib_empty, None, bd, 0)
            if is_cuda:
                torch.cuda.synchronize()
            self.assertEqual(w._last_unmatched_mask_end, 0)
            self.assertFalse(bool(w._unmatched_mask_gpu[:16].any().item()))

            w.model_runner.prepare_inputs(ib16, None, bd, 0)
            ib_over = types.SimpleNamespace(
                num_reqs=1,
                num_tokens=w._moe_max_rows + 1,
                num_tokens_after_padding=w._moe_max_rows + 1,
                req_ids=[w_rid],
                query_start_loc_np=np.array([0, 1], dtype=np.int32),
                num_computed_tokens_np=np.array([0], dtype=np.int32),
                num_scheduled_tokens=np.array([1], dtype=np.int32),
            )
            w.model_runner.prepare_inputs(ib_over, None, bd, 0)
            if is_cuda:
                torch.cuda.synchronize()
            self.assertEqual(w._last_unmatched_mask_end, 0)
            self.assertFalse(bool(w._unmatched_mask_gpu[:16].any().item()))

    def test_worker_unmatched_mask_shrink_and_empty_cpu(self) -> None:
        self._exercise_worker_mask_shrink_and_empty("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_worker_unmatched_mask_shrink_and_empty_cuda(self) -> None:
        self._exercise_worker_mask_shrink_and_empty("cuda:0")

    def test_speculative_vs_real_overrun_core_and_worker(self) -> None:
        # Core: EOS via stopped_by_eos=True, EOS via stop_token_ids, and non-EOS (TC-FI-04)
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            c_eos = "chatcmpl-eos__turn0"
            c_tok = "chatcmpl-eostok__turn0"
            c_noneos = "chatcmpl-fi04__turn0"
            (tdir / "worker_tokens.pkl").write_bytes(
                pickle.dumps({
                    c_eos: {"X": [1, 2], "Y": [11, 248044], "completion_tokens": 2},
                    c_tok: {"X": [3, 4], "Y": [11, 248046], "completion_tokens": 2},
                    c_noneos: {"X": [5, 6], "Y": [11, 12], "completion_tokens": 2},
                })
            )
            (tdir / "turn_output_lens.json").write_text(
                json.dumps({
                    c_eos: {"completion_tokens": 2, "stopped_by_eos": True, "worker_sampled_len": 2},
                    c_tok: {"completion_tokens": 2, "stopped_by_eos": False, "worker_sampled_len": 2},
                    c_noneos: {"completion_tokens": 2, "stopped_by_eos": False, "worker_sampled_len": 2},
                }),
                encoding="utf-8",
            )
            env = {"MOE_PROBE_MODE": "replay_non_moe", "MOE_TRACE_DIR": str(tdir)}
            with mock.patch.dict(os.environ, env, clear=False):
                core = ZeroCopyMoEProbeCore(engine_name="sglang", device="cpu", stop_token_ids=(248044, 248046))
                try:
                    for rid in (c_eos, c_tok, c_noneos):
                        core.resolve_and_admit_request(rid, [1, 2], explicit_canonical_rid=rid)
                    # 2 valid tokens each
                    for _ in range(2):
                        core.apply_sampled_tokens_hook([c_eos, c_tok, c_noneos], torch.tensor([0, 0, 0], dtype=torch.int64))
                    self.assertEqual(core.speculative_overrun_tokens, 0)
                    self.assertEqual(core.output_overrun_tokens, 0)

                    # 3rd token (cur_idx == len(y_seq)): c_eos & c_tok -> speculative, c_noneos -> real overrun (TC-FI-04)
                    core.apply_sampled_tokens_hook([c_eos, c_tok, c_noneos], torch.tensor([7, 8, 99], dtype=torch.int64))
                    self.assertEqual(core.speculative_overrun_tokens, 2)
                    self.assertEqual(core.output_overrun_tokens, 1)

                    # 4th token on c_eos (cur_idx > len(y_seq)) -> real overrun
                    core.apply_sampled_tokens_hook([c_eos], torch.tensor([77], dtype=torch.int64))
                    self.assertEqual(core.speculative_overrun_tokens, 2)
                    self.assertEqual(core.output_overrun_tokens, 2)

                    audit = core.build_replay_audit_dict()
                    self.assertEqual(audit["speculative_overrun_tokens"], 2)
                    self.assertEqual(audit["output_overrun_tokens"], 2)
                finally:
                    core.flush_audit()

        # Worker: same rule for EOS-terminated (1st speculative, 2nd real) vs non-EOS TC-FI-04
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            c_eos = "chatcmpl-weos__turn0"
            c_tok = "chatcmpl-wtok__turn0"
            c_fi04 = "chatcmpl-wfi04__turn0"
            w, _, sample_q = self._make_worker_stub(
                tdir,
                "cpu",
                c_eos,
                [1, 2],
                [11, 12],
                turn_lens={
                    c_eos: {"completion_tokens": 2, "stopped_by_eos": True},
                    c_tok: {"completion_tokens": 2, "stopped_by_eos": False},
                    c_fi04: {"completion_tokens": 2, "stopped_by_eos": False},
                },
                stop_token_ids={248044},
            )
            w._worker_tokens[c_tok] = {"X": [1, 2], "Y": [11, 248044]}
            w._worker_tokens[c_fi04] = {"X": [1, 2], "Y": [11, 12]}
            mro = types.SimpleNamespace(
                req_ids=[f"{c_eos}-00000001", f"{c_tok}-00000002", f"{c_fi04}-00000003"],
                sampled_token_ids=[[11, 12, 88, 89], [11, 248044, 77], [11, 12, 99]],
            )
            sample_q.append(types.SimpleNamespace(get_output=lambda: mro))
            w.model_runner.sample_tokens(None).get_output()
            self.assertEqual(w._output_verified_count, 6)
            self.assertEqual(w._speculative_overrun_tokens, 2)
            self.assertEqual(w._output_overrun_tokens, 2)  # 89 (cur_i > len) and 99 (non-EOS TC-FI-04)
            w._flush_probe_data()
            audit = json.loads((tdir / "WORKER_FLUSH_DONE_replay_moe").read_text(encoding="utf-8"))
            self.assertEqual(audit["speculative_overrun_tokens"], 2)
            self.assertEqual(audit["output_overrun_tokens"], 2)

    def test_trtllm_shim_defers_overrun_until_update_requests(self) -> None:
        mod = _load_module("bench/probes/trtllm_shim/sitecustomize.py", "_paf_trt_ov", {"BENCH_TRTLLM_SHIM_ACTIVE": "0"})

        class _ReqState:
            GENERATION_IN_PROGRESS = 1
            GENERATION_COMPLETE = 2

        class _FakeCore:
            probe_mode = "replay_non_moe"
            _record_active = False
            _recording_enabled = False
            output_verified_count = 0
            output_overrun_tokens = 0
            speculative_overrun_tokens = 0

            def __init__(self) -> None:
                self.output_token_drift_mismatches: list[Any] = []
                self.output_overrun_details: list[Any] = []
                self._replay_y_seqs = {"chatcmpl-r1": [10], "chatcmpl-r2": [20]}
                self._replay_y_cursor = {"chatcmpl-r1": 1, "chatcmpl-r2": 1}
                self.req_registry = types.SimpleNamespace(
                    resolve=lambda k: {1: "chatcmpl-r1", 2: "chatcmpl-r2"}.get(int(k))
                )

            def warmup_triton_kernels(self) -> None:
                pass

        fake_core = _FakeCore()

        class _FakeDecoderRunner:
            def warmup(self, rm, *a, **kw):
                return None

            def _forward_decoder(self, fi, rm, *, is_dummy=False):
                return None

        class _FakeSampler:
            def _process_requests(self, scheduled_requests, model_outputs, new_tokens_cuda, prefix_sum):
                reqs = list(scheduled_requests)
                slots = torch.tensor([r.py_seq_slot for r in reqs], dtype=torch.int64)
                lens = torch.zeros((len(reqs),), dtype=torch.int64)
                return reqs, slots, lens, slots, lens, new_tokens_cuda[0, :, 0].clone(), True

            def update_requests(self, s_state, resource_manager=None):
                return None

        saved_meta = list(sys.meta_path)
        prev_flag = getattr(sys, "_bench_trtllm_hooks_installed", None)
        try:
            sys._bench_trtllm_hooks_installed = False  # type: ignore[attr-defined]
            mod._install_trtllm_lazy_hooks()
            finder = sys.meta_path[0]
            _trigger_finder(
                finder,
                "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner",
                types.SimpleNamespace(DecoderRunner=_FakeDecoderRunner),
            )
            _trigger_finder(
                finder,
                "tensorrt_llm._torch.pyexecutor.sampler.sampler",
                types.SimpleNamespace(TorchSampler=_FakeSampler, LlmRequestState=_ReqState),
            )
            with mock.patch("bench.probes.moe_probe_core.ZeroCopyMoEProbeCore", side_effect=lambda **kw: fake_core), mock.patch(
                "torch.cuda.current_device", return_value=0
            ):
                _FakeDecoderRunner().warmup(None)

            r1 = types.SimpleNamespace(py_request_id=1, py_client_id=1, py_seq_slot=0, is_dummy=False, state=_ReqState.GENERATION_IN_PROGRESS)
            r2 = types.SimpleNamespace(py_request_id=2, py_client_id=2, py_seq_slot=1, is_dummy=False, state=_ReqState.GENERATION_IN_PROGRESS)
            sampler = _FakeSampler()
            new_toks = torch.tensor([[[91], [92]]], dtype=torch.int64)
            sampler._process_requests([r1, r2], None, new_toks, None)
            # Must NOT credit overrun yet during _process_requests!
            self.assertEqual(fake_core.output_overrun_tokens, 0)
            self.assertEqual(fake_core.speculative_overrun_tokens, 0)

            # Prior step's update_requests completes r1 (EOS), leaves r2 in progress (real overrun)
            r1.state = _ReqState.GENERATION_COMPLETE
            s_state = types.SimpleNamespace(
                requests=[r1, r2],
                sampler_event=None,
                host=types.SimpleNamespace(new_tokens=torch.tensor([91, 92], dtype=torch.int64), single_step_greedy=True),
            )
            sampler.update_requests(s_state, None)
            self.assertEqual(fake_core.speculative_overrun_tokens, 1)
            self.assertEqual(fake_core.output_overrun_tokens, 1)
            self.assertEqual(fake_core.output_overrun_details[0]["base_id"], "chatcmpl-r2")
        finally:
            sys.meta_path[:] = saved_meta
            if prev_flag is None:
                delattr(sys, "_bench_trtllm_hooks_installed")
            else:
                sys._bench_trtllm_hooks_installed = prev_flag  # type: ignore[attr-defined]

    def test_sglang_shim_qwen4_lmo_and_prefill_cg_pad(self) -> None:
        mod = _load_module("bench/probes/sglang_shim/sitecustomize.py", "_paf_sgl_q4", {"BENCH_SGLANG_SHIM_ACTIVE": "0"})

        class _FakeServerArgs:
            LANGUAGE_MODEL_ONLY_ARCHITECTURES = ("ExistingArch",)

        recorded_padded: list[int] = []

        class _FakeCore:
            max_rows = 65536
            probe_mode = "replay_moe"
            def warmup_triton_kernels(self): pass
            def resolve_and_admit_request(self, rid, x): return f"chatcmpl-{rid}"
            def on_step_begin(self, slices, num_tokens, num_padded=None):
                recorded_padded.append(int(num_padded or 0))
                return 1
            def on_step_end(self, **kw): pass

        class _FakeMr:
            server_args = types.SimpleNamespace(cuda_graph_max_bs=64, cuda_graph_max_bs_decode=128, cuda_graph_max_bs_prefill=320)
            def initialize(self, *a, **kw): return None
            def sample(self, *a, **kw): return None
            def forward(self, fb, *a, **kw): return fb

        class _FakeTpw:
            def __init__(self) -> None:
                self.model_runner = _FakeMr()
            def forward_batch_generation(self, batch, forward_batch=None, *a, **kw):
                return self.model_runner.forward(forward_batch)

        saved_meta = list(sys.meta_path)
        fake_runner_mod = types.SimpleNamespace(get_is_capture_mode=lambda: False)
        try:
            with mock.patch.dict(sys.modules, {"sglang.srt.model_executor.runner": fake_runner_mod}):
                mod._install_sglang_lazy_hooks()
                finder = sys.meta_path[0]
                _trigger_finder(finder, "sglang.srt.server_args", types.SimpleNamespace(ServerArgs=_FakeServerArgs))
                _trigger_finder(finder, "sglang.srt.model_executor.model_runner", types.SimpleNamespace(ModelRunner=_FakeMr))
                _trigger_finder(finder, "sglang.srt.managers.tp_worker", types.SimpleNamespace(TpModelWorker=_FakeTpw))
            for arch in ("Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration", "Qwen4ForConditionalGeneration"):
                self.assertIn(arch, _FakeServerArgs.LANGUAGE_MODEL_ONLY_ARCHITECTURES)

            tpw = _FakeTpw()
            mr = tpw.model_runner
            env_clean = {k: v for k, v in os.environ.items() if k != "SGLANG_BENCH_CUDA_GRAPH_MAX_BS"}
            env_clean["MOE_PROBE_MODE"] = "off"
            with mock.patch.dict(os.environ, env_clean, clear=True):
                with mock.patch("bench.probes.moe_probe_core.ZeroCopyMoEProbeCore", side_effect=lambda **kw: _FakeCore()), mock.patch(
                    "torch.cuda.current_device", return_value=0
                ):
                    mr.initialize()
                fm = types.SimpleNamespace(is_decode=lambda: True, is_idle=lambda: False)
                req = types.SimpleNamespace(rid="r1", origin_input_ids=[1, 2], output_ids=[])
                batch = types.SimpleNamespace(reqs=[req], forward_mode=fm, seq_lens_cpu=None)
                fb = types.SimpleNamespace(input_ids=torch.zeros((16,), dtype=torch.int64))
                tpw.forward_batch_generation(batch, fb)
                self.assertEqual(recorded_padded[-1], 320)
        finally:
            sys.meta_path[:] = saved_meta

    def test_serving_probe_server_end_ns_before_send_and_zero_budget_with_prompt_len(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            http_trace = tdir / "http.jsonl"
            mod = _load_module(
                "bench/probes/vllm_waveform_v3/serving_probe.py",
                "_paf_sp_f2",
                {"MOE_PROBE_MODE": "off", "AGENT_HTTP_TRACE": str(http_trace)},
            )
            clock = [1000]

            def _tick() -> int:
                clock[0] += 10
                return clock[0]

            # 1) Streaming data: [DONE] with more_body=True -> stamped BEFORE await send, not overwritten later
            send_times_done: list[int] = []

            async def _sse_app(scope, receive, send):
                await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
                await send({"type": "http.response.body", "body": b'data: {"id":"c1","choices":[{"delta":{"content":"a"}}]}\n\n', "more_body": True})
                await send({"type": "http.response.body", "body": b"data: [DONE]\n\n", "more_body": True})
                await send({"type": "http.response.body", "body": b"", "more_body": False})

            async def _send_done(msg):
                if msg["type"] == "http.response.body" and b"[DONE]" in (msg.get("body") or b""):
                    send_times_done.append(_tick())
                    clock[0] += 5000  # Simulate slow socket flush

            scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}
            with mock.patch.dict(os.environ, {"AGENT_HTTP_TRACE": str(http_trace)}, clear=False), mock.patch.object(
                mod.time, "monotonic_ns", side_effect=_tick
            ):
                asyncio.run(mod.ChatTiming(_sse_app)(scope, None, _send_done))
            rec_sse = json.loads(http_trace.read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(len(send_times_done), 1)
            self.assertLess(rec_sse["server_end_ns"], send_times_done[0])
            self.assertLessEqual(rec_sse["first_stream_output_ns"], rec_sse["server_end_ns"])

            # 2) Non-streaming more_body=False -> stamped BEFORE await send
            send_times_ns: list[int] = []

            async def _json_app(scope, receive, send):
                await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body", "body": b'{"id":"c2"}', "more_body": False})

            async def _send_json(msg):
                if msg["type"] == "http.response.body":
                    send_times_ns.append(_tick())
                    clock[0] += 5000

            with mock.patch.dict(os.environ, {"AGENT_HTTP_TRACE": str(http_trace)}, clear=False), mock.patch.object(
                mod.time, "monotonic_ns", side_effect=_tick
            ):
                asyncio.run(mod.ChatTiming(_json_app)(scope, None, _send_json))
            rec_json = json.loads(http_trace.read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(len(send_times_ns), 1)
            self.assertLess(rec_json["server_end_ns"], send_times_ns[0])

            # 3) Explicit max_tokens_budget=0 with prompt_len=100 < max_model_len stays 0
            sp = types.SimpleNamespace(max_tokens=99, min_tokens=0, ignore_eos=False, stop=[], stop_token_ids=[])
            mod._force_sampling_params_len(
                sp,
                {"completion_tokens": 50, "stopped_by_eos": False},
                prompt_len=100,
                max_model_len=65536,
                max_tokens_budget=0,
            )
            self.assertEqual(sp.max_tokens, 0)

    def test_sglang_adapter_prefill_cg_max_bs_and_sub_priority_boundary(self) -> None:
        self.assertEqual(
            sglang_adapter._extract_sglang_cuda_graph_max_bs(
                ["--cuda-graph-max-bs-decode=256", "--cuda-graph-max-bs-prefill=512"]
            ),
            512,
        )
        self.assertEqual(
            sglang_adapter._extract_sglang_cuda_graph_max_bs(
                ["--cuda-graph-max-bs-prefill", "768", "--cuda-graph-max-bs", "384"]
            ),
            768,
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_py = td_p / "py"
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            env_clean = {k: v for k, v in os.environ.items() if k != "SGLANG_BENCH_CUDA_GRAPH_MAX_BS"}
            with mock.patch.dict(os.environ, env_clean, clear=True), mock.patch.object(
                sglang_adapter, "SGLANG_PYTHON", fake_py
            ):
                mgr = _DummyMgr(td_p, extra=["--cuda-graph-max-bs-decode=128", "--cuda-graph-max-bs-prefill=640"])
                _, s_env = sglang_adapter.SglangEngineAdapter().build_launch_cmd_and_env(mgr, td_p / "h", td_p / "b")
                self.assertEqual(s_env["SGLANG_BENCH_CUDA_GRAPH_MAX_BS"], "640")

        # `sub_priority="1"` must NOT be matched as `priority="1"` (boundary anchor)
        body = "\n".join([
            'sglang:num_running_reqs{model="m",sub_priority="1"} 5.0',
            'sglang:token_usage{sub_priority="2"} 0.42',
            'sglang:token_usage{model="m", priority="0"} 0.99',
        ])
        parsed = sglang_adapter.values_from_sglang_metrics(body)
        self.assertEqual(parsed["num_requests_running"], 5.0)
        self.assertAlmostEqual(parsed["kv_cache_usage_perc"], 0.42)

    def test_lmdeploy_shim_pops_sid_on_preprocess_and_clears_on_reset(self) -> None:
        mod = _load_module("bench/probes/lmdeploy_shim/sitecustomize.py", "_paf_lmd_f2", {"BENCH_LMDEPLOY_SHIM_ACTIVE": "0"})
        captured_mw: list[Any] = []
        evicted_calls: list[int] = []

        class _FakeApp:
            def add_middleware(self, cls):
                captured_mw.append(cls)

        class _FakeAsyncEngine:
            async def preprocess(self, *a, **kw):
                return types.SimpleNamespace(inputs={"input_ids": [1, 2]}, session=types.SimpleNamespace(session_id="chatcmpl-s1"), gen_config=None)

        class _FakeInputsMaker:
            def _make_forward_inputs(self, prefill, enable_empty=False):
                return self._payload

        class _FakeModelAgent:
            def build_graph_runner(self, *a, **kw): return None
            def warmup(self, *a, **kw): return None
            async def _async_step(self, *a, **kw): return "ok"
            async def _async_model_forward(self, inp, *a, **kw): return "fwd"
            async def async_sampling_logits(self, *a, **kw): return None, None, None, None

        fake_api = types.SimpleNamespace(
            create_lifespan_handler=lambda bc, ae, ctx: None,
            mount_metrics=lambda app, cfg: app,
        )
        saved_meta = list(sys.meta_path)
        try:
            with mock.patch.dict(os.environ, {"MOE_PROBE_MODE": "off"}, clear=False):
                mod._install_lmdeploy_lazy_hooks()
                finder = sys.meta_path[0]
                _trigger_finder(finder, "lmdeploy.serve.openai.api_server", fake_api)
                _trigger_finder(finder, "lmdeploy.serve.core.async_engine", types.SimpleNamespace(AsyncEngine=_FakeAsyncEngine))
                _trigger_finder(finder, "lmdeploy.pytorch.engine.inputs_maker", types.SimpleNamespace(InputsMakerAsync=_FakeInputsMaker))
                _trigger_finder(finder, "lmdeploy.pytorch.engine.model_agent.agent", types.SimpleNamespace(BaseModelAgent=_FakeModelAgent))

                trie = types.SimpleNamespace(evict=lambda n: (evicted_calls.append(n) or 3))
                ctx = types.SimpleNamespace(async_engine=types.SimpleNamespace(engine=types.SimpleNamespace(scheduler=types.SimpleNamespace(block_trie=trie))))
                fake_api.create_lifespan_handler(None, None, ctx)
                app = _FakeApp()
                fake_api.mount_metrics(app, None)
                mw = captured_mw[0](lambda *a: None)

                ma = _FakeModelAgent()
                ma.device = "cpu"
                ma.build_graph_runner()
                im = _FakeInputsMaker()
                ae = _FakeAsyncEngine()

                class _SpyHist:
                    def __init__(self) -> None:
                        self.calls = 0
                    def __len__(self) -> int: return 2
                    def __getitem__(self, s): return self
                    def tolist(self):
                        self.calls += 1
                        return [1, 2]

                spy = _SpyHist()
                seq = types.SimpleNamespace(session_id="chatcmpl-s1", output_start_pos=0, history_cache=spy)
                im._payload = {"running": [seq], "inputs": None, "delta": object()}
                p1 = im._make_forward_inputs(False)
                asyncio.run(ma._async_step(_bench_seq_specs=p1["_bench_seq_specs"]))
                im._make_forward_inputs(False)
                self.assertEqual(spy.calls, 1)

                # New preprocess for reused sid pops it from sid_admitted_cids -> next _make_forward_inputs reads history_cache again
                asyncio.run(ae.preprocess())
                p3 = im._make_forward_inputs(False)
                self.assertEqual(spy.calls, 2)
                asyncio.run(ma._async_step(_bench_seq_specs=p3["_bench_seq_specs"]))
                im._make_forward_inputs(False)
                self.assertEqual(spy.calls, 2)

                # /__bench_reset_cache clears in-place
                msgs: list[dict[str, Any]] = []
                async def _send(m): msgs.append(m)
                asyncio.run(mw({"type": "http", "method": "POST", "path": "/__bench_reset_cache"}, None, _send))
                self.assertEqual(msgs[0]["status"], 200)
                im._make_forward_inputs(False)
                self.assertEqual(spy.calls, 3)
        finally:
            sys.meta_path[:] = saved_meta

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_record_mode_pack_kernel_runs_on_main_stream_cuda(self) -> None:
        from bench.probes import moe_probe_core as mpc
        from bench.probes.vllm_waveform_v3 import serving_batch_worker as sbw

        non_default_st = torch.cuda.Stream()
        self.assertNotEqual(non_default_st.cuda_stream, torch.cuda.current_stream().cuda_stream)

        # 1) ZeroCopyMoEProbeCore.on_step_end
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            env = {
                "MOE_PROBE_MODE": "record",
                "MOE_TRACE_DIR": str(tdir),
                "MOE_MAX_ROWS": "32",
                "MOE_CAPTURE_ARENA_TOKENS": "128",
            }
            with mock.patch.dict(os.environ, env, clear=False), mock.patch("threading.Thread"):
                core = ZeroCopyMoEProbeCore(engine_name="sglang", device="cuda:0", num_layers=2, top_k=4, num_experts=32)
            core._moe_d2h_pending = True
            core._moe_d2h_done_event.record(core._moe_d2h_stream)
            observed_streams: list[int] = []
            real_kernel = mpc._pack_layer_major_i32_to_packed_kernel

            class _SpyKernel:
                def __getitem__(self, grid):
                    def _launch(*a, **kw):
                        observed_streams.append(torch.cuda.current_stream().cuda_stream)
                        return real_kernel[grid](*a, **kw)
                    return _launch

            slices = [("chatcmpl-1", 0, 4, 0, 4)]
            core.on_step_begin(slices, 4)
            with mock.patch.object(mpc, "_pack_layer_major_i32_to_packed_kernel", _SpyKernel()):
                core.on_step_end(before_ns=1, slices=slices, main_stream=non_default_st)
            torch.cuda.synchronize()
            self.assertEqual(observed_streams, [non_default_st.cuda_stream])

        # 2) BatchTraceWorker.execute_model
        w = sbw.BatchTraceWorker.__new__(sbw.BatchTraceWorker)
        w.device = "cuda:0"
        w._is_trace_leader = lambda: True
        w._probe_mode = "record"
        w._recording_enabled = True
        w._trace_suppress_depth = 0
        w._moe_max_rows = 32
        w._moe_is_cuda = True
        w._moe_num_layers = 2
        w._moe_top_k = 4
        w._moe_block_k = 4
        w._moe_use_i16 = False
        w._moe_static_buf = torch.zeros((2, 32, 4), dtype=torch.int32, device="cuda:0")
        w._moe_gpu_u8_scratch = torch.zeros((32, 2, 4), dtype=torch.uint8, device="cuda:0")
        w._capture_arena = torch.zeros((128, 2, 4), dtype=torch.uint8, pin_memory=True)
        w._capture_cursor = 0
        w._overflow_chunks = []
        w._overflow_cursor = 0
        w._capture_steps = []
        w._moe_d2h_stream = torch.cuda.Stream()
        w._moe_d2h_done_event = torch.cuda.Event()
        w._moe_d2h_done_event.record(w._moe_d2h_stream)
        w._moe_d2h_pending = True
        w.model_runner = types.SimpleNamespace(main_stream=lambda: non_default_st)
        observed_w_streams: list[int] = []
        real_w_kernel = sbw._pack_layer_major_i32_to_packed_kernel

        class _SpyWKernel:
            def __getitem__(self, grid):
                def _launch(*a, **kw):
                    observed_w_streams.append(torch.cuda.current_stream().cuda_stream)
                    return real_w_kernel[grid](*a, **kw)
                return _launch

        def _fake_super_exec(self_obj, so):
            self_obj._pending_step_slices = [("chatcmpl-1", 0, 4, 0, 4)]
            self_obj._pending_step_num_tokens = 4
            return "ok"

        with mock.patch.object(sbw.OrigBatchTraceWorker, "execute_model", _fake_super_exec), mock.patch.object(
            sbw, "_pack_layer_major_i32_to_packed_kernel", _SpyWKernel()
        ):
            w.execute_model(None)
        torch.cuda.synchronize()
        self.assertEqual(observed_w_streams, [non_default_st.cuda_stream])

    def test_worker_ipc_exception_ack_includes_cmd_id(self) -> None:
        from bench.probes.vllm_waveform_v3 import serving_batch_worker as sbw

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            w = sbw.BatchTraceWorker.__new__(sbw.BatchTraceWorker)
            w._probe_trace_dir = tdir
            w._cmd_lock = threading.Lock()
            w._moe_d2h_stream = None
            w._capture_cursor = 0
            w._overflow_chunks = []
            w._overflow_cursor = 0
            w._capture_steps = []
            w._rec_X = {}
            w._rec_Y = {}
            w._recording_enabled = False
            w._moe_d2h_pending = False

            t = threading.Thread(target=w._watch_solo_task_commands, daemon=True)
            t.start()
            ipc_dir = tdir / "ipc"
            req_f = ipc_dir / "cmd_req.json"
            ack_f = ipc_dir / "cmd_ack.json"
            deadline = time.monotonic() + 2.0
            while not ipc_dir.is_dir() and time.monotonic() < deadline:
                time.sleep(0.01)

            # Missing out_dir raises KeyError -> ack must carry cmd_id
            req_f.write_text(json.dumps({"cmd_id": "err-42", "action": "flush_task"}), encoding="utf-8")
            deadline = time.monotonic() + 2.0
            while not ack_f.is_file() and time.monotonic() < deadline:
                time.sleep(0.01)
            ack = json.loads(ack_f.read_text(encoding="utf-8"))
            ack_f.unlink()
            self.assertFalse(ack["ok"])
            self.assertEqual(ack.get("cmd_id"), "err-42")

            # Cleanly stop watcher
            req_f.write_text(json.dumps({"cmd_id": "stop-1", "action": "stop_watcher"}), encoding="utf-8")
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive())

if __name__ == "__main__":
    unittest.main()
