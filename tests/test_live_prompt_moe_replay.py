"""Unit tests for Live Prompt Execution + Decode-Anchored MoE Replay across all 4 engines."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest import mock

import numpy as np
import torch

from bench.probes.moe_probe_core import (
    BatchStepTraceWriter,
    ZeroCopyMoEProbeCore,
    clamp_replay_max_tokens,
    fill_moe_replay_stage_slice,
)
from bench.probes.shm_req_map import CURRENT_CANONICAL_RID


def _make_distinct_dense(
    p_rec: int,
    c_len: int,
    num_layers: int,
    top_k: int,
    num_experts: int,
    dtype: Any,
) -> np.ndarray:
    """Create a dense array [p_rec + c_len, L, K] where every (pos, layer, k) has a recognizable pattern."""
    total = p_rec + c_len
    pos = np.arange(total, dtype=np.int32)[:, None, None]
    lay = np.arange(num_layers, dtype=np.int32)[None, :, None]
    kk = np.arange(top_k, dtype=np.int32)[None, None, :]
    arr = ((pos * 7 + lay * 3 + kk * 5) % num_experts).astype(dtype)
    if num_experts > 256:
        # Ensure high expert IDs [256, num_experts) appear so any uint8 truncation would fail immediately
        arr[:, :, 0] = (256 + ((pos[:, :, 0] * 11 + lay[:, :, 0]) % (num_experts - 256))).astype(dtype)
    return arr


def _load_shim_module(rel_path: str, env_disable: dict[str, str], mod_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        mod_name,
        str(Path(__file__).resolve().parents[1] / rel_path),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, env_disable, clear=False):
        spec.loader.exec_module(mod)
    return mod


def _trigger_meta_path_patch(finder: Any, fullname: str, fake_mod: Any) -> None:
    dummy_loader = types.SimpleNamespace(exec_module=lambda m: None)
    dummy_spec = types.SimpleNamespace(loader=dummy_loader)
    with mock.patch.object(sys, "meta_path", [finder, types.SimpleNamespace(find_spec=lambda *a: dummy_spec)]):
        sp_obj = finder.find_spec(fullname, None)
    assert sp_obj is not None, f"Finder did not match {fullname}"
    sp_obj.loader.exec_module(fake_mod)


class TestDecodeAnchoredMoESlice(unittest.TestCase):
    def _run_scenario(
        self,
        *,
        p_rec: int,
        p_actual: int,
        c_len: int,
        prefill_chunks: list[int],
        num_layers: int = 4,
        top_k: int = 8,
        num_experts: int = 256,
        dense_dtype: Any = np.uint8,
        packed_dtype: Any = np.uint8,
    ) -> None:
        assert sum(prefill_chunks) == p_actual
        base_off = 5
        seq_cap = p_rec + c_len
        rec_turn = _make_distinct_dense(p_rec, c_len, num_layers, top_k, num_experts, dense_dtype)
        dense = np.zeros((base_off + seq_cap + 3, num_layers, top_k), dtype=dense_dtype)
        dense[base_off : base_off + seq_cap] = rec_turn

        max_rows = max(p_actual, p_rec) + 16
        stage_np = np.full((max_rows, num_layers, top_k), 0, dtype=packed_dtype)

        total_fb = 0
        total_pre_anc = 0
        total_dec_anc = 0

        # 1) Chunked prefill
        pos0 = 0
        r_cursor = 2  # non-zero offset to test r0 placement
        window = min(p_rec, 64)
        for chunk in prefill_chunks:
            fb, pre_anc, dec_anc = fill_moe_replay_stage_slice(
                stage_np=stage_np,
                dense=dense,
                base_off=base_off,
                seq_cap=seq_cap,
                pos0=pos0,
                s_tok=chunk,
                r0=r_cursor,
                packed_np_dtype=packed_dtype,
                num_layers=num_layers,
                top_k=top_k,
                num_experts=num_experts,
                prompt_replay_mode="live",
                p_rec=p_rec,
                p_actual=p_actual,
            )
            total_fb += fb
            total_pre_anc += pre_anc
            total_dec_anc += dec_anc

            # Verify every single prefill row
            for i in range(chunk):
                p_live = pos0 + i
                if p_live < p_rec:
                    expected_row = rec_turn[p_live].astype(packed_dtype)
                else:
                    src_idx = p_rec - 1 - ((p_live - p_rec) % window)
                    self.assertGreaterEqual(src_idx, max(0, p_rec - 64))
                    self.assertLess(src_idx, p_rec)  # NEVER read recorded decode rows!
                    expected_row = rec_turn[src_idx].astype(packed_dtype)
                np.testing.assert_array_equal(stage_np[r_cursor + i], expected_row)

            pos0 += chunk
            r_cursor += chunk

        expected_extra = max(0, p_actual - p_rec) if p_actual != p_rec else 0
        self.assertEqual(total_pre_anc, expected_extra)
        self.assertEqual(total_dec_anc, 0)
        self.assertEqual(total_fb, 0)

        # 2) Decode steps 0..c_len-1
        for d in range(c_len):
            fb, pre_anc, dec_anc = fill_moe_replay_stage_slice(
                stage_np=stage_np,
                dense=dense,
                base_off=base_off,
                seq_cap=seq_cap,
                pos0=p_actual + d,
                s_tok=1,
                r0=d,
                packed_np_dtype=packed_dtype,
                num_layers=num_layers,
                top_k=top_k,
                num_experts=num_experts,
                prompt_replay_mode="live",
                p_rec=p_rec,
                p_actual=p_actual,
            )
            self.assertEqual(fb, 0)
            self.assertEqual(pre_anc, 0)
            expected_dec_inc = 1 if p_actual != p_rec else 0
            self.assertEqual(dec_anc, expected_dec_inc)
            total_dec_anc += dec_anc
            np.testing.assert_array_equal(stage_np[d], rec_turn[p_rec + d].astype(packed_dtype))

        self.assertEqual(total_dec_anc, c_len if p_actual != p_rec else 0)

    def test_delta_zero_fast_path(self) -> None:
        self._run_scenario(p_rec=80, p_actual=80, c_len=10, prefill_chunks=[50, 30])

    def test_delta_plus_one_aslr(self) -> None:
        self._run_scenario(p_rec=100, p_actual=101, c_len=12, prefill_chunks=[101])

    def test_delta_plus_40_chunked_across_p_rec_and_p_actual(self) -> None:
        self._run_scenario(p_rec=100, p_actual=140, c_len=10, prefill_chunks=[70, 45, 25])

    def test_delta_minus_40_chunked(self) -> None:
        self._run_scenario(p_rec=100, p_actual=60, c_len=10, prefill_chunks=[35, 25])

    def test_delta_plus_100_wraps_tail_window_and_short_prompt_uint16_to_int16(self) -> None:
        self._run_scenario(
            p_rec=100,
            p_actual=200,
            c_len=8,
            prefill_chunks=[90, 50, 60],
            num_layers=4,
            top_k=6,
            num_experts=384,
            dense_dtype=np.uint16,
            packed_dtype=np.int16,
        )
        self._run_scenario(
            p_rec=10,
            p_actual=35,
            c_len=6,
            prefill_chunks=[8, 12, 15],
            num_layers=4,
            top_k=6,
            num_experts=384,
            dense_dtype=np.uint16,
            packed_dtype=np.int16,
        )

    def test_single_slice_straddling_p_rec_and_p_actual(self) -> None:
        p_rec, p_actual, c_len = 20, 25, 8
        L, K, E = 4, 8, 256
        dense = _make_distinct_dense(p_rec, c_len, L, K, E, np.uint8)
        stage_np = np.zeros((32, L, K), dtype=np.uint8)
        fb, pre_anc, dec_anc = fill_moe_replay_stage_slice(
            stage_np=stage_np,
            dense=dense,
            base_off=0,
            seq_cap=p_rec + c_len,
            pos0=15,
            s_tok=14,
            r0=1,
            packed_np_dtype=np.uint8,
            num_layers=L,
            top_k=K,
            num_experts=E,
            prompt_replay_mode="live",
            p_rec=p_rec,
            p_actual=p_actual,
        )
        self.assertEqual((fb, pre_anc, dec_anc), (0, 5, 4))
        np.testing.assert_array_equal(stage_np[1:6], dense[15:20])
        for i in range(5):
            expected_idx = p_rec - 1 - (i % min(p_rec, 64))
            np.testing.assert_array_equal(stage_np[6 + i], dense[expected_idx])
        np.testing.assert_array_equal(stage_np[11:15], dense[20:24])

    def test_genuine_decode_overflow_and_max_rows_clamp(self) -> None:
        p_rec, p_actual, c_len = 20, 23, 4
        L, K, E = 4, 8, 256
        dense = _make_distinct_dense(p_rec, c_len, L, K, E, np.uint8)
        stage_np = np.zeros((10, L, K), dtype=np.uint8)
        fb, pre_anc, dec_anc = fill_moe_replay_stage_slice(
            stage_np=stage_np,
            dense=dense,
            base_off=0,
            seq_cap=p_rec + c_len,
            pos0=p_actual + 3,
            s_tok=3,
            r0=2,
            packed_np_dtype=np.uint8,
            num_layers=L,
            top_k=K,
            num_experts=E,
            prompt_replay_mode="live",
            p_rec=p_rec,
            p_actual=p_actual,
        )
        self.assertEqual((fb, pre_anc, dec_anc), (2, 0, 1))
        np.testing.assert_array_equal(stage_np[2], dense[p_rec + 3])
        self.assertTrue(bool((stage_np[3:5] < E).all()))

        fb2, pre_anc2, dec_anc2 = fill_moe_replay_stage_slice(
            stage_np=stage_np,
            dense=dense,
            base_off=0,
            seq_cap=p_rec + c_len,
            pos0=0,
            s_tok=50,
            r0=7,
            packed_np_dtype=np.uint8,
            num_layers=L,
            top_k=K,
            num_experts=E,
            prompt_replay_mode="live",
            p_rec=p_rec,
            p_actual=p_actual,
        )
        self.assertEqual((fb2, pre_anc2, dec_anc2), (0, 0, 0))
        np.testing.assert_array_equal(stage_np[7:10], dense[0:3])


class TestZeroCopyMoEProbeCoreLiveAndOverride(unittest.TestCase):
    def _build_bundle(
        self,
        tdir: Path,
        *,
        num_layers: int,
        top_k: int,
        num_experts: int,
        save_dtype: Any,
    ) -> tuple[str, list[int], list[int], np.ndarray]:
        cid = "chatcmpl-t0__turn0"
        exp_X = list(range(100, 120))  # len = 20
        exp_Y = [501, 502, 503, 504]  # len = 4
        arr = _make_distinct_dense(len(exp_X), len(exp_Y), num_layers, top_k, num_experts, save_dtype)

        (tdir / "worker_tokens.pkl").write_bytes(
            pickle.dumps({cid: {"X": exp_X, "Y": exp_Y, "completion_tokens": len(exp_Y)}})
        )
        (tdir / "turn_output_lens.json").write_text(
            json.dumps(
                {cid: {"completion_tokens": len(exp_Y), "stopped_by_eos": False, "worker_sampled_len": len(exp_Y)}}
            ),
            encoding="utf-8",
        )
        np.save(tdir / "dense_experts.npy", arr)
        (tdir / "dense_offsets.json").write_text(
            json.dumps({cid: [0, int(arr.shape[0])]}),
            encoding="utf-8",
        )
        return cid, exp_X, exp_Y, arr

    def test_mixed_matched_and_unmatched_live_mode_both_dtypes(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        for num_layers, top_k, num_experts, save_dtype in (
            (4, 8, 256, np.uint8),
            (4, 6, 384, np.uint16),
        ):
            with self.subTest(E=num_experts, K=top_k):
                with tempfile.TemporaryDirectory() as td:
                    tdir = Path(td)
                    cid, exp_X, exp_Y, dense = self._build_bundle(
                        tdir,
                        num_layers=num_layers,
                        top_k=top_k,
                        num_experts=num_experts,
                        save_dtype=save_dtype,
                    )
                    batch_trace = tdir / "gpu-worker-steps.jsonl"
                    env = {
                        "MOE_PROBE_MODE": "replay_moe",
                        "MOE_PROMPT_REPLAY_MODE": "live",
                        "MOE_TRACE_DIR": str(tdir),
                        "MOE_MAX_ROWS": "128",
                        "AGENT_BATCH_TRACE": str(batch_trace),
                    }
                    with mock.patch.dict(os.environ, env, clear=False):
                        core = ZeroCopyMoEProbeCore(
                            engine_name="sglang",
                            device="cuda:0",
                            num_layers=num_layers,
                            top_k=top_k,
                            num_experts=num_experts,
                            pad_expert_mode="valid_template",
                        )
                        try:
                            core.warmup_triton_kernels()
                            actual_X = exp_X + list(range(900, 910))
                            admitted = core.resolve_and_admit_request("req_0", actual_X, explicit_canonical_rid=cid)
                            self.assertEqual(admitted, cid)
                            self.assertEqual(core.token_verified_count, 1)
                            self.assertEqual(core.token_drift_mismatches, [])
                            self.assertEqual(core.prompt_exact_match_count, 0)
                            self.assertEqual(core.prompt_drift_count, 1)
                            self.assertEqual(len(core.prompt_drift_details), 1)
                            self.assertEqual(core.prompt_drift_details[0]["len_delta"], 10)

                            unmatched_cid = core.resolve_and_admit_request(
                                "req_extra", [1, 2, 3, 4], explicit_canonical_rid="chatcmpl-extra99"
                            )
                            self.assertEqual(unmatched_cid, "chatcmpl-extra99")

                            slices = [
                                (cid, 0, 30, 0, 30),
                                (None, 0, 3, 30, 33),
                                (unmatched_cid, 0, 4, 33, 37),
                            ]
                            b_ns = core.on_step_begin(slices, 37, num_padded=48)
                            self.assertTrue(core._step_has_unmatched)
                            self.assertEqual(core._step_unmatched_ranges, [(30, 33), (33, 37)])
                            self.assertEqual(core.replay_moe_prefill_anchored_tokens, 10)
                            self.assertEqual(core.replay_moe_unmatched_tokens, 7)
                            self.assertEqual(core.replay_moe_fallback_rows, 0)

                            native = torch.randint(0, num_experts, (48, top_k), device="cuda:0", dtype=torch.int32)
                            native[30:37] = (
                                torch.arange(top_k, device="cuda:0", dtype=torch.int32)[None, :] + (num_experts - top_k)
                            )
                            for lid in range(num_layers):
                                sb = core.moe_static_buf[lid, :48]
                                self.assertTrue(bool((sb >= 0).all().item()))
                                self.assertTrue(bool((sb < num_experts).all().item()))

                                out = core.record_or_replay_layer_topk(lid, native)
                                torch.cuda.synchronize()
                                exp_direct = torch.from_numpy(dense[:20, lid, :].astype(np.int32)).to("cuda:0")
                                self.assertTrue(torch.equal(out[:20], exp_direct))
                                tail_indices = [19 - (i % 20) for i in range(10)]
                                exp_tail = torch.from_numpy(dense[tail_indices, lid, :].astype(np.int32)).to("cuda:0")
                                self.assertTrue(torch.equal(out[20:30], exp_tail))
                                self.assertTrue(torch.equal(out[30:37], native[30:37]))

                            core.on_step_end(before_ns=b_ns, slices=slices)

                            for d in range(len(exp_Y)):
                                dec_slices = [(cid, 30 + d, 1, 0, 1)]
                                db_ns = core.on_step_begin(dec_slices, 1, num_padded=8)
                                self.assertFalse(core._step_has_unmatched)
                                dec_native = torch.zeros((8, top_k), device="cuda:0", dtype=torch.int32)
                                for lid in range(num_layers):
                                    out_d = core.record_or_replay_layer_topk(lid, dec_native)
                                    torch.cuda.synchronize()
                                    exp_d = torch.from_numpy(dense[20 + d, lid, :].astype(np.int32)).to("cuda:0")
                                    self.assertTrue(torch.equal(out_d[0], exp_d))
                                core.on_step_end(before_ns=db_ns, slices=dec_slices)

                                sampled = torch.tensor([9999, 7777], device="cuda:0", dtype=torch.int64)
                                forced = core.apply_sampled_tokens_hook([cid, None], sampled)
                                torch.cuda.synchronize()
                                self.assertEqual(int(forced[0].item()), exp_Y[d])
                                self.assertEqual(int(forced[1].item()), 7777)

                            self.assertEqual(core.replay_moe_decode_anchored_tokens, len(exp_Y))
                            self.assertEqual(core.replay_moe_fallback_rows, 0)
                            self.assertEqual(core.output_verified_count, len(exp_Y))
                            self.assertEqual(core.output_token_drift_mismatches, [])

                            core.flush_audit()
                            done_path = tdir / "WORKER_FLUSH_DONE_replay_moe"
                            self.assertTrue(done_path.is_file())
                            audit = json.loads(done_path.read_text(encoding="utf-8"))
                            self.assertEqual(audit["prompt_replay_mode"], "live")
                            self.assertEqual(audit["token_verified_count"], 1)
                            self.assertEqual(audit["token_drift_mismatches"], [])
                            self.assertEqual(audit["prompt_exact_match_count"], 0)
                            self.assertEqual(audit["prompt_drift_count"], 1)
                            self.assertEqual(len(audit["prompt_drift_details"]), 1)
                            self.assertEqual(audit["output_verified_count"], len(exp_Y))
                            self.assertEqual(audit["output_token_drift_mismatches"], [])
                            self.assertEqual(audit["replay_moe_prefill_anchored_tokens"], 10)
                            self.assertEqual(audit["replay_moe_decode_anchored_tokens"], len(exp_Y))
                            self.assertEqual(audit["replay_moe_unmatched_tokens"], 7)
                            self.assertEqual(audit["replay_moe_fallback_rows"], 0)

                            step_lines = [
                                json.loads(l) for l in batch_trace.read_text(encoding="utf-8").splitlines() if l.strip()
                            ]
                            self.assertGreaterEqual(len(step_lines), 1)
                            for rec in step_lines:
                                self.assertNotIn("null", rec["tokens_by_request"])
                                self.assertNotIn(None, rec["tokens_by_request"])
                        finally:
                            core.flush_audit()

    def test_override_mode_backward_compat_audit_counters(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cid, exp_X, _, _ = self._build_bundle(
                tdir, num_layers=4, top_k=8, num_experts=256, save_dtype=np.uint8
            )
            env = {
                "MOE_PROBE_MODE": "replay_moe",
                "MOE_TRACE_DIR": str(tdir),
                "MOE_MAX_ROWS": "64",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                os.environ.pop("MOE_PROMPT_REPLAY_MODE", None)
                core = ZeroCopyMoEProbeCore(
                    engine_name="lmdeploy",
                    device="cuda:0",
                    num_layers=4,
                    top_k=8,
                    num_experts=256,
                    pad_expert_mode="valid_template",
                )
                try:
                    self.assertEqual(core._prompt_replay_mode, "override")
                    core.resolve_and_admit_request("r1", exp_X + [999], explicit_canonical_rid=cid)
                    self.assertEqual(len(core.token_drift_mismatches), 1)
                    self.assertEqual(core.token_verified_count, 0)
                    self.assertEqual(core.prompt_drift_count, 0)

                    core.on_step_begin([(None, 0, 3, 0, 3)], 3, num_padded=8)
                    self.assertFalse(core._step_has_unmatched)
                    self.assertEqual(core.replay_moe_fallback_rows, 3)
                    self.assertEqual(core.replay_moe_unmatched_tokens, 0)
                    torch.cuda.synchronize()
                    sb = core.moe_static_buf[:, :3, :]
                    self.assertTrue(bool((sb >= 0).all().item()))
                    self.assertTrue(bool((sb < 256).all().item()))

                    core.flush_audit()
                    audit = json.loads((tdir / "WORKER_FLUSH_DONE_replay_moe").read_text(encoding="utf-8"))
                    self.assertEqual(audit["prompt_replay_mode"], "override")
                    self.assertEqual(len(audit["token_drift_mismatches"]), 1)
                    self.assertEqual(audit["replay_moe_fallback_rows"], 3)
                    self.assertEqual(audit["replay_moe_unmatched_tokens"], 0)
                finally:
                    core.flush_audit()

    def test_core_kv_preemption_resume_preserves_cursor_and_prompt_len(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            L, K, E = 4, 8, 256
            cid, exp_X, exp_Y, dense = self._build_bundle(
                tdir, num_layers=L, top_k=K, num_experts=E, save_dtype=np.uint8
            )
            env = {
                "MOE_PROBE_MODE": "replay_moe",
                "MOE_PROMPT_REPLAY_MODE": "live",
                "MOE_TRACE_DIR": str(tdir),
                "MOE_MAX_ROWS": "128",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                core = ZeroCopyMoEProbeCore(
                    engine_name="sglang",
                    device="cuda:0",
                    num_layers=L,
                    top_k=K,
                    num_experts=E,
                    pad_expert_mode="valid_template",
                )
                try:
                    core.warmup_triton_kernels()
                    actual_X = exp_X + [901, 902, 903, 904, 905]  # p_actual=25 vs p_rec=20
                    core.resolve_and_admit_request("req_0", actual_X, explicit_canonical_rid=cid)
                    self.assertEqual(core.token_verified_count, 1)
                    self.assertEqual(core.prompt_drift_count, 1)
                    self.assertEqual(core._actual_prompt_lens[cid], 25)
                    self.assertEqual(core._replay_y_cursor[cid], 0)

                    # Generate k=2 tokens before KV preemption
                    for d in range(2):
                        sampled = torch.tensor([9999], device="cuda:0", dtype=torch.int64)
                        forced = core.apply_sampled_tokens_hook([cid], sampled)
                        torch.cuda.synchronize()
                        self.assertEqual(int(forced[0].item()), exp_Y[d])
                    self.assertEqual(core._replay_y_cursor[cid], 2)

                    # Simulate KV preemption-resume passing prompt + Y[0..1]
                    core.resolve_and_admit_request(
                        "req_0_resumed", actual_X + exp_Y[:2], explicit_canonical_rid=cid
                    )
                    self.assertEqual(core._replay_y_cursor[cid], 2)
                    self.assertEqual(core.token_verified_count, 1)
                    self.assertEqual(core.prompt_drift_count, 1)
                    self.assertEqual(len(core.prompt_drift_details), 1)
                    self.assertEqual(core._actual_prompt_lens[cid], 25)

                    # Subsequent decode steps d=2, 3 use original p_actual=25 and Y[2], Y[3]
                    for d in (2, 3):
                        core.on_step_begin([(cid, 25 + d, 1, 0, 1)], 1, num_padded=8)
                        dec_native = torch.zeros((8, K), device="cuda:0", dtype=torch.int32)
                        out_d = core.record_or_replay_layer_topk(0, dec_native)
                        torch.cuda.synchronize()
                        exp_row = torch.from_numpy(dense[20 + d, 0, :].astype(np.int32)).to("cuda:0")
                        self.assertTrue(torch.equal(out_d[0], exp_row))

                        sampled = torch.tensor([9999], device="cuda:0", dtype=torch.int64)
                        forced = core.apply_sampled_tokens_hook([cid], sampled)
                        torch.cuda.synchronize()
                        self.assertEqual(int(forced[0].item()), exp_Y[d])

                    self.assertEqual(core._replay_y_cursor[cid], 4)
                    self.assertEqual(core.output_verified_count, 4)
                    self.assertEqual(core.output_token_drift_mismatches, [])
                    self.assertEqual(core.replay_moe_fallback_rows, 0)
                    self.assertEqual(core.token_verified_count, 1)
                finally:
                    core.flush_audit()


class TestVllmBatchTraceWorkerLiveHooks(unittest.TestCase):
    def test_vllm_worker_live_add_prepare_select_sample_and_flush(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        from bench.probes.vllm_waveform_v3.serving_batch_worker import BatchTraceWorker

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cid = "chatcmpl-v0__turn0"
            exp_X = list(range(10, 30))  # p_rec=20
            exp_Y = [701, 702, 703]
            L, K, E = 4, 8, 256
            dense = _make_distinct_dense(len(exp_X), len(exp_Y), L, K, E, np.uint8)

            # Build lightweight BatchTraceWorker instance bypassing GPU model loading
            w = BatchTraceWorker.__new__(BatchTraceWorker)
            w._probe_mode = "replay_moe"
            w._prompt_replay_mode = "live"
            w._probe_trace_dir = tdir
            w._moe_num_layers = L
            w._moe_top_k = K
            w._moe_block_k = 8
            w._moe_num_experts = E
            w._moe_use_i16 = False
            w._moe_packed_torch_dtype = torch.uint8
            w._moe_packed_np_dtype = np.uint8
            w._moe_save_np_dtype = np.uint8
            w._moe_tp_size = 1
            w._moe_max_rows = 64
            w._moe_static_buf = torch.zeros((L, 64, K), dtype=torch.int32, device="cuda:0")
            w._moe_gpu_u8_scratch = torch.zeros((64, L, K), dtype=torch.uint8, device="cuda:0")
            w._moe_is_cuda = True
            w._stage_u8_ring = [torch.zeros((64, L, K), dtype=torch.uint8, pin_memory=True) for _ in range(4)]
            w._stage_u8_ring_np = [b.numpy() for b in w._stage_u8_ring]
            w._stage_u8 = w._stage_u8_ring[0]
            w._stage_u8_np = w._stage_u8_ring_np[0]
            w._unmatched_mask_gpu = torch.zeros((64,), dtype=torch.bool, device="cuda:0")
            w._unmatched_mask_stage_ring = [torch.zeros((64,), dtype=torch.bool, pin_memory=True) for _ in range(4)]
            w._unmatched_mask_stage_ring_np = [b.numpy() for b in w._unmatched_mask_stage_ring]
            w._stage_events = [torch.cuda.Event() for _ in range(4)]
            w._stage_event_recorded = [False] * 4
            w._stage_slot = 0
            w._turn_output_lens = {}
            w._output_overrun_tokens = 0
            w._output_overrun_details = []
            w._replay_moe_total_tokens = 0
            w._dense_experts = dense
            w._dense_offsets = {cid: [0, int(dense.shape[0])]}
            w._worker_tokens = {cid: {"X": exp_X, "Y": exp_Y}}
            w._token_drift_mismatches = []
            w._token_verified_count = 0
            w._prompt_exact_match_count = 0
            w._prompt_drift_count = 0
            w._prompt_drift_details = []
            w._output_verified_count = 0
            w._output_token_drift_mismatches = []
            w._replay_moe_steps = 0
            w._replay_moe_fallback_rows = 0
            w._replay_moe_prefill_anchored_tokens = 0
            w._replay_moe_decode_anchored_tokens = 0
            w._replay_moe_unmatched_tokens = 0
            w._recorded_prompt_lens = {}
            w._actual_prompt_lens = {}
            w._replay_y_cursor = {}
            w._step_unmatched_ranges = []
            w._step_has_unmatched = False
            w._cg_mode_counts = {}
            w._cmd_lock = mock.MagicMock()
            w._cmd_lock.__enter__ = lambda s: None
            w._cmd_lock.__exit__ = lambda s, *a: None
            w._flushed = False
            w._trace_suppress_depth = 0

            staged_writes: list[tuple[int, int, list[int]]] = []
            w._tr_state = types.SimpleNamespace(
                trace_len=types.SimpleNamespace(np=np.zeros((8,), dtype=np.int32)),
                trace_token_ids=types.SimpleNamespace(stage_write=lambda idx, off, toks: staged_writes.append((idx, off, list(toks)))),
                apply_staged_writes=lambda: None,
            )

            sample_returns: list[Any] = []

            class _FakeRunner:
                def __init__(self) -> None:
                    self.req_states = types.SimpleNamespace(
                        req_id_to_index={f"{cid}-deadbeef": 0, "chatcmpl-extra-12345678": 1},
                        prompt_len=types.SimpleNamespace(np=np.array([25, 3], dtype=np.int32)),
                    )

                def add_requests(self, scheduler_output: Any) -> None:
                    pass

                def prepare_inputs(self, scheduler_output: Any, batch_req_state: Any, batch_desc: Any, num_active_loras: Any) -> Any:
                    return scheduler_output

                def sample_tokens(self, grammar_output: Any) -> Any:
                    return sample_returns.pop(0)

            w.model_runner = _FakeRunner()
            w._install_runner_wrappers()

            # 1) Admit matched req with +5 prompt drift (p_actual=25 vs p_rec=20) + unmatched extra req
            actual_X = exp_X + [901, 902, 903, 904, 905]
            sched_new = types.SimpleNamespace(
                scheduled_new_reqs=[
                    types.SimpleNamespace(req_id=f"{cid}-deadbeef", prompt_len=25, prefill_token_ids=actual_X),
                    types.SimpleNamespace(req_id="chatcmpl-extra-12345678", prompt_len=3, prefill_token_ids=[1, 2, 3]),
                ]
            )
            w.model_runner.add_requests(sched_new)
            self.assertEqual(w._token_verified_count, 1)
            self.assertEqual(w._token_drift_mismatches, [])
            self.assertEqual(w._prompt_drift_count, 1)
            self.assertEqual(w._prompt_drift_details[0]["len_delta"], 5)
            self.assertEqual(staged_writes, [(0, 0, exp_Y)])

            # 2) Mixed prepare_inputs: matched prefill [0..25) + unmatched [0..3) at rows [25..28)
            ib = types.SimpleNamespace(
                num_reqs=2,
                num_tokens=28,
                num_tokens_after_padding=32,
                req_ids=[f"{cid}-deadbeef", "chatcmpl-extra-12345678"],
                query_start_loc_np=np.array([0, 25, 28], dtype=np.int32),
                num_computed_tokens_np=np.array([0, 0], dtype=np.int32),
                num_scheduled_tokens=np.array([25, 3], dtype=np.int32),
            )
            batch_desc = types.SimpleNamespace(cg_mode=types.SimpleNamespace(name="NONE"))
            w.model_runner.prepare_inputs(ib, None, batch_desc, 0)
            self.assertTrue(w._step_has_unmatched)
            self.assertEqual(w._step_unmatched_ranges, [(25, 28)])
            self.assertEqual(w._replay_moe_prefill_anchored_tokens, 5)
            self.assertEqual(w._replay_moe_unmatched_tokens, 3)
            self.assertEqual(w._replay_moe_fallback_rows, 0)

            native_ids = torch.full((32, K), 42, dtype=torch.int32, device="cuda:0")
            native_ids[25:28] = 222
            dummy_w = torch.ones((32, K), dtype=torch.float32, device="cuda:0")
            _, out_ids = w._zero_copy_replay_select_experts(
                0, lambda *a, **kw: (dummy_w, native_ids), None, None, torch.int32
            )
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out_ids[:20], torch.from_numpy(dense[:20, 0, :].astype(np.int32)).to("cuda:0")))
            self.assertTrue(torch.equal(out_ids[25:28], native_ids[25:28]))

            # 3) Decode steps 0..2 -> verify decode anchoring & sample_tokens output verification
            for d, y_tok in enumerate(exp_Y):
                ib_dec = types.SimpleNamespace(
                    num_reqs=1,
                    num_tokens=1,
                    num_tokens_after_padding=8,
                    req_ids=[f"{cid}-deadbeef"],
                    query_start_loc_np=np.array([0, 1], dtype=np.int32),
                    num_computed_tokens_np=np.array([25 + d], dtype=np.int32),
                    num_scheduled_tokens=np.array([1], dtype=np.int32),
                )
                w.model_runner.prepare_inputs(ib_dec, None, batch_desc, 0)
                self.assertFalse(w._step_has_unmatched)
                _, out_d = w._zero_copy_replay_select_experts(
                    1, lambda *a, **kw: (dummy_w[:8], native_ids[:8]), None, None, torch.int32
                )
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_d[0], torch.from_numpy(dense[20 + d, 1, :].astype(np.int32)).to("cuda:0")))

                mro = types.SimpleNamespace(req_ids=[f"{cid}-deadbeef"], sampled_token_ids=[[y_tok]])
                sample_returns.append(types.SimpleNamespace(get_output=lambda _m=mro: _m))
                res = w.model_runner.sample_tokens(None)
                res.get_output()

            self.assertEqual(w._replay_moe_decode_anchored_tokens, 3)
            self.assertEqual(w._replay_moe_fallback_rows, 0)
            self.assertEqual(w._output_verified_count, 3)
            self.assertEqual(w._output_token_drift_mismatches, [])

            w._flush_probe_data()
            audit = json.loads((tdir / "WORKER_FLUSH_DONE_replay_moe").read_text(encoding="utf-8"))
            self.assertEqual(audit["prompt_replay_mode"], "live")
            self.assertEqual(audit["output_verified_count"], 3)
            self.assertEqual(audit["output_token_drift_mismatches"], [])
            self.assertEqual(audit["replay_moe_prefill_anchored_tokens"], 5)
            self.assertEqual(audit["replay_moe_decode_anchored_tokens"], 3)
            self.assertEqual(audit["replay_moe_unmatched_tokens"], 3)
            self.assertEqual(audit["replay_moe_fallback_rows"], 0)

    def test_vllm_worker_kv_preemption_resume_preserves_cursor_and_deduplicates_prompt(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        from bench.probes.vllm_waveform_v3.serving_batch_worker import BatchTraceWorker

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cid = "chatcmpl-preempt0__turn0"
            cid_behind = "chatcmpl-preempt1__turn0"
            exp_X = list(range(10, 30))  # p_rec=20
            exp_Y = [701, 702, 703, 704, 705]  # len=5
            actual_X = exp_X + [901, 902, 903, 904, 905]  # p_len=25 (+5 drift)
            L, K, E = 4, 8, 256
            dense = _make_distinct_dense(len(exp_X), len(exp_Y), L, K, E, np.uint8)

            w = BatchTraceWorker.__new__(BatchTraceWorker)
            w._probe_mode = "replay_moe"
            w._prompt_replay_mode = "live"
            w._probe_trace_dir = tdir
            w._moe_num_layers = L
            w._moe_top_k = K
            w._moe_block_k = 8
            w._moe_num_experts = E
            w._moe_use_i16 = False
            w._moe_packed_torch_dtype = torch.uint8
            w._moe_packed_np_dtype = np.uint8
            w._moe_save_np_dtype = np.uint8
            w._moe_tp_size = 1
            w._moe_max_rows = 64
            w._moe_static_buf = torch.zeros((L, 64, K), dtype=torch.int32, device="cuda:0")
            w._moe_gpu_u8_scratch = torch.zeros((64, L, K), dtype=torch.uint8, device="cuda:0")
            w._moe_is_cuda = True
            w._stage_u8_ring = [torch.zeros((64, L, K), dtype=torch.uint8, pin_memory=True) for _ in range(4)]
            w._stage_u8_ring_np = [b.numpy() for b in w._stage_u8_ring]
            w._stage_u8 = w._stage_u8_ring[0]
            w._stage_u8_np = w._stage_u8_ring_np[0]
            w._unmatched_mask_gpu = torch.zeros((64,), dtype=torch.bool, device="cuda:0")
            w._unmatched_mask_stage_ring = [torch.zeros((64,), dtype=torch.bool, pin_memory=True) for _ in range(4)]
            w._unmatched_mask_stage_ring_np = [b.numpy() for b in w._unmatched_mask_stage_ring]
            w._stage_events = [torch.cuda.Event() for _ in range(4)]
            w._stage_event_recorded = [False] * 4
            w._stage_slot = 0
            w._turn_output_lens = {}
            w._output_overrun_tokens = 0
            w._output_overrun_details = []
            w._replay_moe_total_tokens = 0
            w._dense_experts = dense
            w._dense_offsets = {cid: [0, int(dense.shape[0])], cid_behind: [0, int(dense.shape[0])]}
            w._worker_tokens = {cid: {"X": exp_X, "Y": exp_Y}, cid_behind: {"X": exp_X, "Y": exp_Y}}
            w._token_drift_mismatches = []
            w._token_verified_count = 0
            w._prompt_exact_match_count = 0
            w._prompt_drift_count = 0
            w._prompt_drift_details = []
            w._output_verified_count = 0
            w._output_token_drift_mismatches = []
            w._replay_moe_steps = 0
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
            w._cmd_lock = mock.MagicMock()
            w._cmd_lock.__enter__ = lambda s: None
            w._cmd_lock.__exit__ = lambda s, *a: None
            w._flushed = False
            w._trace_suppress_depth = 0

            staged_writes: list[tuple[int, int, list[int]]] = []
            w._tr_state = types.SimpleNamespace(
                trace_len=types.SimpleNamespace(np=np.zeros((8,), dtype=np.int32)),
                trace_token_ids=types.SimpleNamespace(
                    stage_write=lambda idx, off, toks: staged_writes.append((idx, off, list(toks)))
                ),
                apply_staged_writes=lambda: None,
            )

            sample_returns: list[Any] = []
            w_rid = f"{cid}-deadbeef"
            w_rid_behind = f"{cid_behind}-cafebabe"

            class _FakeRunner:
                def __init__(self) -> None:
                    self.req_states = types.SimpleNamespace(
                        req_id_to_index={w_rid: 0, w_rid_behind: 1},
                        prompt_len=types.SimpleNamespace(np=np.array([25, 25, 0, 25, 0, 0, 0, 0], dtype=np.int32)),
                    )

                def add_requests(self, scheduler_output: Any) -> None:
                    pass

                def prepare_inputs(self, scheduler_output: Any, batch_req_state: Any, batch_desc: Any, num_active_loras: Any) -> Any:
                    return scheduler_output

                def sample_tokens(self, grammar_output: Any) -> Any:
                    return sample_returns.pop(0)

            w.model_runner = _FakeRunner()
            w._install_runner_wrappers()
            batch_desc = types.SimpleNamespace(cg_mode=types.SimpleNamespace(name="NONE"))
            native_ids = torch.full((32, K), 42, dtype=torch.int32, device="cuda:0")
            dummy_w = torch.ones((32, K), dtype=torch.float32, device="cuda:0")

            # 1) Initial admission at req_idx=0
            w.model_runner.add_requests(
                types.SimpleNamespace(
                    scheduled_new_reqs=[
                        types.SimpleNamespace(req_id=w_rid, prompt_len=25, prefill_token_ids=actual_X),
                    ]
                )
            )
            self.assertEqual(w._token_verified_count, 1)
            self.assertEqual(w._prompt_drift_count, 1)
            self.assertEqual(len(w._prompt_drift_details), 1)
            self.assertEqual(w._actual_prompt_lens[cid], 25)
            self.assertEqual(w._replay_y_cursor[cid], 0)
            self.assertEqual(staged_writes[-1], (0, 0, exp_Y))

            # 2) Generate k=2 tokens (Y[0], Y[1]) before KV preemption
            for y_tok in exp_Y[:2]:
                mro = types.SimpleNamespace(req_ids=[w_rid], sampled_token_ids=[[y_tok]])
                sample_returns.append(types.SimpleNamespace(get_output=lambda _m=mro: _m))
                w.model_runner.sample_tokens(None).get_output()
            self.assertEqual(w._replay_y_cursor[cid], 2)
            self.assertEqual(w._output_verified_count, 2)
            self.assertEqual(w._output_token_drift_mismatches, [])

            # 3) KV preemption-resume: req moves to new req_idx=3 with prefill_token_ids = prompt + Y[0..1]
            w.model_runner.req_states.req_id_to_index[w_rid] = 3
            w._tr_state.trace_len.np[3] = 0
            w.model_runner.add_requests(
                types.SimpleNamespace(
                    scheduled_new_reqs=[
                        types.SimpleNamespace(req_id=w_rid, prompt_len=25, prefill_token_ids=actual_X + exp_Y[:2]),
                    ]
                )
            )
            # Cursor MUST stay 2, trace_token_ids MUST re-stage at new req_idx=3, prompt accounting NOT duplicated
            self.assertEqual(w._replay_y_cursor[cid], 2)
            self.assertEqual(w._token_verified_count, 1)
            self.assertEqual(w._prompt_drift_count, 1)
            self.assertEqual(len(w._prompt_drift_details), 1)
            self.assertEqual(w._actual_prompt_lens[cid], 25)
            self.assertEqual(w._tr_state.trace_len.np[3], len(exp_Y))
            self.assertEqual(staged_writes[-1], (3, 0, exp_Y))

            # 4) Re-prefill step (pos0=0, s_tok=27 = prompt[0..24] + Y[0..1]) uses original p_actual=25
            ib_reprefill = types.SimpleNamespace(
                num_reqs=1,
                num_tokens=27,
                num_tokens_after_padding=32,
                req_ids=[w_rid],
                query_start_loc_np=np.array([0, 27], dtype=np.int32),
                num_computed_tokens_np=np.array([0], dtype=np.int32),
                num_scheduled_tokens=np.array([27], dtype=np.int32),
            )
            w.model_runner.prepare_inputs(ib_reprefill, None, batch_desc, 0)
            _, out_rp = w._zero_copy_replay_select_experts(
                0, lambda *a, **kw: (dummy_w, native_ids), None, None, torch.int32
            )
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out_rp[:20], torch.from_numpy(dense[:20, 0, :].astype(np.int32)).to("cuda:0")))
            self.assertTrue(torch.equal(out_rp[25:27], torch.from_numpy(dense[20:22, 0, :].astype(np.int32)).to("cuda:0")))
            self.assertEqual(w._replay_moe_fallback_rows, 0)

            # Sample Y[2] right after re-prefill, then decode Y[3], Y[4] at pos0=27, 28
            mro_y2 = types.SimpleNamespace(req_ids=[w_rid], sampled_token_ids=[[exp_Y[2]]])
            sample_returns.append(types.SimpleNamespace(get_output=lambda _m=mro_y2: _m))
            w.model_runner.sample_tokens(None).get_output()

            for d in (2, 3):
                ib_dec = types.SimpleNamespace(
                    num_reqs=1,
                    num_tokens=1,
                    num_tokens_after_padding=8,
                    req_ids=[w_rid],
                    query_start_loc_np=np.array([0, 1], dtype=np.int32),
                    num_computed_tokens_np=np.array([25 + d], dtype=np.int32),
                    num_scheduled_tokens=np.array([1], dtype=np.int32),
                )
                w.model_runner.prepare_inputs(ib_dec, None, batch_desc, 0)
                _, out_d = w._zero_copy_replay_select_experts(
                    1, lambda *a, **kw: (dummy_w[:8], native_ids[:8]), None, None, torch.int32
                )
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_d[0], torch.from_numpy(dense[20 + d, 1, :].astype(np.int32)).to("cuda:0")))

                mro_next = types.SimpleNamespace(req_ids=[w_rid], sampled_token_ids=[[exp_Y[d + 1]]])
                sample_returns.append(types.SimpleNamespace(get_output=lambda _m=mro_next: _m))
                w.model_runner.sample_tokens(None).get_output()

            self.assertEqual(w._replay_y_cursor[cid], 5)
            self.assertEqual(w._output_verified_count, 5)
            self.assertEqual(w._output_token_drift_mismatches, [])
            self.assertEqual(w._token_verified_count, 1)
            self.assertEqual(w._replay_moe_fallback_rows, 0)

            # 5) Also verify resumed_k advances cursor if a request resumes with prefill_token_ids ahead of cursor
            w.model_runner.add_requests(
                types.SimpleNamespace(
                    scheduled_new_reqs=[
                        types.SimpleNamespace(req_id=w_rid_behind, prompt_len=25, prefill_token_ids=actual_X + exp_Y[:2]),
                    ]
                )
            )
            self.assertEqual(w._replay_y_cursor[cid_behind], 2)
            self.assertEqual(w._token_verified_count, 2)


class TestFrontendMaxTokensClampingAndAllFourShims(unittest.TestCase):
    def _make_small_bundle(self, tdir: Path) -> tuple[str, list[int], list[int]]:
        cid = "chatcmpl-t1__turn0"
        exp_X = [10, 20, 30]
        exp_Y = [100, 101, 102, 103, 104]
        (tdir / "worker_tokens.pkl").write_bytes(pickle.dumps({cid: {"X": exp_X, "Y": exp_Y}}))
        (tdir / "turn_output_lens.json").write_text(
            json.dumps({cid: {"completion_tokens": 5, "stopped_by_eos": False, "worker_sampled_len": 5}}),
            encoding="utf-8",
        )
        return cid, exp_X, exp_Y

    def test_clamp_replay_max_tokens_edge_cases(self) -> None:
        self.assertEqual(clamp_replay_max_tokens(200, 1000, 65536), 200)
        self.assertEqual(clamp_replay_max_tokens(200, 65336, 65536), 200)
        self.assertEqual(clamp_replay_max_tokens(200, 65500, 65536), 36)
        self.assertEqual(clamp_replay_max_tokens(200, 65535, 65536), 1)
        self.assertEqual(clamp_replay_max_tokens(200, 65536, 65536), 0)
        self.assertEqual(clamp_replay_max_tokens(200, 65537, 65536), 0)
        self.assertEqual(clamp_replay_max_tokens(0, 100, 65536), 1)

    def test_serving_probe_force_sampling_params_clamping(self) -> None:
        from bench.probes.vllm_waveform_v3.serving_probe import _force_sampling_params_len

        sp = types.SimpleNamespace(max_tokens=999, min_tokens=5, ignore_eos=False, stop=["x"], stop_token_ids=[1])
        spec = {"completion_tokens": 200, "stopped_by_eos": False}
        _force_sampling_params_len(sp, spec)
        self.assertEqual(sp.max_tokens, 200)
        self.assertTrue(sp.ignore_eos)

        _force_sampling_params_len(sp, spec, prompt_len=65500, max_model_len=65536)
        self.assertEqual(sp.max_tokens, 36)

        sp2 = types.SimpleNamespace(max_tokens=999, min_tokens=5, ignore_eos=True)
        spec_eos = {"completion_tokens": 100, "stopped_by_eos": True, "worker_sampled_len": 100}
        _force_sampling_params_len(sp2, spec_eos, prompt_len=65500, max_model_len=65536)
        self.assertEqual(sp2.max_tokens, 36)
        self.assertFalse(sp2.ignore_eos)

    def test_vllm_shim_live_vs_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cid, exp_X, _ = self._make_small_bundle(tdir)
            mod = _load_shim_module("bench/probes/vllm_shim/sitecustomize.py", {"BENCH_VLLM_REPLAY_SHIM_ACTIVE": "0"}, "_t_vllm")
            captured: list[tuple[Any, Any]] = []

            class _FakeAsyncLLM:
                model_config = types.SimpleNamespace(max_model_len=10)

                def generate(self, prompt, sampling_params, request_id, *args, **kwargs):
                    captured.append((prompt, sampling_params.max_tokens))
                    return "ok"

            fake_mod = types.SimpleNamespace(AsyncLLM=_FakeAsyncLLM)
            saved_meta = list(sys.meta_path)
            try:
                with mock.patch.dict(
                    os.environ,
                    {"MOE_PROBE_MODE": "replay_moe", "MOE_TRACE_DIR": str(tdir), "MOE_PROMPT_REPLAY_MODE": "live"},
                    clear=False,
                ):
                    mod._install_vllm_cross_replay_hook()
                    _trigger_meta_path_patch(sys.meta_path[0], "vllm.v1.engine.async_llm", fake_mod)
                    llm = _FakeAsyncLLM()
                    actual_X = [1, 2, 3, 4, 5, 6, 7, 8]
                    sp_live = types.SimpleNamespace(max_tokens=50, min_tokens=0, ignore_eos=True)
                    llm.generate({"prompt_token_ids": list(actual_X)}, sp_live, cid)
                    self.assertEqual(captured[-1][0]["prompt_token_ids"], actual_X)
                    self.assertEqual(captured[-1][1], 2)

                with mock.patch.dict(
                    os.environ,
                    {"MOE_PROBE_MODE": "replay_moe", "MOE_TRACE_DIR": str(tdir), "MOE_PROMPT_REPLAY_MODE": "override"},
                    clear=False,
                ):
                    sp_ov = types.SimpleNamespace(max_tokens=50, min_tokens=0, ignore_eos=True)
                    llm.generate({"prompt_token_ids": list(actual_X)}, sp_ov, cid)
                    self.assertEqual(captured[-1][0]["prompt_token_ids"], exp_X)
            finally:
                sys.meta_path[:] = saved_meta

    def test_sglang_shim_live_vs_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cid, exp_X, _ = self._make_small_bundle(tdir)
            mod = _load_shim_module("bench/probes/sglang_shim/sitecustomize.py", {"BENCH_SGLANG_SHIM_ACTIVE": "0"}, "_t_sgl")
            captured: list[tuple[Any, Any]] = []

            class _FakeTokenizerManager:
                model_config = types.SimpleNamespace(context_len=10)

                def _init_req_state(self, obj, request=None, *a, **kw):
                    return None

                def _create_tokenized_object(self, obj, input_text, input_ids, **kw):
                    captured.append((list(input_ids), dict(obj.sampling_params)))
                    return obj

            fake_mod = types.SimpleNamespace(TokenizerManager=_FakeTokenizerManager)
            saved_meta = list(sys.meta_path)
            try:
                with mock.patch.dict(
                    os.environ,
                    {"MOE_PROBE_MODE": "replay_moe", "MOE_TRACE_DIR": str(tdir), "MOE_PROMPT_REPLAY_MODE": "live"},
                    clear=False,
                ):
                    mod._install_sglang_lazy_hooks()
                    _trigger_meta_path_patch(sys.meta_path[0], "sglang.srt.managers.tokenizer_manager", fake_mod)
                    tm = _FakeTokenizerManager()
                    actual_X = [1, 2, 3, 4, 5, 6, 7, 8]
                    obj = types.SimpleNamespace(rid="r0", _bench_canonical_rid=cid, sampling_params={"max_new_tokens": 99})
                    tm._create_tokenized_object(obj, "txt", list(actual_X))
                    self.assertEqual(captured[-1][0], actual_X)
                    self.assertEqual(captured[-1][1]["max_new_tokens"], 2)
                    self.assertTrue(captured[-1][1]["ignore_eos"])

                with mock.patch.dict(
                    os.environ,
                    {"MOE_PROBE_MODE": "replay_moe", "MOE_TRACE_DIR": str(tdir), "MOE_PROMPT_REPLAY_MODE": "override"},
                    clear=False,
                ):
                    obj2 = types.SimpleNamespace(rid="r1", _bench_canonical_rid=cid, sampling_params={"max_new_tokens": 99})
                    tm._create_tokenized_object(obj2, "txt", list(actual_X))
                    self.assertEqual(captured[-1][0], exp_X)
                    self.assertEqual(captured[-1][1]["max_new_tokens"], 5)
            finally:
                sys.meta_path[:] = saved_meta

    def test_lmdeploy_shim_live_vs_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cid, exp_X, _ = self._make_small_bundle(tdir)
            mod = _load_shim_module("bench/probes/lmdeploy_shim/sitecustomize.py", {"BENCH_LMDEPLOY_SHIM_ACTIVE": "0"}, "_t_lmd")
            actual_X = [1, 2, 3, 4, 5, 6, 7, 8]

            class _FakeAsyncEngine:
                backend_config = types.SimpleNamespace(session_len=10)

                async def preprocess(self, *a, **kw):
                    return types.SimpleNamespace(
                        inputs={"input_ids": list(actual_X)},
                        input_token_len=len(actual_X),
                        session=types.SimpleNamespace(session_id=7),
                        gen_config=types.SimpleNamespace(
                            max_new_tokens=99, min_new_tokens=0, ignore_eos=False, stop_words=["x"], stop_token_ids=[1]
                        ),
                    )

            fake_mod = types.SimpleNamespace(AsyncEngine=_FakeAsyncEngine)
            saved_meta = list(sys.meta_path)
            try:
                with mock.patch.dict(
                    os.environ,
                    {"MOE_PROBE_MODE": "replay_moe", "MOE_TRACE_DIR": str(tdir), "MOE_PROMPT_REPLAY_MODE": "live"},
                    clear=False,
                ):
                    mod._install_lmdeploy_lazy_hooks()
                    _trigger_meta_path_patch(sys.meta_path[0], "lmdeploy.serve.core.async_engine", fake_mod)
                    eng = _FakeAsyncEngine()
                    tok = CURRENT_CANONICAL_RID.set(cid)
                    try:
                        prep_live = asyncio.run(eng.preprocess())
                    finally:
                        CURRENT_CANONICAL_RID.reset(tok)
                    self.assertEqual(prep_live.inputs["input_ids"], actual_X)
                    self.assertEqual(prep_live.input_token_len, len(actual_X))
                    self.assertEqual(prep_live.gen_config.max_new_tokens, 2)
                    self.assertTrue(prep_live.gen_config.ignore_eos)

                with mock.patch.dict(
                    os.environ,
                    {"MOE_PROBE_MODE": "replay_moe", "MOE_TRACE_DIR": str(tdir), "MOE_PROMPT_REPLAY_MODE": "override"},
                    clear=False,
                ):
                    tok = CURRENT_CANONICAL_RID.set(cid)
                    try:
                        prep_ov = asyncio.run(eng.preprocess())
                    finally:
                        CURRENT_CANONICAL_RID.reset(tok)
                    self.assertEqual(prep_ov.inputs["input_ids"], exp_X)
                    self.assertEqual(prep_ov.input_token_len, len(exp_X))
                    self.assertEqual(prep_ov.gen_config.max_new_tokens, 5)
            finally:
                sys.meta_path[:] = saved_meta

    def test_trtllm_shim_live_vs_override_and_env_forwarding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cid, exp_X, _ = self._make_small_bundle(tdir)
            mod = _load_shim_module("bench/probes/trtllm_shim/sitecustomize.py", {"BENCH_TRTLLM_SHIM_ACTIVE": "0"}, "_t_trt")
            self.assertIn("MOE_PROMPT_REPLAY_MODE", mod._BENCH_WORKER_ENV_KEYS)
            self.assertEqual(mod._clamp_replay_max_tokens(200, 65500, 65536), 36)

            captured: list[tuple[Any, Any, Any]] = []

            class _FakeGenExec:
                args = types.SimpleNamespace(max_seq_len=10)

                def generate_async(self, prompt_token_ids, sampling_params, *a, **kw):
                    pp = kw.get("postproc_params")
                    n_pt = pp.postproc_args.num_prompt_tokens if pp is not None else None
                    captured.append((list(prompt_token_ids), sampling_params.max_tokens, n_pt))
                    return types.SimpleNamespace(id=42)

            fake_mod = types.SimpleNamespace(GenerationExecutor=_FakeGenExec)
            saved_meta = list(sys.meta_path)
            saved_flag = getattr(sys, "_bench_trtllm_hooks_installed", None)
            if saved_flag is not None:
                delattr(sys, "_bench_trtllm_hooks_installed")
            try:
                with mock.patch.dict(
                    os.environ,
                    {"MOE_PROBE_MODE": "replay_moe", "MOE_TRACE_DIR": str(tdir), "MOE_PROMPT_REPLAY_MODE": "live"},
                    clear=False,
                ):
                    mod._install_trtllm_lazy_hooks()
                    _trigger_meta_path_patch(sys.meta_path[0], "tensorrt_llm.executor.executor", fake_mod)
                    ex = _FakeGenExec()
                    actual_X = [1, 2, 3, 4, 5, 6, 7, 8]
                    pp_live = types.SimpleNamespace(postproc_args=types.SimpleNamespace(num_prompt_tokens=len(actual_X)))
                    sp_live = types.SimpleNamespace(max_tokens=99, min_tokens=0, ignore_eos=False, stop=["x"], stop_token_ids=[1])
                    tok = CURRENT_CANONICAL_RID.set(cid)
                    try:
                        ex.generate_async(list(actual_X), sp_live, postproc_params=pp_live)
                    finally:
                        CURRENT_CANONICAL_RID.reset(tok)
                    self.assertEqual(captured[-1], (actual_X, 2, len(actual_X)))

                with mock.patch.dict(
                    os.environ,
                    {"MOE_PROBE_MODE": "replay_moe", "MOE_TRACE_DIR": str(tdir), "MOE_PROMPT_REPLAY_MODE": "override"},
                    clear=False,
                ):
                    pp_ov = types.SimpleNamespace(postproc_args=types.SimpleNamespace(num_prompt_tokens=len(actual_X)))
                    sp_ov = types.SimpleNamespace(max_tokens=99, min_tokens=0, ignore_eos=False, stop=["x"], stop_token_ids=[1])
                    tok = CURRENT_CANONICAL_RID.set(cid)
                    try:
                        ex.generate_async(list(actual_X), sp_ov, postproc_params=pp_ov)
                    finally:
                        CURRENT_CANONICAL_RID.reset(tok)
                    self.assertEqual(captured[-1], (exp_X, 5, len(exp_X)))
            finally:
                sys.meta_path[:] = saved_meta
                if saved_flag is not None:
                    sys._bench_trtllm_hooks_installed = saved_flag
                elif hasattr(sys, "_bench_trtllm_hooks_installed"):
                    delattr(sys, "_bench_trtllm_hooks_installed")

    def test_batch_step_trace_writer_skips_none_cid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "steps.jsonl"
            w = BatchStepTraceWriter(str(p))
            try:
                w.emit_step(before_ns=100, slices=[(None, 0, 5, 0, 5)])
                self.assertEqual(p.read_text(encoding="utf-8"), "")
                w.emit_step(before_ns=200, slices=[("chatcmpl-a", 0, 4, 0, 4), (None, 0, 2, 4, 6)])
                lines = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertEqual(len(lines), 1)
                self.assertEqual(lines[0]["tokens_by_request"], {"chatcmpl-a": 4})
            finally:
                w.close()


if __name__ == "__main__":
    unittest.main()
