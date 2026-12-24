"""Unit & CUDA Triton verification suite for DeepSeek-V4.1-Flash (8x H100) migration & Qwen3.6 zero-regression."""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.contracts import DEFAULT_MODEL_ID, DEFAULT_MODEL_PATH
from bench.gateway.qwen3_normalizer import LocalTokenizerService
from bench.gateway.server import _prepare_upstream_payload
from bench.harness.engine_manager import EngineManager, parse_gpu_list
from bench.harness.lock_guard import EXCLUDED_SVC_HOSTS, resolve_nscc_node_alias
from bench.model_profile import (
    DEFAULT_DSV41_MODEL_ID,
    DEFAULT_DSV41_MODEL_PATH,
    ModelProfile,
    load_model_profile_from_env,
    profile_from_hf_config_dict,
    resolve_model_profile,
)
from bench.replay.trajectory_loader import (
    _delta_compress_turn_moe,
    decompress_turn_moe,
    package_and_save_task_trajectory,
    unpack_trajectories_to_replay_bundle,
)

QWEN36_FROZEN_TRAJ_ROOT = Path(
    "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/trajectories_v034_qwen36_64k"
)


def _sample_qwen_cfg() -> dict:
    return {
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 40,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "eos_token_id": [248044, 248046],
        },
        "vision_config": {"depth": 27},
    }


def _sample_dsv41_cfg() -> dict:
    return {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": {
            "num_hidden_layers": 40,
            "n_routed_experts": 384,
            "num_experts_per_tok": 6,
            "eos_token_id": 1,
            "engram_layer_ids": [1, 14],
        },
        "vision_config": {"depth": 24},
    }


class TestModelProfile(unittest.TestCase):
    def test_qwen36_profile_fields(self) -> None:
        p = profile_from_hf_config_dict(_sample_qwen_cfg())
        self.assertEqual(p.arch_family, "qwen3_5_moe")
        self.assertEqual((p.num_moe_layers, p.top_k, p.num_routed_experts), (40, 8, 256))
        self.assertEqual(p.moe_storage_dtype, "uint8")
        self.assertEqual(p.default_tp_size, 1)
        self.assertTrue(p.enable_qwen3_normalizer)
        self.assertEqual(p.tokenizer_backend, "hf_jinja")
        self.assertEqual(p.stop_token_ids, (248044, 248046))
        for eng in ("vllm", "sglang", "lmdeploy", "trtllm"):
            p.validate_engine(eng)

    def test_dsv41_profile_fields_and_lmdeploy_reject(self) -> None:
        p = profile_from_hf_config_dict(_sample_dsv41_cfg())
        self.assertEqual(p.arch_family, "deepseek_v41")
        self.assertTrue(p.is_deepseek_v41)
        self.assertEqual((p.num_moe_layers, p.top_k, p.num_routed_experts), (40, 6, 384))
        self.assertEqual(p.moe_storage_dtype, "uint16")
        self.assertEqual(p.default_tp_size, 8)
        self.assertEqual(p.default_engram_offload, "cpu")
        self.assertFalse(p.enable_qwen3_normalizer)
        self.assertEqual(p.tokenizer_backend, "deepseek_v41_encoding")
        self.assertEqual(p.stop_token_ids, (1,))
        for eng in ("vllm", "sglang", "trtllm"):
            p.validate_engine(eng)
        with self.assertRaises(ValueError):
            p.validate_engine("lmdeploy")

    def test_env_roundtrip(self) -> None:
        p = profile_from_hf_config_dict(_sample_dsv41_cfg())
        with mock.patch.dict(os.environ, {"BENCH_MODEL_PROFILE_JSON": p.to_json()}, clear=False):
            loaded = load_model_profile_from_env()
        self.assertEqual(loaded, p)

    @unittest.skipUnless(DEFAULT_DSV41_MODEL_PATH.is_dir(), "DeepSeek-V4.1 checkpoint not mounted")
    def test_live_dsv41_checkpoint_profile(self) -> None:
        p = resolve_model_profile(DEFAULT_DSV41_MODEL_PATH)
        self.assertEqual(p.arch_family, "deepseek_v41")
        self.assertEqual((p.num_moe_layers, p.top_k, p.num_routed_experts), (40, 6, 384))
        self.assertEqual(p.moe_storage_dtype, "uint16")
        self.assertEqual(p.stop_token_ids, (1,))


class TestGatewayV41Compatibility(unittest.TestCase):
    def test_prepare_upstream_payload_qwen_vs_dsv41(self) -> None:
        qwen_p = profile_from_hf_config_dict(_sample_qwen_cfg())
        dsv41_p = profile_from_hf_config_dict(_sample_dsv41_cfg())

        q_in = {
            "model": "Qwen3.6-35B-A3B",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        q_out = _prepare_upstream_payload(q_in, "vllm", False, model_profile=qwen_p)
        self.assertEqual(q_out.get("chat_template_kwargs"), {"enable_thinking": False})
        self.assertNotIn("thinking", q_out)

        d_off_v = _prepare_upstream_payload(
            {
                "model": DEFAULT_DSV41_MODEL_ID,
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "vllm",
            False,
            model_profile=dsv41_p,
        )
        self.assertEqual(d_off_v["chat_template_kwargs"].get("thinking"), False)

        d_on_s = _prepare_upstream_payload(
            {
                "model": DEFAULT_DSV41_MODEL_ID,
                "messages": [{"role": "user", "content": "solve"}],
                "chat_template_kwargs": {"enable_thinking": True},
            },
            "sglang",
            False,
            model_profile=dsv41_p,
        )
        self.assertEqual(d_on_s.get("thinking"), {"type": "enabled"})
        self.assertEqual(d_on_s.get("reasoning_effort"), 75)

        d_on_t = _prepare_upstream_payload(
            {
                "model": DEFAULT_DSV41_MODEL_ID,
                "messages": [{"role": "user", "content": "solve"}],
                "chat_template_kwargs": {"enable_thinking": True},
            },
            "trtllm",
            False,
            model_profile=dsv41_p,
        )
        self.assertEqual(d_on_t.get("reasoning_effort"), 75)

    @unittest.skipUnless(DEFAULT_DSV41_MODEL_PATH.is_dir(), "DeepSeek-V4.1 checkpoint not mounted")
    def test_dsv41_local_tokenizer_service_tools_and_thinking(self) -> None:
        svc = LocalTokenizerService(DEFAULT_DSV41_MODEL_PATH)
        self.assertEqual(svc.model_profile.tokenizer_backend, "deepseek_v41_encoding")
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        msgs = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Weather in Shenzhen?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Shenzhen"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "26C sunny"},
        ]
        res_off = svc.tokenize_payload({"messages": msgs, "tools": tools, "chat_template_kwargs": {"enable_thinking": False}})
        res_on = svc.tokenize_payload({"messages": msgs, "tools": tools, "chat_template_kwargs": {"enable_thinking": True}})
        self.assertIsNotNone(res_off)
        self.assertIsNotNone(res_on)
        self.assertGreater(res_off["count"], 10)
        self.assertGreater(res_on["count"], 10)
        self.assertIsInstance(res_off["tokens"][0], int)


class TestMultiGpuEngineManagerAndAdapters(unittest.TestCase):
    def test_parse_gpu_list(self) -> None:
        self.assertEqual(parse_gpu_list("0,1, 2, 1,3"), [0, 1, 2, 3])
        self.assertEqual(parse_gpu_list([4, 5, 4]), [4, 5])
        self.assertEqual(parse_gpu_list(None), [])

    @unittest.skipUnless(DEFAULT_DSV41_MODEL_PATH.is_dir(), "DeepSeek-V4.1 checkpoint not mounted")
    def test_dsv41_tp8_commands_and_lmdeploy_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            with self.assertRaises(ValueError):
                EngineManager(
                    td_p / "lmd",
                    engine="lmdeploy",
                    model_path=DEFAULT_DSV41_MODEL_PATH,
                    model_id=DEFAULT_DSV41_MODEL_ID,
                )

            fake_8gpus = [{"gpu_index": i, "gpu_uuid": f"GPU-H100-{i:02d}", "gpu_name": "H100"} for i in range(8)]
            mgr_v = EngineManager(
                td_p / "vllm",
                engine="vllm",
                gpu_indices=list(range(8)),
                tp_size=8,
                model_path=DEFAULT_DSV41_MODEL_PATH,
                model_id=DEFAULT_DSV41_MODEL_ID,
            )
            mgr_v.gpu_infos = fake_8gpus
            atexit.unregister(mgr_v.stop_all)
            mgr_v.gpu_info = fake_8gpus[0]
            expected_cvd = ",".join(g["gpu_uuid"] for g in fake_8gpus)
            self.assertEqual(mgr_v.tp_size, 8)
            self.assertEqual(mgr_v.engram_offload, "cpu")
            self.assertEqual(mgr_v.cuda_visible_devices, expected_cvd)
            self.assertGreaterEqual(mgr_v.startup_timeout_s, 1800.0)
            v_cmd, v_env = mgr_v.adapter.build_launch_cmd_and_env(mgr_v, td_p / "v_h.jsonl", td_p / "v_b.jsonl")
            self.assertIn("--tensor-parallel-size", v_cmd)
            self.assertEqual(v_cmd[v_cmd.index("--tensor-parallel-size") + 1], "8")
            self.assertIn("--engram-config", v_cmd)
            self.assertIn("cpu_offload", v_cmd[v_cmd.index("--engram-config") + 1])
            self.assertEqual(v_cmd[v_cmd.index("--reasoning-parser") + 1], "deepseek_v41")
            self.assertEqual(v_cmd[v_cmd.index("--tool-call-parser") + 1], "deepseek_v41")
            self.assertEqual(v_env["CUDA_VISIBLE_DEVICES"], expected_cvd)
            self.assertEqual(v_env["BENCH_TP_SIZE"], "8")
            self.assertIn("deepseek_v41", v_env["BENCH_MODEL_PROFILE_JSON"])

            mgr_s = EngineManager(
                td_p / "sglang",
                engine="sglang",
                gpu_indices=list(range(8)),
                tp_size=8,
                model_path=DEFAULT_DSV41_MODEL_PATH,
                model_id=DEFAULT_DSV41_MODEL_ID,
            )
            mgr_s.gpu_infos = fake_8gpus
            atexit.unregister(mgr_s.stop_all)
            mgr_s.gpu_info = fake_8gpus[0]
            fake_sgl_py = td_p / "fake_sglang_python"
            fake_sgl_py.write_text("#!/bin/sh\n", encoding="utf-8")
            with mock.patch("bench.harness.adapters.sglang_adapter.SGLANG_PYTHON", fake_sgl_py):
                s_cmd, s_env = mgr_s.adapter.build_launch_cmd_and_env(mgr_s, td_p / "s_h.jsonl", td_p / "s_b.jsonl")
            self.assertEqual(s_cmd[s_cmd.index("--tp") + 1], "8")
            self.assertIn("--engram-config", s_cmd)
            self.assertIn("cpu", s_cmd[s_cmd.index("--engram-config") + 1])
            self.assertEqual(s_cmd[s_cmd.index("--reasoning-parser") + 1], "deepseek-v41")
            self.assertEqual(s_cmd[s_cmd.index("--tool-call-parser") + 1], "deepseekv41")
            self.assertEqual(s_env["CUDA_VISIBLE_DEVICES"], expected_cvd)

            mgr_t = EngineManager(
                td_p / "trtllm",
                engine="trtllm",
                gpu_indices=list(range(8)),
                tp_size=8,
                model_path=DEFAULT_DSV41_MODEL_PATH,
                model_id=DEFAULT_DSV41_MODEL_ID,
            )
            mgr_t.gpu_infos = fake_8gpus
            atexit.unregister(mgr_t.stop_all)
            mgr_t.gpu_info = fake_8gpus[0]
            fake_trt_py = td_p / "fake_trtllm_python"
            fake_trt_py.write_text("#!/bin/sh\n", encoding="utf-8")
            with mock.patch("bench.harness.adapters.trtllm_adapter.TRTLLM_PYTHON", fake_trt_py):
                t_cmd, t_env = mgr_t.adapter.build_launch_cmd_and_env(mgr_t, td_p / "t_h.jsonl", td_p / "t_b.jsonl")
            self.assertEqual(t_cmd[t_cmd.index("--tp_size") + 1], "8")
            self.assertEqual(t_cmd[t_cmd.index("--reasoning_parser") + 1], "deepseek_v41")
            self.assertEqual(t_cmd[t_cmd.index("--tool_parser") + 1], "deepseek_v41")
            self.assertEqual(t_env["CUDA_VISIBLE_DEVICES"], expected_cvd)

    @unittest.skipUnless(DEFAULT_MODEL_PATH.is_dir(), "Qwen3.6 checkpoint not mounted")
    def test_qwen36_tp1_launch_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_1gpu = [{"gpu_index": 0, "gpu_uuid": "GPU-A800-00", "gpu_name": "A800"}]
            mgr_v = EngineManager(td_p / "v", engine="vllm", gpu_index=0, model_path=DEFAULT_MODEL_PATH, model_id=DEFAULT_MODEL_ID)
            mgr_v.gpu_infos = fake_1gpu
            atexit.unregister(mgr_v.stop_all)
            mgr_v.gpu_info = fake_1gpu[0]
            v_cmd, v_env = mgr_v.adapter.build_launch_cmd_and_env(mgr_v, td_p / "v_h.jsonl", td_p / "v_b.jsonl")
            self.assertEqual(mgr_v.tp_size, 1)
            self.assertNotIn("--engram-config", v_cmd)
            self.assertEqual(v_cmd[v_cmd.index("--reasoning-parser") + 1], "qwen3")
            self.assertEqual(v_cmd[v_cmd.index("--tool-call-parser") + 1], "qwen3_coder")
            self.assertEqual(v_env["CUDA_VISIBLE_DEVICES"], "GPU-A800-00")

            mgr_l = EngineManager(td_p / "l", engine="lmdeploy", gpu_index=0, model_path=DEFAULT_MODEL_PATH, model_id=DEFAULT_MODEL_ID)
            mgr_l.gpu_infos = fake_1gpu
            atexit.unregister(mgr_l.stop_all)
            mgr_l.gpu_info = fake_1gpu[0]
            fake_lmd_py = td_p / "fake_lmdeploy_python"
            fake_lmd_py.write_text("#!/bin/sh\n", encoding="utf-8")
            with mock.patch("bench.harness.adapters.lmdeploy_adapter.LMDEPLOY_PYTHON", fake_lmd_py):
                l_cmd, _ = mgr_l.adapter.build_launch_cmd_and_env(mgr_l, td_p / "l_h.jsonl", td_p / "l_b.jsonl")
            self.assertNotIn("--tp", l_cmd)
            self.assertEqual(l_cmd[l_cmd.index("--tool-call-parser") + 1], "qwen3coder")


class TestLockGuardExtraNodes(unittest.TestCase):
    def test_extra_node_alias_and_nscc4_block(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"BENCH_EXTRA_NODE_ALIASES": "deeplearni-9999999=nscc_h100_1,deeplearni-4125031=sneaky"},
            clear=False,
        ):
            self.assertEqual(resolve_nscc_node_alias("deeplearni-9999999-abcde"), "nscc_h100_1")
            with self.assertRaises(RuntimeError):
                resolve_nscc_node_alias("deeplearni-4125031-xyz")
        self.assertIn("deeplearni-4125031", EXCLUDED_SVC_HOSTS)


class TestMultiDeviceGpuSampler(unittest.TestCase):
    def test_single_and_multi_gpu_aggregation(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "external_glue/waveform"))
        import sample_gpu

        def _make_md(n: int) -> sample_gpu.MultiDevice:
            md = object.__new__(sample_gpu.MultiDevice)
            md.handles = list(range(n))
            md.uuids = [f"GPU-FAKE-{i:02d}" for i in range(n)]
            md.uuid = md.uuids[0]
            md.name = "NVIDIA H100 80GB HBM3"
            md.memory_total_gib = 80.0 * n
            md.gpu_count = n
            md._read_one = lambda h, with_pcie=False: {
                "kernel_active_pct": 40.0 + h * 10.0,
                "memory_active_pct": 20.0 + h * 5.0,
                "memory_used_gib": 50.0,
                "board_power_w": 300.0 + h * 10.0,
                "pcie_tx_kbs": 100.0,
                "pcie_rx_kbs": 200.0,
            }
            return md

        md1 = _make_md(1)
        agg1, per1 = md1.read_all(with_pcie=True)
        self.assertIsNone(per1)
        self.assertEqual(agg1["memory_used_gib"], 50.0)

        md8 = _make_md(8)
        agg8, per8 = md8.read_all(with_pcie=True)
        self.assertEqual(len(per8), 8)
        self.assertAlmostEqual(agg8["memory_used_gib"], 400.0)
        self.assertAlmostEqual(agg8["pcie_tx_kbs"], 800.0)
        self.assertAlmostEqual(agg8["pcie_rx_kbs"], 1600.0)
        self.assertAlmostEqual(agg8["kernel_active_pct"], 75.0)


class TestTrajectoryLoaderV2AndV1Compat(unittest.TestCase):
    def test_dsv41_u16_roundtrip_preserves_experts_above_255(self) -> None:
        dsv41_p = profile_from_hf_config_dict(_sample_dsv41_cfg())
        rng = np.random.default_rng(42)
        t_len = 64
        # Deliberately include expert IDs in [256, 383] on every token!
        raw_moe = rng.integers(0, 384, size=(t_len, 40, 6), dtype=np.uint16)
        raw_moe[:, :, 0] = rng.integers(256, 384, size=(t_len, 40), dtype=np.uint16)

        uniq, row_idx = _delta_compress_turn_moe(["t0"], {"t0": raw_moe})
        restored = decompress_turn_moe(uniq, row_idx)[0]
        self.assertEqual(restored.dtype, np.uint16)
        np.testing.assert_array_equal(restored, raw_moe)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dump_dir = td_p / "dump"
            export_root = td_p / "export"
            bundle_dir = td_p / "bundle"
            dump_dir.mkdir()

            np.save(dump_dir / "record_arena_u8.npy", raw_moe)
            req_id = "chatcmpl-test01"
            x_toks = list(range(100, 148))
            y_toks = list(range(200, 215)) + [1]  # stop token = 1
            with (dump_dir / "recorded_XY.pkl").open("wb") as fh:
                pickle.dump({"X": {req_id: x_toks}, "Y": {req_id: y_toks}}, fh)
            steps = [([(req_id, 0, 48, 0, 48)], 0, 48)]
            for i in range(16):
                steps.append(([(req_id, 48 + i, 1, 0, 1)], 48 + i, 1))
            with (dump_dir / "record_steps_meta.pkl").open("wb") as fh:
                pickle.dump(
                    {
                        "mode": "record_solo",
                        "num_layers": 40,
                        "top_k": 6,
                        "num_experts": 384,
                        "dtype": "uint16",
                        "steps": steps,
                    },
                    fh,
                )

            gw_slice = [
                {
                    "run_task_id": "t1",
                    "request_id": req_id,
                    "http_status": 200,
                    "prompt_tokens": 48,
                    "completion_tokens": 16,
                    "gateway_request_start_ns": 1000,
                    "gateway_request_end_ns": 5000,
                    "start_ns": 1000,
                    "end_ns": 5000,
                    "request_start_ns": 1000,
                    "request_end_ns": 5000,
                    "finish_reason": "stop",
                }
            ]
            http_slice = [
                {
                    "request_id": req_id,
                    "http_status": 200,
                    "order": 1,
                    "usage": {"prompt_tokens": 48, "completion_tokens": 16},
                    "raw_body": json.dumps(
                        {"model": DEFAULT_DSV41_MODEL_ID, "messages": [{"role": "user", "content": "hi"}]}
                    ),
                    "body": {
                        "model": DEFAULT_DSV41_MODEL_ID,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                    "response": {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]},
                }
            ]
            pkg = package_and_save_task_trajectory(
                slug="bfcl__unit_dsv41",
                roster_item={"benchmark": "bfcl", "case_id": "unit_dsv41", "pool_role": "test"},
                ores_dict={
                    "status": "completed",
                    "online_start_ns": 400,
                    "agent_start_ns": 500,
                    "agent_end_ns": 6000,
                    "online_end_ns": 6100,
                    "requests": gw_slice,
                },
                gres_dict={"passed": True, "score": 1.0},
                summary_rec={
                    "benchmark": "bfcl",
                    "case_id": "unit_dsv41",
                    "online_status": "completed",
                    "trace_audit": {"audit_passed": True},
                    "audit_passed": True,
                    "passed": True,
                    "solo_agent_s": 0.0055,
                },
                gw_slice=gw_slice,
                http_turns_slice=http_slice,
                worker_dump_dir=dump_dir,
                export_root=export_root,
                model_profile=dsv41_p,
            )
            self.assertTrue(pkg["replay_eligible"])

            plan = unpack_trajectories_to_replay_bundle(
                export_root,
                [("r01", "bfcl", "unit_dsv41", "normal")],
                bundle_dir,
                include_moe=True,
            )
            self.assertIn("r01", plan)
            dense = np.load(bundle_dir / "dense_experts.npy", mmap_mode="r")
            self.assertEqual(dense.dtype, np.uint16)
            self.assertEqual(dense.shape[1:], (40, 6))
            self.assertGreaterEqual(dense.shape[0], t_len)
            np.testing.assert_array_equal(dense[:t_len], raw_moe)

    @unittest.skipUnless(QWEN36_FROZEN_TRAJ_ROOT.is_dir(), "Frozen Qwen3.6 corpus not mounted")
    def test_frozen_qwen36_v1_backward_compat_unpack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "b_qwen"
            plan = unpack_trajectories_to_replay_bundle(
                QWEN36_FROZEN_TRAJ_ROOT,
                [("q01", "bfcl", "multi_turn_base_108", "normal")],
                bundle_dir,
                include_moe=True,
            )
            self.assertIn("q01", plan)
            dense = np.load(bundle_dir / "dense_experts.npy", mmap_mode="r")
            self.assertEqual(dense.dtype, np.uint8)
            self.assertEqual(dense.ndim, 3)
            self.assertEqual(dense.shape[1:], (40, 8))


class TestMoEProbeCoreTritonAndTP(unittest.TestCase):
    def test_tp_leader_vs_follower_allocation_and_triton_roundtrip(self) -> None:
        import torch
        from bench.probes.moe_probe_core import (
            ZeroCopyMoEProbeCore,
            _pack_layer_major_i32_to_packed_kernel,
            _stage_packed_to_layer_major_i32_kernel,
        )
        import triton

        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # 1) record_solo follower skips buffers & step_writer
            env_rec = {
                "MOE_PROBE_MODE": "record_solo",
                "MOE_TRACE_DIR": str(tdir),
                "MOE_MAX_ROWS": "128",
                "MOE_CAPTURE_ARENA_TOKENS": "256",
                "AGENT_BATCH_TRACE": str(tdir / "steps.jsonl"),
            }
            with mock.patch.dict(os.environ, env_rec, clear=False):
                follower = ZeroCopyMoEProbeCore(
                    engine_name="sglang",
                    device="cuda:0",
                    num_layers=40,
                    top_k=6,
                    num_experts=384,
                    tp_rank=3,
                    tp_size=8,
                )
                self.assertFalse(follower.is_leader)
                self.assertFalse(follower._record_active)
                self.assertFalse(follower._moe_buffers_allocated)
                self.assertIsNone(follower.step_writer.path)
                # Verify full step lifecycle on a record_solo follower never touches leader-only buffers
                f_cid = follower.resolve_and_admit_request("req_f1", [10, 20, 30], explicit_canonical_rid="req_f1")
                self.assertEqual(f_cid, "req_f1")
                b_ns = follower.on_step_begin([("req_f1", 0, 3, 0, 3)], 3, num_padded=8)
                dummy_topk = torch.randint(0, 384, (3, 6), device="cuda:0", dtype=torch.int32)
                self.assertIs(follower.record_or_replay_layer_topk(0, dummy_topk), dummy_topk)
                follower.on_step_end(before_ns=b_ns, slices=[("req_f1", 0, 3, 0, 3)])
                dummy_sampled = torch.tensor([42], device="cuda:0", dtype=torch.int64)
                self.assertIs(follower.apply_sampled_tokens_hook(["req_f1"], dummy_sampled), dummy_sampled)

                leader = ZeroCopyMoEProbeCore(
                    engine_name="sglang",
                    device="cuda:0",
                    num_layers=40,
                    top_k=6,
                    num_experts=384,
                    tp_rank=0,
                    tp_size=8,
                )
                self.assertTrue(leader.is_leader)
                self.assertTrue(leader._record_active)
                self.assertTrue(leader._moe_buffers_allocated)
                self.assertEqual(leader.packed_torch_dtype, torch.int16)
                self.assertEqual(leader.save_np_dtype, np.uint16)
                self.assertEqual(leader.block_k, 8)
                leader.warmup_triton_kernels()

            # 2) Direct Triton kernel roundtrip for BOTH Qwen (40, 8, 256, uint8) and DSV4.1 (40, 6, 384, int16)
            for num_layers, top_k, num_experts, use_i16, use_valid_pad in (
                (40, 8, 256, False, False),
                (40, 8, 256, False, True),
                (40, 6, 384, True, False),
                (40, 6, 384, True, True),
            ):
                dtype_t = torch.int16 if use_i16 else torch.uint8
                block_k = int(triton.next_power_of_2(top_k))
                num_tok, num_pad, max_rows = 37, 64, 128
                src = torch.randint(0, num_experts, (num_tok, num_layers, top_k), device="cuda:0", dtype=torch.int32)
                if use_i16:
                    # Force values in [256, 383] so any uint8 truncation would fail immediately
                    src[:, :, 0] = torch.randint(256, 384, (num_tok, num_layers), device="cuda:0", dtype=torch.int32)
                packed_in = src.to(dtype_t).contiguous()
                layer_major = torch.full((num_layers, max_rows, top_k), -99, device="cuda:0", dtype=torch.int32)

                grid = (num_layers, triton.cdiv(num_pad, 64))
                _stage_packed_to_layer_major_i32_kernel[grid](
                    packed_in,
                    layer_major,
                    layer_major.stride(0),
                    num_tok,
                    num_pad,
                    NUM_LAYERS=num_layers,
                    TOP_K=top_k,
                    BLOCK_K=block_k,
                    NUM_EXPERTS=num_experts,
                    USE_VALID_PAD=use_valid_pad,
                    BLOCK_TOK=64,
                )

                # Verify valid rows match src.permute(1, 0, 2)
                expected_lm = src.permute(1, 0, 2).contiguous()
                self.assertTrue(torch.equal(layer_major[:, :num_tok, :], expected_lm))
                # Verify padded rows
                padded_slice = layer_major[:, num_tok:num_pad, :]
                if use_valid_pad:
                    self.assertTrue(bool((padded_slice >= 0).all().item()))
                    self.assertTrue(bool((padded_slice < num_experts).all().item()))
                else:
                    self.assertTrue(bool((padded_slice == -1).all().item()))

                # Pack back to [num_tok, num_layers, top_k]
                packed_out = torch.zeros_like(packed_in)
                _pack_layer_major_i32_to_packed_kernel[grid](
                    layer_major,
                    layer_major.stride(0),
                    packed_out,
                    num_tok,
                    NUM_LAYERS=num_layers,
                    TOP_K=top_k,
                    BLOCK_K=block_k,
                    OUT_IS_I16=use_i16,
                    BLOCK_TOK=64,
                )
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(packed_out, packed_in))


class TestCollectDsv41Phases(unittest.TestCase):
    def test_phase_partition_exact_646(self) -> None:
        from bench.replay.roster_646 import build_roster_646
        from scripts.collect_dsv41_646_solo import select_phase_items

        roster, _ = build_roster_646()
        p_non = select_phase_items(roster, "non_tac")
        p_iso = select_phase_items(roster, "tac_isolated")
        p_shr = select_phase_items(roster, "tac_shared")
        p_tac = select_phase_items(roster, "tac_all")
        p_all = select_phase_items(roster, "all")
        p_sm7 = select_phase_items(roster, "smoke7")

        self.assertEqual(len(p_non), 493)
        self.assertEqual(len(p_iso), 88)
        self.assertEqual(len(p_shr), 65)
        self.assertEqual(len(p_tac), 153)
        self.assertEqual(len(p_all), 646)
        self.assertEqual(len(p_sm7), 7)
        slugs_non = {x["slug"] for x in p_non}
        slugs_tac = {x["slug"] for x in p_tac}
        self.assertEqual(len(slugs_non & slugs_tac), 0)
        self.assertEqual(len(slugs_non | slugs_tac), 646)


if __name__ == "__main__":
    unittest.main()
