"""Unit tests for Qwen4-35B-A3B parallel vLLM 0.35 integration & Qwen3.6-35B-A3B zero regression."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from unittest.mock import patch

from bench.contracts import DEFAULT_MODEL_ID, DEFAULT_MODEL_PATH
from bench.harness.adapters.base import (
    VllmEngineAdapter,
    _gpu_is_ampere_or_older,
    _resolve_vllm_launch_prefix,
)
from bench.model_profile import (
    DEFAULT_QWEN4_MODEL_ID,
    DEFAULT_QWEN4_MODEL_PATH,
    QWEN36_DEFAULT_PROFILE,
    ModelProfile,
    profile_from_hf_config_dict,
    resolve_model_profile,
)


def _sample_qwen4_cfg() -> dict:
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 40,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "ple_layer_ids": [2],
            "bos_token_id": 248044,
            "eos_token_id": 248044,
            "max_position_embeddings": 1048576,
        },
        "vision_config": {"depth": 27, "model_type": "qwen4_moe_vision"},
    }


def _sample_qwen36_cfg() -> dict:
    return {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "num_hidden_layers": 40,
            "num_experts": 256,
            "num_experts_per_tok": 8,
        },
        "vision_config": {"depth": 27},
    }


class _DummyMgr:
    def __init__(self, model_path: Path, model_id: str, profile: ModelProfile, gpu_name: str = "NVIDIA A800 80GB PCIe") -> None:
        self.model_path = model_path
        self.model_id = model_id
        self.model_profile = profile
        self.vllm_host = "127.0.0.1"
        self.vllm_port = 18120
        self.max_model_len = 65536
        self.max_num_seqs = 8
        self.max_num_batched_tokens = 8192
        self.gpu_memory_utilization = None
        self.extra_vllm_args: list[str] = []
        self.tp_size = profile.default_tp_size
        self.engram_offload = profile.default_engram_offload
        self.cuda_visible_devices = "GPU-test-0"
        self.gpu_info = {"gpu_index": 0, "gpu_uuid": "GPU-test-0", "name": gpu_name}


class TestQwen4ModelProfileAndZeroRegression(unittest.TestCase):
    def test_qwen4_profile_detection_and_engine_whitelist(self) -> None:
        p = profile_from_hf_config_dict(_sample_qwen4_cfg())
        self.assertTrue(p.is_qwen4)
        self.assertFalse(p.is_qwen36)
        self.assertFalse(p.is_deepseek_v41)
        self.assertEqual(p.arch_family, "qwen4_moe")
        self.assertEqual(p.num_moe_layers, 40)
        self.assertEqual(p.top_k, 8)
        self.assertEqual(p.num_routed_experts, 256)
        self.assertEqual(p.moe_storage_dtype, "uint8")
        self.assertEqual(p.stop_token_ids, (248044, 248046))
        self.assertEqual(p.supported_engines, ("vllm", "sglang"))
        self.assertEqual(p.default_tp_size, 1)
        self.assertIsNone(p.default_engram_offload)
        self.assertTrue(p.has_ple)
        self.assertEqual(p.vllm_reasoning_parser, "qwen4")
        self.assertEqual(p.vllm_tool_call_parser, "qwen4")
        self.assertEqual(p.sglang_reasoning_parser, "qwen3")
        self.assertEqual(p.sglang_tool_call_parser, "qwen3_coder")
        self.assertFalse(p.enable_qwen3_normalizer)
        self.assertTrue(p.has_vision_tower)
        self.assertEqual(p.vllm_env_name, "vllm-qwen4")
        self.assertTrue(p.trust_remote_code)
        self.assertTrue(p.prefer_eager_safetensors_on_lustre)
        self.assertEqual(p.sm80_indexer_kv_dtype, "bf16")

        # Validate engine gating: vllm and sglang enabled; lmdeploy and trtllm blocked
        for allowed in ("vllm", "sglang"):
            p.validate_engine(allowed)
        for blocked in ("lmdeploy", "trtllm"):
            with self.assertRaises(ValueError):
                p.validate_engine(blocked)

        # Round-trip JSON serialization
        p2 = ModelProfile.from_dict(json.loads(p.to_json()))
        self.assertEqual(p, p2)

    def test_qwen36_profile_strict_zero_regression(self) -> None:
        p = profile_from_hf_config_dict(_sample_qwen36_cfg())
        self.assertTrue(p.is_qwen36)
        self.assertFalse(p.is_qwen4)
        self.assertEqual(p.supported_engines, ("vllm", "sglang", "lmdeploy", "trtllm"))
        self.assertIsNone(p.vllm_env_name)
        self.assertFalse(p.trust_remote_code)
        self.assertFalse(p.prefer_eager_safetensors_on_lustre)
        self.assertIsNone(p.sm80_indexer_kv_dtype)
        self.assertIsNone(p.default_engram_offload)
        self.assertEqual(p.vllm_reasoning_parser, "qwen3")
        self.assertEqual(p.vllm_tool_call_parser, "qwen3_coder")
        self.assertTrue(p.enable_qwen3_normalizer)

        # Default contract remains pinned to Qwen3.6 unless BENCH_MODEL_ID overridden
        if "BENCH_MODEL_ID" not in os.environ:
            self.assertEqual(DEFAULT_MODEL_ID, "Qwen3.6-35B-A3B")
        self.assertIn("Qwen3.6", str(DEFAULT_MODEL_PATH))

    def test_resolve_real_qwen4_config_if_present(self) -> None:
        if (DEFAULT_QWEN4_MODEL_PATH / "config.json").is_file():
            p = resolve_model_profile(DEFAULT_QWEN4_MODEL_PATH)
            self.assertTrue(p.is_qwen4)
            self.assertEqual(p.num_moe_layers, 40)
            self.assertEqual(p.num_routed_experts, 256)


class TestVllmAdapterQwen4AndQwen36Parity(unittest.TestCase):
    def test_gpu_ampere_detection(self) -> None:
        self.assertTrue(_gpu_is_ampere_or_older({"gpu_name": "NVIDIA A800 80GB PCIe"}))
        self.assertFalse(_gpu_is_ampere_or_older({"gpu_name": "NVIDIA H100 80GB HBM3"}))
        self.assertTrue(_gpu_is_ampere_or_older({"name": "NVIDIA A800 80GB PCIe"}))
        self.assertTrue(_gpu_is_ampere_or_older({"name": "NVIDIA A100-SXM4-80GB"}))
        self.assertFalse(_gpu_is_ampere_or_older({"gpu_name": "NVIDIA H100 80GB HBM3"}))
        self.assertFalse(_gpu_is_ampere_or_older({"name": "NVIDIA B200"}))

    def test_qwen4_vllm_cmd_on_a800_vs_h100(self) -> None:
        p = profile_from_hf_config_dict(_sample_qwen4_cfg())
        adapter = VllmEngineAdapter()

        with tempfile.TemporaryDirectory() as td:
            fake_envs = Path(td)
            fake_bin = fake_envs / "vllm-qwen4" / "bin"
            fake_bin.mkdir(parents=True)
            (fake_bin / "vllm").write_text("#!/bin/sh\n", encoding="utf-8")
            (fake_bin / "python").write_text("#!/bin/sh\n", encoding="utf-8")

            with patch.dict(os.environ, {"BENCH_ENVS_ROOT": str(fake_envs)}, clear=False):
                # A800 + Lustre path
                mgr_a800 = _DummyMgr(
                    Path("/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/models/Qwen4-35B-A3B"),
                    DEFAULT_QWEN4_MODEL_ID,
                    p,
                    gpu_name="NVIDIA A800 80GB PCIe",
                )
                cmd, env = adapter.build_launch_cmd_and_env(mgr_a800, Path("/tmp/h.jsonl"), Path("/tmp/b.jsonl"))
                self.assertEqual(cmd[0], str(fake_bin / "python"))
                self.assertEqual(cmd[1], str(fake_bin / "vllm"))
                self.assertIn("--trust-remote-code", cmd)
                self.assertIn("--language-model-only", cmd)
                self.assertIn("--engram-config", cmd)
                self.assertIn('{"cpu_offload":true}', cmd)
                self.assertIn("--attention-config.indexer_kv_dtype", cmd)
                self.assertIn("bf16", cmd)
                self.assertIn("--safetensors-load-strategy", cmd)
                self.assertIn("eager", cmd)
                self.assertIn("--reasoning-parser", cmd)
                self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "qwen4")
                self.assertEqual(cmd[cmd.index("--tool-call-parser") + 1], "qwen4")
                self.assertTrue(env["PATH"].startswith(str(fake_bin)) or str(fake_bin) in env["PATH"])

                # H100 + local NVMe path -> omits sm80 bf16 indexer & Lustre eager strategy
                mgr_h100 = _DummyMgr(
                    Path("/data/models/Qwen4-35B-A3B"),
                    DEFAULT_QWEN4_MODEL_ID,
                    p,
                    gpu_name="NVIDIA H100 80GB HBM3",
                )
                cmd_h, _ = adapter.build_launch_cmd_and_env(mgr_h100, Path("/tmp/h.jsonl"), Path("/tmp/b.jsonl"))
                self.assertNotIn("--attention-config.indexer_kv_dtype", cmd_h)
                self.assertNotIn("--safetensors-load-strategy", cmd_h)
                self.assertIn("--trust-remote-code", cmd_h)

    def test_qwen36_vllm_cmd_unchanged(self) -> None:
        adapter = VllmEngineAdapter()
        mgr = _DummyMgr(
            Path("/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/models/Qwen3.6-35B-A3B"),
            "Qwen3.6-35B-A3B",
            QWEN36_DEFAULT_PROFILE,
            gpu_name="NVIDIA A800 80GB PCIe",
        )
        cmd, _ = adapter.build_launch_cmd_and_env(mgr, Path("/tmp/h.jsonl"), Path("/tmp/b.jsonl"))
        self.assertEqual(cmd[1], "serve")
        self.assertNotIn("--trust-remote-code", cmd)
        self.assertNotIn("--engram-config", cmd)
        self.assertNotIn("--attention-config.indexer_kv_dtype", cmd)
        self.assertNotIn("--safetensors-load-strategy", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "qwen3")
        self.assertEqual(cmd[cmd.index("--tool-call-parser") + 1], "qwen3_coder")

    def test_missing_vllm_qwen4_env_raises_clear_error(self) -> None:
        p = profile_from_hf_config_dict(_sample_qwen4_cfg())
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {"BENCH_ENVS_ROOT": td, "BENCH_VLLM_QWEN4_BIN": ""}, clear=False):
                with self.assertRaises(FileNotFoundError) as ctx:
                    _resolve_vllm_launch_prefix(p)
                self.assertIn("mount_multi_engine.sh vllm-qwen4", str(ctx.exception))


class TestCollectQwen4SoloAndBfclAdapter(unittest.TestCase):
    def test_select_sample50_stratified_6_families(self) -> None:
        from bench.replay.roster_646 import build_roster_646
        from scripts.collect_qwen4_solo import select_sample50_items

        roster, _ = build_roster_646()
        items = select_sample50_items(roster)
        self.assertEqual(len(items), 50)
        fams = {it["benchmark"] for it in items}
        self.assertEqual(fams, {"bfcl", "hotpotqa", "tau", "tac", "sab", "swe"})
        self.assertTrue(all(not it.get("uses_shared_tac") for it in items))
        # Unique slugs
        self.assertEqual(len({it["slug"] for it in items}), 50)

    def test_export_summary_csv_readable_by_scenario_v2(self) -> None:
        from bench.replay.roster_646 import build_roster_646
        from bench.replay.scenario_v2 import load_trajectory_catalog
        from scripts.collect_qwen4_solo import export_profiles_and_summary_csv, select_sample50_items

        roster, _ = build_roster_646()
        sample = select_sample50_items(roster)[:3]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "status").mkdir()
            (root / "meta_tokens").mkdir()
            (root / "moe_sidecar").mkdir()
            for it in sample:
                slug = it["slug"]
                (root / "status" / f"{slug}.json").write_text(
                    json.dumps(
                        {
                            "slug": slug,
                            "benchmark": it["benchmark"],
                            "case_id": it["case_id"],
                            "replay_eligible": True,
                            "tier": "S",
                            "passed": True,
                            "score": 1.0,
                            "solo_agent_s": 5.5,
                            "llm_calls": 4,
                            "tool_calls": 2,
                            "first_turn_prompt_tokens": 500,
                            "max_prompt_tokens": 1200,
                            "total_input_tokens": 3000,
                            "total_output_tokens": 400,
                            "tool_wait_s": 0.5,
                        }
                    ),
                    encoding="utf-8",
                )
            prof_p, csv_p = export_profiles_and_summary_csv(
                root, roster, model_id=DEFAULT_QWEN4_MODEL_ID, engine="vllm"
            )
            self.assertTrue(prof_p.is_file())
            self.assertTrue(csv_p.is_file())
            catalog = load_trajectory_catalog(root)
            self.assertEqual(len(catalog), 3)

    def test_bfcl_adapter_respects_bench_model_id(self) -> None:
        import importlib.util

        adapter_py = Path(__file__).resolve().parents[1] / "external_glue/bfcl/adapter.py"
        with patch.dict(os.environ, {"BENCH_MODEL_ID": "Qwen4-35B-A3B"}, clear=False):
            spec = importlib.util.spec_from_file_location("_test_bfcl_ad_q4", str(adapter_py))
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertEqual(mod.MODEL, "Qwen4-35B-A3B")
            self.assertEqual(mod.REGISTRY_NAME, "Qwen4-35B-A3B-FC")



    def test_read_jsonl_slice_tuple_unpacking_in_collector(self) -> None:
        from scripts.run_nscc_full_solo import read_jsonl_slice

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gw.jsonl"
            p.write_text(
                json.dumps({"run_task_id": "t1", "http_status": 200, "usage": {"prompt_tokens": 120, "completion_tokens": 30}}) + "\n"
                + json.dumps({"run_task_id": "t2", "http_status": 200, "prompt_tokens": 200, "completion_tokens": 40}) + "\n",
                encoding="utf-8",
            )
            recs, next_off = read_jsonl_slice(p, 0)
            self.assertIsInstance(recs, list)
            self.assertEqual(len(recs), 2)
            self.assertGreater(next_off, 0)
            filtered = [r for r in recs if isinstance(r, dict) and r.get("run_task_id") == "t1"]
            self.assertEqual(len(filtered), 1)
            self.assertEqual(filtered[0]["usage"]["prompt_tokens"], 120)



    def test_raw_runs_pass1_export_and_resume_detection(self) -> None:
        from bench.replay.roster_646 import build_roster_646
        from scripts.collect_qwen4_solo import export_profiles_and_summary_csv, is_slug_completed

        roster, _ = build_roster_646()
        sample_item = next(it for it in roster if it["benchmark"] == "hotpotqa")
        slug = sample_item["slug"]
        with tempfile.TemporaryDirectory() as td:
            exp = Path(td)
            (exp / "raw_runs").mkdir(parents=True)
            (exp / "meta_tokens").mkdir(parents=True)
            (exp / "moe_sidecar").mkdir(parents=True)
            (exp / "meta_tokens" / f"{slug}.json.zst").write_bytes(b"meta")
            (exp / "moe_sidecar" / f"{slug}.moe.npy.zst").write_bytes(b"moe")
            (exp / "raw_runs" / f"{slug}__pass1.json").write_text(
                json.dumps(
                    {
                        "slug": slug,
                        "benchmark": sample_item["benchmark"],
                        "case_id": sample_item["case_id"],
                        "replay_eligible": True,
                        "tier": "S",
                        "passed": True,
                        "score": 1.0,
                        "solo_agent_s": 3.5,
                        "llm_calls": 4,
                        "tool_calls": 3,
                        "first_turn_prompt_tokens": 500,
                        "max_prompt_tokens": 1200,
                        "total_input_tokens": 3000,
                        "total_output_tokens": 400,
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(is_slug_completed(exp, slug))
            prof_p, csv_p = export_profiles_and_summary_csv(
                exp, [sample_item], model_id="Qwen4-35B-A3B", engine="vllm"
            )
            prof_doc = json.loads(prof_p.read_text(encoding="utf-8"))
            self.assertEqual(prof_doc["num_profiles"], 1)
            self.assertEqual(prof_doc["profiles"][0]["slug"], slug)
            self.assertIn(slug, csv_p.read_text(encoding="utf-8"))



    def test_collector_run_tid_does_not_leak_case_id_or_slug(self) -> None:
        src = (Path(__file__).resolve().parents[1] / "scripts" / "collect_qwen4_solo.py").read_text(encoding="utf-8")
        self.assertIn('run_tid = f"q4rec_s{args.shard_index}_{idx + 1:04d}"', src)
        self.assertNotIn("_{slug}", src)


    def test_grade_with_fallback_preserves_error_result_without_raising(self) -> None:
        from scripts.collect_qwen4_solo import _grade_with_fallback

        class _ExplodingPlugin:
            family = "tac"

            def grade(self, run_task_id: str, case_id: str, wdir: Path):
                raise RuntimeError("EnvironmentBlocked: git workspace missing")

        with tempfile.TemporaryDirectory() as td, mock.patch("scripts.run_nscc_full_solo.time.sleep", return_value=None):
            gres, grade_s = _grade_with_fallback(_ExplodingPlugin(), "q4rec_s0_0001", "tac", "sde-create-new-characters", Path(td))
            self.assertEqual(gres.grade_status, "error")
            self.assertFalse(gres.passed)
            self.assertIsNone(gres.score)
            self.assertIn("EnvironmentBlocked", gres.error or "")
            self.assertGreaterEqual(grade_s, 0.0)

    def test_collect_qwen4_solo_slugs_arg_parsing(self) -> None:
        from scripts.collect_qwen4_solo import parse_args

        args = parse_args(["--phase", "tac_shared", "--slugs", "tac__a,tac__b", "--retry-failed"])
        self.assertEqual(args.phase, "tac_shared")
        self.assertEqual(args.slugs, "tac__a,tac__b")
        self.assertTrue(args.retry_failed)


if __name__ == "__main__":
    unittest.main()
