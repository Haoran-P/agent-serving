"""Unit tests for Multi-Engine Base: Local /tokenize, Qwen3/Coder Normalizer, Wire-Tap & 3-Way Audit."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest

from fastapi.testclient import TestClient

from bench.contracts import (
     DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MODEL_PATH,
    FILE_ARRIVALS_CSV,
    FILE_DATA_AUDIT_JSON,
    FILE_ENGINE_SAMPLES_JSONL,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_GPU_SAMPLES_JSONL,
    FILE_RUN_CONFIG_JSON,
    FILE_RUN_DEVICE_JSON,
    FILE_RUN_END_JSON,
    FILE_RUN_START_JSON,
    FILE_VLLM_HTTP_JSONL,
    ArrivalRow,
    GradeResult,
    OnlineRunResult,
    atomic_write_json,
)
from bench.harness.scenario_builder import write_arrivals_csv
from bench.gateway.qwen3_normalizer import (
    LocalTokenizerService,
    Qwen3StreamNormalizer,
    normalize_non_stream_response,
)
from bench.gateway.server import create_gateway_app
from bench.harness.evaluator import evaluate_run


class TestMultiEngineBase(unittest.TestCase):
    def test_default_max_model_len_is_65536(self) -> None:
        self.assertEqual(DEFAULT_MAX_MODEL_LEN, 65536)

    def test_local_tokenizer_service_qwen36(self) -> None:
        try:
            exists = (DEFAULT_MODEL_PATH / "tokenizer_config.json").is_file()
        except OSError:
            exists = False
        if not exists:
            self.skipTest("Qwen3.6 model tokenizer not staged on this host")
        svc = LocalTokenizerService(DEFAULT_MODEL_PATH, max_model_len=65536)
        self.assertTrue(svc.available)
        res = svc.tokenize_payload(
            {
                "messages": [{"role": "user", "content": "Compute 2 + 2."}],
                "add_generation_prompt": True,
                "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": False},
            }
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res["max_model_len"], 65536)
        self.assertGreater(res["count"], 5)
        self.assertEqual(res["count"], len(res["tokens"]))

    def test_qwen3_coder_non_stream_and_stream_normalizer(self) -> None:
        req_payload = {
            "model": "Qwen3.6-35B-A3B",
            "messages": [{"role": "user", "content": "Run weather tool"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "days": {"type": "integer"},
                                "metric": {"type": "boolean"},
                            },
                        },
                    },
                }
            ],
        }
        raw_resp = {
            "id": "engine-native-99",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": (
                            "Let me check the city and days.\n</think>\n\n"
                            "<tool_call>\n<function=get_weather>\n"
                            "<parameter=city>\nShenzhen\n</parameter>\n"
                            "<parameter=days>\n3\n</parameter>\n"
                            "<parameter=metric>\ntrue\n</parameter>\n"
                            "</function>\n</tool_call>"
                        ),
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 42, "completion_tokens": 28, "total_tokens": 70},
        }
        norm = normalize_non_stream_response(raw_resp, req_payload, canonical_id="chatcmpl-test01")
        self.assertEqual(norm["id"], "chatcmpl-test01")
        msg = norm["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "Let me check the city and days.")
        self.assertIsNone(msg["content"])
        self.assertEqual(norm["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(len(msg["tool_calls"]), 1)
        fn = msg["tool_calls"][0]["function"]
        self.assertEqual(fn["name"], "get_weather")
        self.assertEqual(json.loads(fn["arguments"]), {"city": "Shenzhen", "days": 3, "metric": True})

        # Streaming SSE normalizer
        sn = Qwen3StreamNormalizer(req_payload, canonical_id="chatcmpl-stream01", enable_parser_fallback=True)
        chunks_in = [
            {"id": "raw-1", "choices": [{"index": 0, "delta": {"content": "<tool_"}, "finish_reason": None}]},
            {"id": "raw-1", "choices": [{"index": 0, "delta": {"content": "call>\n<function=get_weather>\n<parameter=city>\nBeijing\n</parameter>\n<parameter=days>\n5\n</parameter>\n</function>\n</tool_call>"}, "finish_reason": None}]},
            {"id": "raw-1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        emitted: list[dict] = []
        for c in chunks_in:
            for s in sn.process_sse_data_line(json.dumps(c)):
                emitted.append(json.loads(s))
        tc_deltas = [e for e in emitted if e["choices"][0]["delta"].get("tool_calls")]
        self.assertEqual(len(tc_deltas), 1)
        self.assertEqual(tc_deltas[0]["id"], "chatcmpl-stream01")
        parsed_args = json.loads(tc_deltas[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(parsed_args, {"city": "Beijing", "days": 5})
        self.assertEqual(emitted[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_evaluator_adaptive_3way_audit_passes_without_worker_steps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t0 = time.monotonic_ns()
            write_arrivals_csv(
                root / FILE_ARRIVALS_CSV,
                [
                    ArrivalRow(
                        seq_id=1,
                        run_task_id="seq_0001",
                        offset_s=0.0,
                        benchmark="bfcl",
                        case_id="simple_0",
                        priority="urgent",
                        solo_agent_s=1.0,
                        is_scored=1,
                    )
                ],
            )
            atomic_write_json(root / FILE_RUN_START_JSON, {"monotonic_ns": t0, "wall_ns": t0})
            atomic_write_json(root / FILE_RUN_END_JSON, {"monotonic_ns": t0 + 500_000_000, "wall_ns": t0 + 500_000_000})
            atomic_write_json(root / FILE_RUN_CONFIG_JSON, {"engine": "sglang", "policy_spec": "noop"})
            atomic_write_json(
                root / FILE_RUN_DEVICE_JSON,
                {
                    "engine": "sglang",
                    "capabilities": {
                        "engine_name": "sglang",
                        "emit_gateway_http_trace": True,
                        "has_worker_steps": False,
                        "has_exact_prom_counters": False,
                    },
                    "model": "Qwen3.6-35B-A3B",
                },
            )
            rid = "chatcmpl-seq_0001-t1"
            tdir = root / "tasks/seq_0001"
            tdir.mkdir(parents=True)
            ores = OnlineRunResult(
                run_task_id="seq_0001",
                benchmark="bfcl",
                case_id="simple_0",
                priority="urgent",
                status="completed",
                online_start_ns=t0 + 1_000_000,
                agent_start_ns=t0 + 2_000_000,
                agent_end_ns=t0 + 100_000_000,
                online_end_ns=t0 + 101_000_000,
                requests=[
                    {
                        "request_id": rid,
                        "role": "agent",
                        "turn": 1,
                        "start_ns": t0 + 3_000_000,
                        "end_ns": t0 + 95_000_000,
                        "input_tokens": 50,
                        "output_tokens": 12,
                        "first_token_ns": t0 + 20_000_000,
                        "status": "completed",
                    }
                ],
                tools=[],
                events=[],
                tools_complete=True,
            )
            atomic_write_json(tdir / "online-result.json", ores.to_dict())
            gres = GradeResult(
                run_task_id="seq_0001",
                benchmark="bfcl",
                case_id="simple_0",
                grade_status="graded",
                score=1.0,
                passed=True,
                grade_start_ns=t0 + 200_000_000,
                grade_end_ns=t0 + 201_000_000,
            )
            atomic_write_json(tdir / "grade-result.json", gres.to_dict())

            (root / FILE_GATEWAY_REQUESTS_JSONL).write_text(
                json.dumps(
                    {
                        "run_task_id": "seq_0001",
                        "priority": "urgent",
                        "role": "agent",
                        "turn_index": 1,
                        "request_id": rid,
                        "streamed": True,
                        "http_status": 200,
                        "gateway_arrival_ns": t0 + 4_000_000,
                        "gateway_forward_ns": t0 + 5_000_000,
                        "gateway_first_byte_ns": t0 + 19_000_000,
                        "gateway_end_ns": t0 + 94_000_000,
                        "gateway_hold_ms": 1.0,
                        "prompt_tokens": 50,
                        "completion_tokens": 12,
                        "error": None,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (root / FILE_VLLM_HTTP_JSONL).write_text(
                json.dumps(
                    {
                        "order": 1,
                        "server_arrival_ns": t0 + 6_000_000,
                        "server_dispatch_ns": t0 + 6_000_000,
                        "first_stream_output_ns": t0 + 18_000_000,
                        "server_end_ns": t0 + 93_000_000,
                        "http_status": 200,
                        "streamed": True,
                        "request_id": rid,
                        "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
                        "metrics": {"time_to_first_token_ms": 12.0, "mean_itl_ms": 6.8},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (root / FILE_ENGINE_SAMPLES_JSONL).write_text("", encoding="utf-8")
            (root / FILE_GPU_SAMPLES_JSONL).write_text("", encoding="utf-8")

            evaluate_run(root)
            audit = json.loads((root / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            slo = json.loads((root / "slo-evaluation.json").read_text(encoding="utf-8"))
            self.assertTrue(audit["audit_passed"])
            self.assertEqual(audit["audit_mode"], "3-way")
            self.assertEqual(audit["engine"], "sglang")
            self.assertTrue(audit["three_way_id_match_http200"])
            self.assertEqual(slo["urgent"]["passed_count"], 1)


    def test_git_provenance_capture(self) -> None:
        from bench.replay.orchestrator import collect_git_provenance

        prov = collect_git_provenance()
        self.assertEqual(prov["branch"], "feat/multi-engine-64k")
        self.assertEqual(len(prov["commit_short"]), 7)
        self.assertEqual(len(prov["commit_full"]), 40)


    def test_unpack_trajectories_self_contained(self) -> None:
        from pathlib import Path
        import tempfile
        from bench.replay.trajectory_loader import unpack_trajectories_to_replay_bundle

        traj_root = Path("/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/trajectories_v034_qwen36_64k")
        if not (traj_root / "meta_tokens").is_dir():
            self.skipTest("Shared trajectory root not mounted")
        with tempfile.TemporaryDirectory() as td:
            plan = unpack_trajectories_to_replay_bundle(
                traj_root,
                [("seq_0001", "bfcl", "multi_turn_miss_param_150", "urgent")],
                Path(td) / "bundle",
                include_moe=True,
            )
            self.assertIn("seq_0001", plan)


    def test_sglang_default_mem_fraction_static_and_overrides(self) -> None:
        import sys
        from unittest import mock
        from bench.harness.adapters import sglang_adapter
        from bench.model_profile import profile_from_hf_config_dict

        qwen36_profile = profile_from_hf_config_dict(
            {
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "num_hidden_layers": 40,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                },
                "vision_config": {"depth": 27},
            }
        )
        dsv41_profile = profile_from_hf_config_dict(
            {
                "architectures": ["DeepseekV41ForCausalLM"],
                "model_type": "deepseek_v4",
                "num_hidden_layers": 50,
                "first_k_dense_replace": 2,
                "n_routed_experts": 384,
                "num_experts_per_tok": 8,
            }
        )

        class _StubMgr:
            def __init__(self, profile, gpu_mem_util=None, extra=None):
                self.model_path = Path("/tmp/dummy_model")
                self.model_id = "Qwen3.6-35B-A3B"
                self.model_profile = profile
                self.vllm_host = "127.0.0.1"
                self.vllm_port = 18220
                self.max_model_len = 65536
                self.max_num_seqs = 48
                self.max_num_batched_tokens = 8192
                self.gpu_memory_utilization = gpu_mem_util
                self.extra_vllm_args = list(extra or [])
                self.tp_size = profile.default_tp_size
                self.engram_offload = profile.default_engram_offload
                self.cuda_visible_devices = "0"
                self.gpu_info = {"gpu_index": 0, "gpu_uuid": "GPU-0", "name": "NVIDIA A800 80GB PCIe"}

        adapter = sglang_adapter.SglangEngineAdapter()
        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            sglang_adapter, "SGLANG_PYTHON", Path(sys.executable)
        ):
            http_p = Path(td) / "http.jsonl"
            batch_p = Path(td) / "batch.jsonl"

            cmd_q36, _ = adapter.build_launch_cmd_and_env(_StubMgr(qwen36_profile), http_p, batch_p)
            self.assertEqual(cmd_q36[cmd_q36.index("--mem-fraction-static") + 1], "0.94")

            cmd_dsv, _ = adapter.build_launch_cmd_and_env(_StubMgr(dsv41_profile), http_p, batch_p)
            self.assertEqual(cmd_dsv[cmd_dsv.index("--mem-fraction-static") + 1], "0.91")

            cmd_explicit, _ = adapter.build_launch_cmd_and_env(
                _StubMgr(qwen36_profile, gpu_mem_util=0.92), http_p, batch_p
            )
            self.assertEqual(cmd_explicit[cmd_explicit.index("--mem-fraction-static") + 1], "0.92")

            cmd_extra, _ = adapter.build_launch_cmd_and_env(
                _StubMgr(qwen36_profile, extra=["--mem-fraction-static=0.93"]), http_p, batch_p
            )
            self.assertNotIn("--mem-fraction-static", cmd_extra)
            self.assertIn("--mem-fraction-static=0.93", cmd_extra)

    def test_parse_sglang_kv_capacity_sums_k_v_and_mamba(self) -> None:
        from bench.harness.adapters.sglang_adapter import parse_sglang_kv_capacity

        hybrid_log = (
            "[2026-12-08 08:39:18] Mamba Cache is allocated. max_mamba_cache_size: 72, "
            "conv_state size: 0.10GB, ssm_state size: 4.28GB\n"
            "[2026-12-08 08:39:18] KV Cache is allocated. dtype: torch.bfloat16, "
            "#tokens: 261490, K size: 2.49 GB, V size: 2.49 GB\n"
        )
        cap = parse_sglang_kv_capacity(hybrid_log)
        self.assertEqual(cap["kv_cache_tokens"], 261490)
        self.assertEqual(cap["kv_cache_gib"], 4.98)
        self.assertEqual(cap["kv_cache_max_concurrency"], 3.99)
        self.assertEqual(cap["mamba_cache_slots"], 72)
        self.assertEqual(cap["mamba_cache_gib"], 4.38)

        single_kv_log = (
            "[2026-12-08 08:39:18] KV Cache is allocated. dtype: torch.bfloat16, "
            "#tokens: 180000, KV size: 12.34 GB\n"
        )
        cap2 = parse_sglang_kv_capacity(single_kv_log)
        self.assertEqual(cap2["kv_cache_tokens"], 180000)
        self.assertEqual(cap2["kv_cache_gib"], 12.34)
        self.assertIsNone(cap2["mamba_cache_slots"])
        self.assertIsNone(cap2["mamba_cache_gib"])



    def test_sglang_metrics_mapping_no_fake_zero_and_priority_dedup(self) -> None:
        from bench.harness.adapters.sglang_adapter import values_from_sglang_metrics

        # Empty or unrelated scrape must NOT fabricate num_preemptions_total = 0.0
        self.assertEqual(values_from_sglang_metrics(""), {})
        self.assertEqual(values_from_sglang_metrics("# HELP foo bar\nprocess_cpu_seconds_total 1.0\n"), {})

        # Transient gauge `num_retracted_reqs` must NOT be mapped to cumulative `num_preemptions_total`
        body_no_total = "\n".join([
            'sglang:num_running_reqs{model_name="m",priority=""} 5.0',
            'sglang:num_running_reqs{model_name="m",priority="0"} 3.0',
            'sglang:num_running_reqs{model_name="m",priority="1"} 2.0',
            'sglang:num_queue_reqs{model_name="m",priority=""} 4.0',
            'sglang:num_queue_reqs{model_name="m",priority="1"} 4.0',
            'sglang:token_usage{model_name="m"} 0.78',
            'sglang:full_token_usage{model_name="m"} 0.6125',
            'sglang:mamba_usage{model_name="m"} 0.7778',
            'sglang:swa_token_usage{model_name="m"} 0.25',
            'sglang:num_retracted_reqs{model_name="m"} 2.0',
            'sglang:num_retracted_requests_created{model_name="m"} 123456.0',
        ])
        parsed = values_from_sglang_metrics(body_no_total)
        self.assertNotIn("num_preemptions_total", parsed)
        self.assertEqual(parsed["num_requests_running"], 5.0)
        self.assertEqual(parsed["num_requests_waiting"], 4.0)
        self.assertAlmostEqual(parsed["kv_cache_usage_perc"], 0.78)
        self.assertAlmostEqual(parsed["full_kv_cache_usage_perc"], 0.6125)
        self.assertAlmostEqual(parsed["mamba_cache_usage_perc"], 0.7778)
        self.assertAlmostEqual(parsed["swa_kv_cache_usage_perc"], 0.25)

        # Cumulative counter `num_retracted_requests_total` (and token counters) mapped cleanly
        body_with_total = "\n".join([
            'sglang:num_running_reqs{model_name="m"} 3.0',
            'sglang:num_retracted_requests_total{model_name="m"} 7.0',
            'sglang:num_retracted_input_tokens_total{model_name="m"} 44803.0',
            'sglang:num_retracted_output_tokens_total{model_name="m"} 117.0',
            'sglang:prompt_tokens_total{model_name="m",is_streaming="true"} 1000.0',
            'sglang:prompt_tokens_total{model_name="m",is_streaming="false"} 200.0',
            'sglang:cached_tokens_total{model_name="m",cache_source="device"} 500.0',
            'sglang:generation_tokens_total{model_name="m",is_streaming="true"} 80.0',
            'sglang:num_requests_total{model_name="m",is_streaming="true"} 4.0',
        ])
        p2 = values_from_sglang_metrics(body_with_total)
        self.assertEqual(p2["num_preemptions_total"], 7.0)
        self.assertEqual(p2["num_retracted_input_tokens_total"], 44803.0)
        self.assertEqual(p2["num_retracted_output_tokens_total"], 117.0)
        self.assertEqual(p2["prompt_tokens_total"], 1200.0)
        self.assertEqual(p2["prefix_cache_queries_total"], 1200.0)
        self.assertEqual(p2["prefix_cache_hits_total"], 500.0)
        self.assertEqual(p2["generation_tokens_total"], 80.0)
        self.assertEqual(p2["request_success_total"], 4.0)

        # Fallback alias `num_retracted_reqs_total`
        p3 = values_from_sglang_metrics('sglang:num_retracted_reqs_total{model_name="m"} 2.0\n')
        self.assertEqual(p3["num_preemptions_total"], 2.0)

    def test_lmdeploy_metrics_mapping_no_fake_zero_and_capabilities(self) -> None:
        from bench.harness.adapters.base import get_engine_adapter
        from bench.harness.adapters.lmdeploy_adapter import values_from_lmdeploy_metrics

        self.assertEqual(values_from_lmdeploy_metrics(""), {})
        body = "\n".join([
            'lmdeploy:num_requests_running{model_name="m",engine="0"} 2.0',
            'lmdeploy:num_requests_waiting{model_name="m",engine="0"} 1.0',
            'lmdeploy:gpu_cache_usage_perc{model_name="m",engine="0"} 0.45',
            'lmdeploy:prompt_tokens_total{model_name="m",engine="0"} 300.0',
            'lmdeploy:generation_tokens_total{model_name="m",engine="0"} 25.0',
            'lmdeploy:cached_tokens_total{model_name="m",engine="0"} 100.0',
            'lmdeploy:num_requests_succeeded{model_name="m",engine="0"} 3.0',
        ])
        parsed = values_from_lmdeploy_metrics(body)
        self.assertNotIn("num_preemptions_total", parsed)
        self.assertAlmostEqual(parsed["kv_cache_usage_perc"], 0.45)
        self.assertEqual(parsed["request_success_total"], 3.0)

        parsed_with = values_from_lmdeploy_metrics(body + '\nlmdeploy:num_preemptions_total{model_name="m"} 4.0\n')
        self.assertEqual(parsed_with["num_preemptions_total"], 4.0)

        v_caps = get_engine_adapter("vllm").capabilities
        s_caps = get_engine_adapter("sglang").capabilities
        l_caps = get_engine_adapter("lmdeploy").capabilities
        t_caps = get_engine_adapter("trtllm").capabilities
        self.assertTrue(v_caps.has_preemption_counter and v_caps.has_worker_preemption_events)
        self.assertTrue(s_caps.has_preemption_counter and not s_caps.has_worker_preemption_events)
        self.assertTrue(not l_caps.has_preemption_counter and not l_caps.has_worker_preemption_events)
        self.assertTrue(not t_caps.has_preemption_counter and not t_caps.has_worker_preemption_events)

    def test_compute_prometheus_deltas_lazy_counters(self) -> None:
        from bench.harness.adapters.base import compute_prometheus_deltas

        init_v = {"num_requests_running": 0.0, "kv_cache_usage_perc": 0.0}
        final_v = {
            "num_requests_running": 0.0,
            "kv_cache_usage_perc": 0.1,
            "mamba_cache_usage_perc": 0.2,
            "prompt_tokens_total": 5000.0,
            "num_preemptions_total": 3.0,
        }
        deltas = compute_prometheus_deltas(init_v, final_v)
        self.assertEqual(deltas["prompt_tokens_total"], 5000.0)
        self.assertEqual(deltas["num_preemptions_total"], 3.0)
        self.assertAlmostEqual(deltas["kv_cache_usage_perc"], 0.1)
        self.assertNotIn("mamba_cache_usage_perc", deltas)

        # Absent in both init and final -> not fabricated
        deltas_empty = compute_prometheus_deltas(init_v, init_v)
        self.assertNotIn("num_preemptions_total", deltas_empty)

    def test_evaluator_lazy_sglang_counters_and_null_worker_preemptions(self) -> None:
        from bench.contracts import FILE_METRICS_FINAL_PROM, FILE_METRICS_INITIAL_PROM, FILE_VLLM_WORKER_JSONL
        from bench.harness.adapters.base import get_engine_adapter

        for engine, init_prom, final_prom, exp_pre, exp_pt in [
            (
                "sglang",
                'sglang:num_running_reqs{model_name="m"} 0.0\nsglang:token_usage{model_name="m"} 0.0\n',
                (
                    'sglang:num_running_reqs{model_name="m"} 0.0\n'
                    'sglang:token_usage{model_name="m"} 0.0\n'
                    'sglang:prompt_tokens_total{model_name="m",is_streaming="true"} 50.0\n'
                    'sglang:generation_tokens_total{model_name="m",is_streaming="true"} 12.0\n'
                    'sglang:num_requests_total{model_name="m",is_streaming="true"} 1.0\n'
                    'sglang:num_retracted_requests_total{model_name="m"} 2.0\n'
                ),
                2.0,
                50.0,
            ),
            (
                "lmdeploy",
                'lmdeploy:num_requests_running{model_name="m"} 0.0\nlmdeploy:prompt_tokens_total{model_name="m"} 0.0\n',
                'lmdeploy:num_requests_running{model_name="m"} 0.0\nlmdeploy:prompt_tokens_total{model_name="m"} 50.0\n',
                None,
                50.0,
            ),
        ]:
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                t0 = time.monotonic_ns()
                write_arrivals_csv(
                    root / FILE_ARRIVALS_CSV,
                    [
                        ArrivalRow(
                            seq_id=1,
                            run_task_id="seq_0001",
                            offset_s=0.0,
                            benchmark="bfcl",
                            case_id="simple_0",
                            priority="normal",
                            solo_agent_s=1.0,
                            is_scored=1,
                        )
                    ],
                )
                atomic_write_json(root / FILE_RUN_START_JSON, {"monotonic_ns": t0, "wall_ns": t0})
                atomic_write_json(root / FILE_RUN_END_JSON, {"monotonic_ns": t0 + 500_000_000, "wall_ns": t0 + 500_000_000})
                atomic_write_json(root / FILE_RUN_CONFIG_JSON, {"engine": engine, "policy_spec": "noop"})
                atomic_write_json(
                    root / FILE_RUN_DEVICE_JSON,
                    {"engine": engine, "capabilities": get_engine_adapter(engine).capabilities.to_dict(), "model": "Qwen3.6-35B-A3B"},
                )
                rid = "chatcmpl-seq_0001-t1"
                tdir = root / "tasks/seq_0001"
                tdir.mkdir(parents=True)
                atomic_write_json(
                    tdir / "online-result.json",
                    OnlineRunResult(
                        run_task_id="seq_0001",
                        benchmark="bfcl",
                        case_id="simple_0",
                        priority="normal",
                        status="completed",
                        online_start_ns=t0 + 1_000_000,
                        agent_start_ns=t0 + 2_000_000,
                        agent_end_ns=t0 + 100_000_000,
                        online_end_ns=t0 + 101_000_000,
                        requests=[{
                            "request_id": rid, "role": "agent", "turn": 1,
                            "start_ns": t0 + 3_000_000, "end_ns": t0 + 95_000_000,
                            "input_tokens": 50, "output_tokens": 12,
                            "first_token_ns": t0 + 20_000_000, "status": "completed",
                        }],
                        tools=[], events=[], tools_complete=True,
                    ).to_dict(),
                )
                atomic_write_json(
                    tdir / "grade-result.json",
                    GradeResult(
                        run_task_id="seq_0001", benchmark="bfcl", case_id="simple_0",
                        grade_status="graded", score=1.0, passed=True,
                        grade_start_ns=t0 + 200_000_000, grade_end_ns=t0 + 201_000_000,
                    ).to_dict(),
                )
                (root / FILE_GATEWAY_REQUESTS_JSONL).write_text(
                    json.dumps({
                        "run_task_id": "seq_0001", "priority": "normal", "role": "agent", "turn_index": 1,
                        "request_id": rid, "streamed": True, "http_status": 200,
                        "gateway_arrival_ns": t0 + 4_000_000, "gateway_forward_ns": t0 + 5_000_000,
                        "gateway_first_byte_ns": t0 + 19_000_000, "gateway_end_ns": t0 + 94_000_000,
                        "gateway_hold_ms": 1.0, "prompt_tokens": 50, "completion_tokens": 12, "error": None,
                    }) + "\n",
                    encoding="utf-8",
                )
                (root / FILE_VLLM_HTTP_JSONL).write_text(
                    json.dumps({
                        "request_id": rid, "http_status": 200,
                        "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
                        "arrival_ns": t0 + 5_000_000, "first_token_ns": t0 + 19_000_000, "finished_ns": t0 + 94_000_000,
                    }) + "\n",
                    encoding="utf-8",
                )
                (root / FILE_VLLM_WORKER_JSONL).write_text(
                    json.dumps({
                        "step": 1, "before_ns": t0 + 6_000_000, "at_ns": t0 + 18_000_000,
                        "scheduled_tokens": 50,
                        "new_requests": {rid: {"prompt_length": 50, "computed_before": 0}},
                        "resumed_request_ids": [], "preempted_request_ids": [], "finished_request_ids": [],
                        "tokens_by_request": {rid: 50}, "prefill_by_request": {rid: 50},
                    }) + "\n",
                    encoding="utf-8",
                )
                (root / FILE_METRICS_INITIAL_PROM).write_text(init_prom, encoding="utf-8")
                (root / FILE_METRICS_FINAL_PROM).write_text(final_prom, encoding="utf-8")
                (root / FILE_ENGINE_SAMPLES_JSONL).write_text("", encoding="utf-8")
                (root / FILE_GPU_SAMPLES_JSONL).write_text("", encoding="utf-8")

                evaluate_run(root)
                audit = json.loads((root / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
                self.assertTrue(audit["audit_passed"])
                self.assertEqual(audit["counter_deltas"].get("prompt_tokens_total"), exp_pt)
                if exp_pre is None:
                    self.assertNotIn("num_preemptions_total", audit["counter_deltas"])
                else:
                    self.assertEqual(audit["counter_deltas"].get("num_preemptions_total"), exp_pre)
                self.assertIsNone(audit["worker_scheduling_events"]["preempted_req_ids_reported"])
                self.assertIsNone(audit["worker_scheduling_events"]["resumed_req_ids_reported"])
                self.assertEqual(audit["worker_scheduling_events"]["nonempty_steps_with_flags"], 0)

    def test_export_replay_artifacts_includes_prom_snapshots_by_default(self) -> None:
        from bench.replay.orchestrator import export_replay_artifacts

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            run_dir = base / "run"
            exp_dir = base / "exp"
            run_dir.mkdir()
            (run_dir / "metrics-initial.prom").write_text("sglang:token_usage 0.0\n", encoding="utf-8")
            (run_dir / "metrics-final.prom").write_text("sglang:token_usage 0.0\n", encoding="utf-8")
            (run_dir / "gpu-worker-steps.jsonl").write_text("{}\n", encoding="utf-8")
            export_replay_artifacts(run_dir, exp_dir, keep_raw_traces=False)
            self.assertTrue((exp_dir / "metrics-initial.prom").is_file())
            self.assertTrue((exp_dir / "metrics-final.prom").is_file())
            self.assertFalse((exp_dir / "gpu-worker-steps.jsonl").exists())




    def test_waveform_causal_view_preemption_lazy_and_unsupported(self) -> None:
        from bench.harness.waveform_ext import _inject_causal_metrics_and_zones

        dummy_task = {"benchmark": "bfcl", "task_id": "t1", "start": 0, "end": 40_000_000_000}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # SGLang lazy sample appearing after initial kv sample (1.0 -> 1.0 still counts as 1)
            trace_sgl = {
                "metadata": {
                    "engine": "sglang",
                    "capabilities": {"has_preemption_counter": True},
                    "engine_counter_deltas": {},
                },
                "metrics": [
                    {"id": "kv_cache_usage_perc", "samples": [{"at": 0, "value": 10.0}, {"at": 20_000_000_000, "value": 95.0}]},
                    {"id": "num_preemptions_total", "samples": [{"at": 5_000_000_000, "value": 1.0}, {"at": 30_000_000_000, "value": 1.0}]},
                ],
                "tasks": [dict(dummy_task)],
            }
            _inject_causal_metrics_and_zones(trace_sgl, {"tasks": [], "requests": []}, root, 0)
            self.assertEqual(trace_sgl["metadata"]["causal_view"]["preemptions_total"], 1)

            # SGLang lazy counter via metrics-initial.prom / metrics-final.prom (absent at init, 3 at final)
            (root / "metrics-initial.prom").write_text('sglang:token_usage{model_name="m"} 0.0\n', encoding="utf-8")
            (root / "metrics-final.prom").write_text(
                'sglang:token_usage{model_name="m"} 0.0\nsglang:num_retracted_requests_total{model_name="m"} 3.0\n',
                encoding="utf-8",
            )
            trace_sgl_prom = {
                "metadata": {
                    "engine": "sglang",
                    "capabilities": {"has_preemption_counter": True},
                    "engine_counter_deltas": {},
                },
                "metrics": [{"id": "kv_cache_usage_perc", "samples": [{"at": 0, "value": 10.0}, {"at": 40_000_000_000, "value": 96.0}]}],
                "tasks": [dict(dummy_task)],
            }
            _inject_causal_metrics_and_zones(trace_sgl_prom, {"tasks": [], "requests": []}, root, 0)
            self.assertEqual(trace_sgl_prom["metadata"]["causal_view"]["preemptions_total"], 3)

            # LMDeploy unsupported -> None and N/A label (never fake 0)
            (root / "metrics-initial.prom").write_text('lmdeploy:gpu_cache_usage_perc{model_name="m"} 0.0\n', encoding="utf-8")
            (root / "metrics-final.prom").write_text('lmdeploy:gpu_cache_usage_perc{model_name="m"} 0.0\n', encoding="utf-8")
            trace_lmd = {
                "metadata": {
                    "engine": "lmdeploy",
                    "capabilities": {"has_preemption_counter": False},
                    "engine_counter_deltas": {},
                },
                "metrics": [
                    {
                        "id": "kv_cache_usage_perc",
                        "samples": [
                            {"at": 0, "value": 95.0},
                            {"at": 10_000_000_000, "value": 96.0},
                            {"at": 20_000_000_000, "value": 96.0},
                            {"at": 40_000_000_000, "value": 95.0},
                        ],
                    }
                ],
                "tasks": [dict(dummy_task)],
            }
            _inject_causal_metrics_and_zones(trace_lmd, {"tasks": [], "requests": []}, root, 0)
            cv = trace_lmd["metadata"]["causal_view"]
            self.assertIsNone(cv["preemptions_total"])
            self.assertTrue(any("未采集" in z["zone_label"] for z in cv["zones"]))


if __name__ == "__main__":
    unittest.main()
