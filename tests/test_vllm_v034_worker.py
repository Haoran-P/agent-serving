"""Adversarial unit tests for vLLM 0.34.0 BatchTraceWorker (Model Runner V2) and Extensible KV parsing."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput

from bench.contracts import (
    DEFAULT_MODEL_ID,
    FILE_ARRIVALS_CSV,
    FILE_DATA_AUDIT_JSON,
    FILE_ENGINE_SAMPLES_JSONL,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_GATEWAY_TASKS_JSONL,
    FILE_METRICS_FINAL_PROM,
    FILE_METRICS_INITIAL_PROM,
    FILE_RUN_CONFIG_JSON,
    FILE_RUN_DEVICE_JSON,
    FILE_RUN_END_JSON,
    FILE_RUN_START_JSON,
    FILE_VLLM_HTTP_JSONL,
    FILE_VLLM_WORKER_JSONL,
    WAVEFORM_LEGACY_DIR,
    ArrivalRow,
    atomic_write_json,
)
from bench.harness.engine_manager import parse_vllm_kv_capacity
from bench.harness.evaluator import evaluate_run
from bench.harness.scenario_builder import write_arrivals_csv
from bench.harness.waveform_ext import render_benchmark_waveform

if str(WAVEFORM_LEGACY_DIR) not in sys.path:
    sys.path.insert(0, str(WAVEFORM_LEGACY_DIR))

from serving_batch_worker import BatchTraceWorker  # noqa: E402
from vllm.v1.worker.gpu_worker import Worker  # noqa: E402


def _make_new_req(
    req_id: str,
    prompt_len: int,
    *,
    num_computed_tokens: int = 0,
    output_len: int = 0,
) -> NewRequestData:
    prompt_ids = list(range(1, prompt_len + 1))
    prefill_ids = prompt_ids + list(range(10001, 10001 + output_len))
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=prompt_ids,
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        block_ids=([1],),
        num_computed_tokens=num_computed_tokens,
        lora_request=None,
        prefill_token_ids=prefill_ids,
    )


def _make_sched_output(
    *,
    new_reqs: list[NewRequestData] | None = None,
    cached_ids: list[str] | None = None,
    cached_computed: list[int] | None = None,
    cached_outputs: list[int] | None = None,
    scheduled_tokens: dict[str, int] | None = None,
    finished_ids: set[str] | None = None,
    preempted_ids: set[str] | None = None,
) -> SchedulerOutput:
    c_ids = list(cached_ids or [])
    c_comp = list(cached_computed or [])
    c_out = list(cached_outputs or [0] * len(c_ids))
    sched_toks = dict(scheduled_tokens or {})
    cached = CachedRequestData(
        req_ids=c_ids,
        new_token_ids=[],
        new_block_ids=[None] * len(c_ids),
        num_computed_tokens=c_comp,
        num_output_tokens=c_out,
    )
    return SchedulerOutput(
        scheduled_new_reqs=list(new_reqs or []),
        scheduled_cached_reqs=cached,
        num_scheduled_tokens=sched_toks,
        total_num_scheduled_tokens=sum(sched_toks.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(finished_ids or set()),
        free_encoder_mm_hashes=[],
        preempted_req_ids=set(preempted_ids) if preempted_ids is not None else None,
    )


class _DummyTraceWorker(BatchTraceWorker):
    """Instantiates BatchTraceWorker without GPU init, stubbing Worker.execute_model."""

    def __init__(self) -> None:
        pass


class TestVllmV034Adaptation(unittest.TestCase):
    def test_cached_request_data_has_no_resumed_req_ids_in_v034(self) -> None:
        empty = CachedRequestData.make_empty()
        self.assertFalse(hasattr(empty, "resumed_req_ids"))

    def test_parse_vllm_kv_capacity_extensible_and_static(self) -> None:
        ext_log = "\n".join(
            [
                "INFO 12-03 21:00:01 [gpu_worker.py:796] Available KV cache memory: 69.80 GiB",
                "INFO 12-03 21:00:18 [extensible_kv_cache.py:694] Memory after warmup: 14.12 GiB free, "
                "0.25 GiB committed to the KV cache, 1.48 GiB kept for transient activations "
                "(1.48 GiB allocated at peak, 0.40 GiB of torch reservation growth); "
                "506 KV cache blocks (12.18 GiB) fit within the requested 79.15 GiB. "
                "Torch may reserve up to 66.72 GiB.",
                "INFO 12-03 21:00:18 [kv_cache_utils.py:1169] GPU KV cache size: 534,336 tokens, "
                "Maximum concurrency for 32,768 tokens per request: 16.31x",
            ]
        )
        parsed_ext = parse_vllm_kv_capacity(ext_log)
        self.assertEqual(parsed_ext["kv_cache_mode"], "extensible")
        self.assertEqual(parsed_ext["kv_cache_blocks"], 506)
        self.assertAlmostEqual(parsed_ext["kv_cache_gib"], 12.18)
        self.assertEqual(parsed_ext["kv_cache_tokens"], 534336)
        self.assertAlmostEqual(parsed_ext["kv_cache_max_concurrency"], 16.31)

        static_log = "\n".join(
            [
                "INFO 12-03 21:05:01 [gpu_worker.py:796] Available KV cache memory: 1.50 GiB",
                "INFO 12-03 21:05:02 [kv_cache_utils.py:1169] GPU KV cache size: 65,472 tokens, "
                "Maximum concurrency for 32,768 tokens per request: 2.00x",
            ]
        )
        parsed_static = parse_vllm_kv_capacity(static_log)
        self.assertEqual(parsed_static["kv_cache_mode"], "static")
        self.assertIsNone(parsed_static["kv_cache_blocks"])
        self.assertAlmostEqual(parsed_static["kv_cache_gib"], 1.50)
        self.assertEqual(parsed_static["kv_cache_tokens"], 65472)

    def test_batch_trace_worker_multi_preemption_empty_step_abort_and_4way_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            trace_file = run_dir / FILE_VLLM_WORKER_JSONL
            worker = _DummyTraceWorker()

            r1_ext = "chatcmpl-req1"
            r1_int = f"{r1_ext}-1111aaaa"
            r2_ext = "chatcmpl-req2"
            r2_int = f"{r2_ext}-2222bbbb"
            r3_abort = "chatcmpl-aborted-3333cccc"

            base_ns = 1_000_000_000_000
            clock = [base_ns]

            def _tick_ns() -> int:
                clock[0] += 1_000_000  # +1ms
                return clock[0]

            origin_ns = base_ns
            with patch.dict(os.environ, {"AGENT_BATCH_TRACE": str(trace_file)}), patch.object(
                Worker, "execute_model", return_value=None
            ), patch("serving_batch_worker.time.monotonic_ns", side_effect=_tick_ns):
                self.assertIsNone(worker.execute_model(None))

                # Step 1: Admit r1 (prompt=100, cached=20 -> local_compute=80, chunk=50)
                #         and r2 (prompt=60, cached=0 -> local_compute=60, full prefill=60)
                worker.execute_model(
                    _make_sched_output(
                        new_reqs=[
                            _make_new_req(r1_int, 100, num_computed_tokens=20),
                            _make_new_req(r2_int, 60, num_computed_tokens=0),
                        ],
                        scheduled_tokens={r1_int: 50, r2_int: 60},
                    )
                )

                # Step 2: r1 finishes remaining 30 prompt tokens; r2 decodes 1 token
                worker.execute_model(
                    _make_sched_output(
                        cached_ids=[r1_int, r2_int],
                        cached_computed=[70, 60],
                        cached_outputs=[0, 1],
                        scheduled_tokens={r1_int: 30, r2_int: 1},
                    )
                )

                # Step 3: r1 decodes 1 token; r2 is PREEMPTED!
                worker.execute_model(
                    _make_sched_output(
                        cached_ids=[r1_int],
                        cached_computed=[100],
                        cached_outputs=[1],
                        scheduled_tokens={r1_int: 1},
                        preempted_ids={r2_int},
                    )
                )

                # Empty 0-token step carrying preemption of r1 + retirement of never-scheduled aborted r3
                worker.execute_model(
                    _make_sched_output(
                        scheduled_tokens={},
                        preempted_ids={r1_int},
                        finished_ids={r3_abort},
                    )
                )

                # Step 4: V2 Resume BOTH r1 (prompt=100, output_so_far=2, cached=40, chunk=62)
                #         and r2 (prompt=60, output_so_far=2, cached=0, chunk=62)
                worker.execute_model(
                    _make_sched_output(
                        new_reqs=[
                            _make_new_req(r1_int, 100, num_computed_tokens=40, output_len=2),
                            _make_new_req(r2_int, 60, num_computed_tokens=0, output_len=2),
                        ],
                        scheduled_tokens={r1_int: 62, r2_int: 62},
                    )
                )

                # Step 5: Preempt r2 a SECOND time while r1 decodes final token
                worker.execute_model(
                    _make_sched_output(
                        cached_ids=[r1_int],
                        cached_computed=[102],
                        cached_outputs=[3],
                        scheduled_tokens={r1_int: 1},
                        preempted_ids={r2_int},
                    )
                )

                # Step 6: r1 finishes; r2 resumes a SECOND time (cached=20, sched=43)
                worker.execute_model(
                    _make_sched_output(
                        new_reqs=[_make_new_req(r2_int, 60, num_computed_tokens=20, output_len=3)],
                        scheduled_tokens={r2_int: 43},
                        finished_ids={r1_int},
                    )
                )

                # Step 7: r2 decodes 1 final token and finishes on next empty cleanup step
                worker.execute_model(
                    _make_sched_output(
                        cached_ids=[r2_int],
                        cached_computed=[63],
                        cached_outputs=[4],
                        scheduled_tokens={r2_int: 1},
                    )
                )
                worker.execute_model(_make_sched_output(finished_ids={r2_int}))
                worker._trace_stream.close()

            steps = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(steps), 7)
            for i, st in enumerate(steps, 1):
                self.assertEqual(st["step"], i)
                self.assertEqual(set(st["tokens_by_request"]), set(st["prefill_by_request"]))
                for k, n_tok in st["tokens_by_request"].items():
                    p_tok = st["prefill_by_request"][k]
                    self.assertTrue(0 <= p_tok <= n_tok and n_tok > 0)

            self.assertEqual(
                steps[0]["new_requests"],
                {
                    r1_int: {"prompt_length": 100, "computed_before": 20},
                    r2_int: {"prompt_length": 60, "computed_before": 0},
                },
            )
            for later_step in steps[1:]:
                self.assertEqual(later_step["new_requests"], {})

            self.assertEqual(steps[2]["preempted_request_ids"], [r2_int])
            self.assertEqual(steps[3]["preempted_request_ids"], [r1_int])
            self.assertEqual(steps[3]["resumed_request_ids"], [r1_int, r2_int])
            self.assertEqual(steps[3]["prefill_by_request"][r1_int], 60)
            self.assertEqual(steps[3]["prefill_by_request"][r2_int], 60)
            self.assertEqual(steps[5]["resumed_request_ids"], [r2_int])
            self.assertEqual(steps[5]["prefill_by_request"][r2_int], 40)
            self.assertEqual(worker._trace_prompt_lengths, {})

            end_ns = clock[0] + 10_000_000
            write_arrivals_csv(
                run_dir / FILE_ARRIVALS_CSV,
                [
                    ArrivalRow(
                        seq_id=1,
                        run_task_id="seq_0001",
                        offset_s=0.0,
                        benchmark="bfcl",
                        case_id="multi_turn_base_1",
                        priority="urgent",
                        is_scored=1,
                        solo_agent_s=1.0,
                    )
                ],
            )
            atomic_write_json(run_dir / FILE_RUN_CONFIG_JSON, {"scenario": "SMOKE6", "policy_spec": "noop"})
            atomic_write_json(run_dir / FILE_RUN_START_JSON, {"monotonic_ns": origin_ns, "wall_time_ns": 1700000000 * 10**9})
            atomic_write_json(run_dir / FILE_RUN_END_JSON, {"monotonic_ns": end_ns, "wall_time_ns": 1700000001 * 10**9})
            atomic_write_json(
                run_dir / FILE_RUN_DEVICE_JSON,
                {
                    "model": DEFAULT_MODEL_ID,
                    "endpoint": "http://127.0.0.1:18110/v1",
                    "vllm_endpoint": "http://127.0.0.1:18120/v1",
                    "gpu_index": 0,
                    "gpu_uuid": "GPU-0000",
                    "gpu_name": "NVIDIA A800 80GB PCIe",
                    "hostname": "test-host",
                    "boot_id": "boot-0000",
                    "kv_cache_mode": "extensible",
                    "kv_cache_gib": 12.18,
                    "kv_cache_tokens": 534336,
                },
            )
            atomic_write_json(
                run_dir / "dispatch-windows.json",
                [
                    {
                        "seq_id": 1,
                        "run_task_id": "seq_0001",
                        "planned_ns": origin_ns,
                        "submitted_ns": origin_ns,
                        "online_start_ns": origin_ns,
                        "agent_start_ns": origin_ns,
                        "agent_end_ns": end_ns,
                        "online_end_ns": end_ns,
                        "status": "completed",
                    }
                ],
            )
            tdir = run_dir / "tasks/seq_0001"
            tdir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                tdir / "online-result.json",
                {
                    "run_task_id": "seq_0001",
                    "benchmark": "bfcl",
                    "case_id": "multi_turn_base_1",
                    "priority": "urgent",
                    "status": "completed",
                    "online_start_ns": origin_ns,
                    "agent_start_ns": origin_ns,
                    "agent_end_ns": end_ns,
                    "online_end_ns": end_ns,
                    "requests": [
                        {
                            "request_id": r1_ext,
                            "role": "agent",
                            "turn": 1,
                            "start_ns": origin_ns + 100_000,
                            "end_ns": steps[5]["at_ns"] + 50_000,
                            "input_tokens": 100,
                            "output_tokens": 4,
                            "status": "completed",
                        },
                        {
                            "request_id": r2_ext,
                            "role": "agent",
                            "turn": 2,
                            "start_ns": origin_ns + 200_000,
                            "end_ns": steps[6]["at_ns"] + 50_000,
                            "input_tokens": 60,
                            "output_tokens": 5,
                            "status": "completed",
                        },
                    ],
                    "tools": [],
                    "events": [],
                    "tools_complete": True,
                },
            )
            atomic_write_json(
                tdir / "grade-result.json",
                {
                    "run_task_id": "seq_0001",
                    "benchmark": "bfcl",
                    "case_id": "multi_turn_base_1",
                    "grade_status": "graded",
                    "score": 1.0,
                    "passed": True,
                    "grade_start_ns": end_ns + 1000,
                    "grade_end_ns": end_ns + 2000,
                    "details": {},
                },
            )
            (run_dir / FILE_GATEWAY_TASKS_JSONL).write_text(
                json.dumps({"event": "start", "run_task_id": "seq_0001", "priority": "urgent"}) + "\n",
                encoding="utf-8",
            )
            gw_lines = [
                {
                    "run_task_id": "seq_0001",
                    "priority": "urgent",
                    "role": "agent",
                    "turn_index": 1,
                    "request_id": r1_ext,
                    "streamed": False,
                    "http_status": 200,
                    "gateway_arrival_ns": origin_ns + 120_000,
                    "gateway_forward_ns": origin_ns + 130_000,
                    "gateway_first_byte_ns": steps[0]["at_ns"],
                    "gateway_end_ns": steps[5]["at_ns"] + 30_000,
                    "gateway_hold_ms": 0.01,
                    "prompt_tokens": 100,
                    "completion_tokens": 4,
                },
                {
                    "run_task_id": "seq_0001",
                    "priority": "urgent",
                    "role": "agent",
                    "turn_index": 2,
                    "request_id": r2_ext,
                    "streamed": False,
                    "http_status": 200,
                    "gateway_arrival_ns": origin_ns + 220_000,
                    "gateway_forward_ns": origin_ns + 230_000,
                    "gateway_first_byte_ns": steps[0]["at_ns"],
                    "gateway_end_ns": steps[6]["at_ns"] + 30_000,
                    "gateway_hold_ms": 0.01,
                    "prompt_tokens": 60,
                    "completion_tokens": 5,
                },
            ]
            (run_dir / FILE_GATEWAY_REQUESTS_JSONL).write_text(
                "\n".join(json.dumps(x) for x in gw_lines) + "\n", encoding="utf-8"
            )
            http_lines = [
                {
                    "order": 1,
                    "request_id": r1_ext,
                    "http_status": 200,
                    "streamed": False,
                    "server_arrival_ns": origin_ns + 140_000,
                    "server_dispatch_ns": origin_ns + 145_000,
                    "server_end_ns": steps[5]["at_ns"] + 10_000,
                    "usage": {"prompt_tokens": 100, "completion_tokens": 4},
                    "metrics": {"queue_time_ms": 1.0, "time_to_first_token_ms": 5.0, "mean_itl_ms": 2.0},
                },
                {
                    "order": 2,
                    "request_id": r2_ext,
                    "http_status": 200,
                    "streamed": False,
                    "server_arrival_ns": origin_ns + 240_000,
                    "server_dispatch_ns": origin_ns + 245_000,
                    "server_end_ns": steps[6]["at_ns"] + 10_000,
                    "usage": {"prompt_tokens": 60, "completion_tokens": 5},
                    "metrics": {"queue_time_ms": 1.0, "time_to_first_token_ms": 5.0, "mean_itl_ms": 2.0},
                },
            ]
            (run_dir / FILE_VLLM_HTTP_JSONL).write_text(
                "\n".join(json.dumps(x) for x in http_lines) + "\n", encoding="utf-8"
            )

            prom_init = "\n".join(
                [
                    f'vllm:prompt_tokens_total{{model_name="{DEFAULT_MODEL_ID}"}} 0',
                    f'vllm:generation_tokens_total{{model_name="{DEFAULT_MODEL_ID}"}} 0',
                    f'vllm:request_success_total{{model_name="{DEFAULT_MODEL_ID}"}} 0',
                    f'vllm:prompt_tokens_by_source_total{{model_name="{DEFAULT_MODEL_ID}",source="local_compute"}} 0',
                    f'vllm:num_preemptions_total{{model_name="{DEFAULT_MODEL_ID}"}} 0',
                    f'vllm:prefix_cache_hits_total{{model_name="{DEFAULT_MODEL_ID}"}} 0',
                    f'vllm:prefix_cache_queries_total{{model_name="{DEFAULT_MODEL_ID}"}} 0',
                ]
            )
            prom_final = "\n".join(
                [
                    f'vllm:prompt_tokens_total{{model_name="{DEFAULT_MODEL_ID}"}} 160',
                    f'vllm:generation_tokens_total{{model_name="{DEFAULT_MODEL_ID}"}} 9',
                    f'vllm:request_success_total{{model_name="{DEFAULT_MODEL_ID}"}} 2',
                    f'vllm:prompt_tokens_by_source_total{{model_name="{DEFAULT_MODEL_ID}",source="local_compute"}} 140',
                    f'vllm:num_preemptions_total{{model_name="{DEFAULT_MODEL_ID}"}} 3',
                    f'vllm:prefix_cache_hits_total{{model_name="{DEFAULT_MODEL_ID}"}} 20',
                    f'vllm:prefix_cache_queries_total{{model_name="{DEFAULT_MODEL_ID}"}} 160',
                ]
            )
            (run_dir / FILE_METRICS_INITIAL_PROM).write_text(prom_init + "\n", encoding="utf-8")
            (run_dir / FILE_METRICS_FINAL_PROM).write_text(prom_final + "\n", encoding="utf-8")
            eng_samples = [
                {
                    "at": origin_ns + 500_000,
                    "values": {
                        "kv_cache_usage_perc": 0.96,
                        "num_requests_running": 2,
                        "num_requests_waiting": 0,
                        "num_preemptions_total": 1,
                        "generation_tokens_total": 2,
                        "prefix_cache_hits_total": 20,
                        "prefix_cache_queries_total": 160,
                    },
                },
                {
                    "at": end_ns - 500_000,
                    "values": {
                        "kv_cache_usage_perc": 0.10,
                        "num_requests_running": 0,
                        "num_requests_waiting": 0,
                        "num_preemptions_total": 3,
                        "generation_tokens_total": 9,
                        "prefix_cache_hits_total": 20,
                        "prefix_cache_queries_total": 160,
                    },
                },
            ]
            (run_dir / FILE_ENGINE_SAMPLES_JSONL).write_text(
                "\n".join(json.dumps(x) for x in eng_samples) + "\n", encoding="utf-8"
            )

            slo = evaluate_run(run_dir)
            audit = json.loads((run_dir / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertTrue(slo["audit_passed"])
            self.assertTrue(audit["audit_passed"])
            self.assertTrue(audit["four_way_id_match_http200"])
            self.assertTrue(audit["exact_worker_set_match"])
            self.assertTrue(audit["prometheus_counter_match"])
            self.assertEqual(audit["worker_anomalies"], [])
            self.assertEqual(audit["worker_scheduling_events"]["preempted_req_ids_reported"], 3)
            self.assertEqual(audit["worker_scheduling_events"]["resumed_req_ids_reported"], 3)
            self.assertEqual(audit["prompt_positions_minus_first_admission_local_compute"], 160)

            wf_out = render_benchmark_waveform(run_dir, window_s=0.005)
            self.assertTrue(Path(wf_out["canonical_html"]).is_file())

    def test_blocker1_warmup_and_nondriver_suppression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_file = Path(tmp) / FILE_VLLM_WORKER_JSONL
            worker = _DummyTraceWorker()
            worker.is_driver_worker = True

            non_driver = _DummyTraceWorker()
            non_driver.is_driver_worker = False

            warmup_sched = _make_sched_output(
                new_reqs=[_make_new_req("_v2_mixed_warmup_0", 32, num_computed_tokens=0)],
                scheduled_tokens={"_v2_mixed_warmup_0": 32},
            )
            real_sched = _make_sched_output(
                new_reqs=[_make_new_req("chatcmpl-real-00001111", 48, num_computed_tokens=16)],
                scheduled_tokens={"chatcmpl-real-00001111": 32},
            )

            def _fake_warmup(self_w):
                self_w.execute_model(warmup_sched)
                self_w.execute_model(warmup_sched)
                return "warmup_ok"

            with patch.dict(os.environ, {"AGENT_BATCH_TRACE": str(trace_file)}), patch.object(
                Worker, "execute_model", return_value=None
            ), patch.object(Worker, "compile_or_warm_up_model", new=_fake_warmup), patch.object(
                Worker, "determine_available_memory", return_value=123456
            ), patch.object(Worker, "extend_kv_cache", return_value=None):
                non_driver.execute_model(real_sched)
                self.assertFalse(trace_file.exists())

                self.assertEqual(worker.determine_available_memory(), 123456)
                self.assertEqual(worker.compile_or_warm_up_model(), "warmup_ok")
                worker.extend_kv_cache(256)
                self.assertTrue(trace_file.exists())
                self.assertEqual(trace_file.read_text(encoding="utf-8"), "")
                self.assertEqual(worker._trace_prompt_lengths, {})

                worker.execute_model(real_sched)
                worker._trace_stream.close()

            steps = [json.loads(x) for x in trace_file.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(steps), 1)
            self.assertEqual(steps[0]["step"], 1)
            self.assertEqual(list(steps[0]["tokens_by_request"]), ["chatcmpl-real-00001111"])

    def test_blocker2_deepseek_v41_swa_bounded_replay_accounting(self) -> None:
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            trace_file = Path(tmp) / FILE_VLLM_WORKER_JSONL
            worker = _DummyTraceWorker()
            fake_kv_cfg = SimpleNamespace(
                kv_cache_groups=[
                    SimpleNamespace(kv_cache_spec=SimpleNamespace(prefix_replay_tokens=0)),
                    SimpleNamespace(kv_cache_spec=SimpleNamespace(prefix_replay_tokens=512)),
                ]
            )
            with patch.dict(os.environ, {"AGENT_BATCH_TRACE": str(trace_file)}), patch.object(
                Worker, "initialize_from_config", return_value=None
            ), patch.object(Worker, "execute_model", return_value=None):
                worker.initialize_from_config(fake_kv_cfg)
                self.assertEqual(worker._trace_prefix_replay_tokens, 512)

                req_a = _make_new_req("req-a", 1000, num_computed_tokens=0)
                req_a.replay_start = 0
                req_b = _make_new_req("req-b", 1000, num_computed_tokens=0)
                req_b.replay_start = 0
                req_c = _make_new_req("req-c", 2000, num_computed_tokens=688)
                req_c.replay_start = 688
                req_d = _make_new_req("req-d", 2000, num_computed_tokens=1200)
                req_d.replay_start = 0

                worker.execute_model(
                    _make_sched_output(
                        new_reqs=[req_a, req_b, req_c, req_d],
                        scheduled_tokens={
                            "req-a": 1000,
                            "req-b": 1000,
                            "req-c": 1312,
                            "req-d": 800,
                        },
                    )
                )
                worker._trace_stream.close()

            step = json.loads(trace_file.read_text(encoding="utf-8").strip())
            self.assertEqual(step["new_requests"]["req-a"], {"prompt_length": 1000, "computed_before": 0})
            self.assertEqual(step["new_requests"]["req-b"], {"prompt_length": 1000, "computed_before": 0})
            self.assertEqual(step["new_requests"]["req-c"], {"prompt_length": 2000, "computed_before": 1200})
            self.assertEqual(step["prefill_by_request"]["req-c"], 1312)
            self.assertEqual(step["new_requests"]["req-d"], {"prompt_length": 2000, "computed_before": 1200})
            self.assertEqual(step["prefill_by_request"]["req-d"], 800)

    def test_blocker3_relocate_envs_split_mounts_and_large_file(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "relocate_envs_mod",
            Path(__file__).resolve().parents[1] / "scripts/relocate_envs.py",
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            envs_dir = base / "shm_mount/user1/agent_serving_rt/envs"
            bench_dir = base / "vartmp_mount/user1/agent_serving_rt/hot_bench"
            (envs_dir / "thunderagent/bin").mkdir(parents=True)
            (envs_dir / "thunderagent/bin/python").write_text("#!/bin/sh\n", encoding="utf-8")

            rewriter = mod.build_rewriter(envs_dir, bench_dir)
            sample = (
                "ENV=/dev/shm/old_u/agent_serving_rt/envs/thunderagent\n"
                "HOME=/var/tmp/old_u/agent_serving_rt/hot_bench/assets\n"
                "LEG=/root/phr/agent_serving_benchmark\n"
            )
            rewritten = rewriter(sample)
            self.assertIn(f"ENV={envs_dir}/thunderagent", rewritten)
            self.assertIn(f"HOME={bench_dir}/assets", rewritten)
            self.assertIn(f"LEG={bench_dir}/repos/agent_serving_benchmark", rewritten)

            big_script = envs_dir / "thunderagent/bin/big_entry"
            padding = "# " + ("x" * 310_000) + "\n"
            orig_content = (
                "#!/root/phr/thunderagent-env/.conda/envs/thunderagent/bin/python\n"
                + padding
                + "TAIL_MARKER = 1\n"
            )
            big_script.write_text(orig_content, encoding="utf-8")
            mod.relocate_all(envs_dir, bench_dir)
            updated = big_script.read_text(encoding="utf-8")
            self.assertTrue(updated.startswith(f"#!{envs_dir / 'thunderagent/bin/python'}\n"))
            self.assertTrue(updated.endswith("TAIL_MARKER = 1\n"))
            self.assertGreater(len(updated), 310_000)

    def test_warnings_manual_kv_gateway_n_guard_and_filtered_waveform(self) -> None:
        from fastapi.testclient import TestClient
        from bench.gateway.server import create_gateway_app
        from bench.harness.waveform_ext import build_priority_waveform_trace

        manual_log = "\n".join(
            [
                "INFO 12-03 22:00:01 [gpu_worker.py:708] Initial free memory 78.50 GiB, "
                "reserved 0.75 GiB memory for KV Cache as specified by kv_cache_memory_bytes config "
                "and skipped memory profiling.",
                "INFO 12-03 22:00:02 [kv_cache_utils.py:1169] GPU KV cache size: 32,736 tokens, "
                "Maximum concurrency for 16,384 tokens per request: 2.00x",
            ]
        )
        p_man = parse_vllm_kv_capacity(manual_log)
        self.assertEqual(p_man["kv_cache_mode"], "manual")
        self.assertAlmostEqual(p_man["kv_cache_gib"], 0.75)
        self.assertEqual(p_man["kv_cache_tokens"], 32736)

        from bench.contracts import HDR_TASK_ID, HDR_TASK_PRIORITY

        with tempfile.TemporaryDirectory() as tmp:
            app = create_gateway_app(vllm_base_url="http://127.0.0.1:59999", run_dir=Path(tmp))
            with TestClient(app) as client:
                resp_bad = client.post(
                    "/v1/chat/completions",
                    headers={HDR_TASK_ID: "seq_0001", HDR_TASK_PRIORITY: "urgent"},
                    json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "hi"}], "n": 2},
                )
                self.assertEqual(resp_bad.status_code, 400)
                self.assertIn("n=1", resp_bad.json()["error"])
                resp_bool = client.post(
                    "/v1/chat/completions",
                    headers={HDR_TASK_ID: "seq_0001", HDR_TASK_PRIORITY: "urgent"},
                    json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "hi"}], "n": True},
                )
                self.assertEqual(resp_bool.status_code, 400)
                self.assertIn("n=1", resp_bool.json()["error"])

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp)
            origin = 2_000_000_000_000
            end = origin + 35_000_000_000
            write_arrivals_csv(
                rdir / FILE_ARRIVALS_CSV,
                [
                    ArrivalRow(
                        seq_id=1,
                        run_task_id="seq_0001",
                        offset_s=0.0,
                        benchmark="hotpotqa",
                        case_id="case_1",
                        priority="urgent",
                        is_scored=1,
                        solo_agent_s=1.0,
                    )
                ],
            )
            atomic_write_json(rdir / FILE_RUN_CONFIG_JSON, {"scenario": "M4", "policy_spec": "noop"})
            atomic_write_json(rdir / FILE_RUN_START_JSON, {"monotonic_ns": origin, "wall_time_ns": 1700000000 * 10**9})
            atomic_write_json(rdir / FILE_RUN_END_JSON, {"monotonic_ns": end, "wall_time_ns": 1700000035 * 10**9})
            atomic_write_json(
                rdir / FILE_RUN_DEVICE_JSON,
                {
                    "model": DEFAULT_MODEL_ID,
                    "endpoint": "http://127.0.0.1:18110/v1",
                    "vllm_endpoint": "http://127.0.0.1:18120/v1",
                    "gpu_index": 0,
                    "gpu_uuid": "GPU-0000",
                    "gpu_name": "NVIDIA A800 80GB PCIe",
                    "hostname": "test-host",
                    "boot_id": "boot-0000",
                    "kv_cache_mode": "manual",
                    "kv_cache_gib": 0.75,
                    "kv_cache_tokens": 32736,
                },
            )
            tdir = rdir / "tasks/seq_0001"
            tdir.mkdir(parents=True)
            atomic_write_json(
                tdir / "online-result.json",
                {
                    "run_task_id": "seq_0001",
                    "benchmark": "hotpotqa",
                    "case_id": "case_1",
                    "priority": "urgent",
                    "status": "completed",
                    "online_start_ns": origin,
                    "agent_start_ns": origin,
                    "agent_end_ns": end,
                    "online_end_ns": end,
                    "requests": [
                        {
                            "request_id": "chatcmpl-owned",
                            "role": "agent",
                            "turn": 1,
                            "start_ns": origin + 1_000_000,
                            "end_ns": origin + 500_000_000,
                            "input_tokens": 32,
                            "output_tokens": 2,
                            "status": "completed",
                        }
                    ],
                    "tools": [],
                    "events": [],
                    "tools_complete": True,
                },
            )
            atomic_write_json(
                tdir / "grade-result.json",
                {
                    "run_task_id": "seq_0001",
                    "benchmark": "hotpotqa",
                    "case_id": "case_1",
                    "grade_status": "graded",
                    "score": 1.0,
                    "passed": True,
                    "grade_start_ns": end + 1000,
                    "grade_end_ns": end + 2000,
                    "details": {},
                },
            )
            worker_lines = [
                {
                    "step": 1,
                    "before_ns": origin + 2_000_000,
                    "at_ns": origin + 10_000_000,
                    "tokens_by_request": {"chatcmpl-owned-aaaaaaaa": 32},
                    "prefill_by_request": {"chatcmpl-owned-aaaaaaaa": 32},
                    "new_requests": {"chatcmpl-owned-aaaaaaaa": {"prompt_length": 32, "computed_before": 0}},
                    "resumed_request_ids": [],
                    "preempted_request_ids": [],
                },
                {
                    "step": 2,
                    "before_ns": origin + 40_000_000,
                    "at_ns": origin + 30_000_000,
                    "tokens_by_request": {"chatcmpl-stray-bbbbbbbb": 16},
                    "prefill_by_request": {"chatcmpl-stray-bbbbbbbb": 16},
                    "new_requests": {"chatcmpl-stray-bbbbbbbb": {"prompt_length": 16, "computed_before": 0}},
                    "resumed_request_ids": [],
                    "preempted_request_ids": [],
                },
            ]
            (rdir / FILE_VLLM_WORKER_JSONL).write_text(
                "\n".join(json.dumps(x) for x in worker_lines) + "\n", encoding="utf-8"
            )
            (rdir / FILE_ENGINE_SAMPLES_JSONL).write_text(
                "\n".join(
                    [
                        json.dumps({"at": origin + 2_000_000_000, "values": {"kv_cache_usage_perc": 0.96, "num_preemptions_total": 0, "num_requests_running": 1, "num_requests_waiting": 0}}),
                        json.dumps({"at": origin + 18_000_000_000, "values": {"kv_cache_usage_perc": 0.96, "num_preemptions_total": 0, "num_requests_running": 1, "num_requests_waiting": 0}}),
                        json.dumps({"at": origin + 30_000_000_000, "values": {"kv_cache_usage_perc": 0.15, "num_preemptions_total": 0, "num_requests_running": 0, "num_requests_waiting": 0}}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (rdir / FILE_METRICS_INITIAL_PROM).write_text(
                "\n".join(
                    [
                        f'vllm:num_preemptions_total{{model_name="{DEFAULT_MODEL_ID}"}} 0',
                        f'vllm:generation_tokens_total{{model_name="{DEFAULT_MODEL_ID}"}} 0',
                        f'vllm:prefix_cache_hits_total{{model_name="{DEFAULT_MODEL_ID}"}} 0',
                        f'vllm:prefix_cache_queries_total{{model_name="{DEFAULT_MODEL_ID}"}} 0',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (rdir / FILE_METRICS_FINAL_PROM).write_text(
                "\n".join(
                    [
                        f'vllm:num_preemptions_total{{model_name="{DEFAULT_MODEL_ID}"}} 2',
                        f'vllm:generation_tokens_total{{model_name="{DEFAULT_MODEL_ID}"}} 2',
                        f'vllm:prefix_cache_hits_total{{model_name="{DEFAULT_MODEL_ID}"}} 0',
                        f'vllm:prefix_cache_queries_total{{model_name="{DEFAULT_MODEL_ID}"}} 32',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            evaluate_run(rdir)
            audit_r = json.loads((rdir / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertTrue(any("before_ns" in a for a in audit_r["worker_anomalies"]))
            trace, _, _, _ = build_priority_waveform_trace(rdir, window_s=1.0)
            metric_ids = {m["id"] for m in trace["metrics"]}
            self.assertIn("kv_cache_usage_perc", metric_ids)
            wf_res = render_benchmark_waveform(rdir, window_s=1.0)
            html_txt = Path(wf_res["canonical_html"]).read_text(encoding="utf-8")
            self.assertIn("抢占 2 次", html_txt)
            self.assertIn("0.75 GiB / 32,736 tokens", html_txt)


if __name__ == "__main__":
    unittest.main()