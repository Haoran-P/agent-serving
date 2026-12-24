"""Checklist #4: Evaluator math, duplicate case_id, urgent failure semantics, and HTML waveform checks."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

from bench.contracts import (
    DEFAULT_KAPPA_THRESHOLDS,
    DEFAULT_MODEL_ID,
    FILE_ARRIVALS_CSV,
    FILE_DATA_AUDIT_JSON,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_GATEWAY_TASKS_JSONL,
    FILE_METRICS_FINAL_PROM,
    FILE_METRICS_INITIAL_PROM,
    FILE_OBSERVATIONS_JSON,
    FILE_RUN_CONFIG_JSON,
    FILE_RUN_END_JSON,
    FILE_RUN_START_JSON,
    FILE_SLO_REPORT_JSON,
    FILE_VLLM_HTTP_JSONL,
    FILE_VLLM_WORKER_JSONL,
    WAVEFORM_LEGACY_DIR,
    ArrivalRow,
    GradeResult,
    OnlineRunResult,
    RequestSpan,
    ToolSpan,
    atomic_write_json,
)
from bench.harness.evaluator import evaluate_run, nearest_rank_quantile
from bench.harness.scenario_builder import write_arrivals_csv
from bench.harness.waveform_ext import render_benchmark_waveform

SEC_NS = 1_000_000_000


def _write_prom(path: Path, prompt_toks: int, gen_toks: int, req_ok: int) -> None:
    lines = [
        f'vllm:num_requests_running{{model_name="{DEFAULT_MODEL_ID}"}} 0.0',
        f'vllm:num_requests_waiting{{model_name="{DEFAULT_MODEL_ID}"}} 0.0',
        f'vllm:kv_cache_usage_perc{{model_name="{DEFAULT_MODEL_ID}"}} 0.02',
        f'vllm:prefix_cache_hits_total{{model_name="{DEFAULT_MODEL_ID}"}} 0.0',
        f'vllm:prefix_cache_queries_total{{model_name="{DEFAULT_MODEL_ID}"}} {float(prompt_toks)}',
        f'vllm:num_preemptions_total{{model_name="{DEFAULT_MODEL_ID}"}} 0.0',
        f'vllm:prompt_tokens_total{{model_name="{DEFAULT_MODEL_ID}"}} {float(prompt_toks)}',
        f'vllm:prompt_tokens_by_source_total{{model_name="{DEFAULT_MODEL_ID}",source="local_compute"}} {float(prompt_toks)}',
        f'vllm:generation_tokens_total{{model_name="{DEFAULT_MODEL_ID}"}} {float(gen_toks)}',
        f'vllm:request_success_total{{model_name="{DEFAULT_MODEL_ID}"}} {float(req_ok)}',
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _populate_synthetic_run(
    run_dir: Path,
    task_specs: list[dict],
    *,
    origin_ns: int = 1_000_000_000_000,
) -> None:
    """Populate a complete 4-layer trace run directory from declarative task specifications."""
    run_dir.mkdir(parents=True, exist_ok=True)
    arrival_rows: list[ArrivalRow] = []
    dispatch_windows: list[dict] = []
    gw_tasks: list[dict] = []
    gw_reqs: list[dict] = []
    vllm_http: list[dict] = []
    worker_steps: list[dict] = []

    total_pt = 0
    total_ct = 0
    total_ok = 0
    step_no = 0
    order_no = 0

    for seq_id, spec in enumerate(task_specs, start=1):
        tid = spec.get("run_task_id", f"seq_{seq_id:04d}")
        offset_s = float(spec["offset_s"])
        bench = spec["benchmark"]
        case_id = spec["case_id"]
        priority = spec["priority"]
        is_scored = int(spec.get("is_scored", 1))
        solo_s = float(spec["solo_agent_s"])
        t_load_s = float(spec["t_load_s"])
        online_status = spec.get("online_status", "completed")
        passed = bool(spec["passed"])
        score = spec.get("score", 1.0 if passed else 0.0)
        grade_status = spec.get("grade_status", "graded" if online_status == "completed" else "ungraded")
        hold_ms = float(spec.get("hold_ms", 12.5))
        emit_http200 = bool(spec.get("emit_http200", online_status == "completed"))

        row = ArrivalRow(
            seq_id=seq_id,
            run_task_id=tid,
            offset_s=offset_s,
            benchmark=bench,
            case_id=case_id,
            priority=priority,
            is_scored=is_scored,
            solo_agent_s=solo_s,
            scenario_tag=spec.get("scenario_tag", "TEST"),
        )
        arrival_rows.append(row)

        planned_ns = origin_ns + round(offset_s * SEC_NS)
        target_load_ns = round(t_load_s * SEC_NS)
        default_lag_ns = 1_000_000 if target_load_ns > 10_000_000 else 50_000
        dispatch_lag_ns = int(spec.get("dispatch_lag_ns", default_lag_ns))
        submitted_ns = planned_ns + dispatch_lag_ns
        pre_online_ns = int(spec.get("pre_online_ns", 1_000_000 if target_load_ns > 10_000_000 else 50_000))
        online_start_ns = submitted_ns + pre_online_ns
        import_delay_ns = int(spec.get("import_delay_ns", 200_000))
        agent_start_ns = online_start_ns + import_delay_ns
        agent_span_ns = max(1_000_000, target_load_ns - (submitted_ns - planned_ns))
        agent_end_ns = agent_start_ns + agent_span_ns
        post_agent_ns = int(spec.get("post_agent_ns", 200_000))
        online_end_ns = agent_end_ns + post_agent_ns

        gw_tasks.append(
            {
                "event": "task_start",
                "run_task_id": tid,
                "priority": priority,
                "submitted_ns": submitted_ns,
                "gateway_registered_ns": submitted_ns + 10_000,
                "deadline_s": None,
                "benchmark": None,
                "state": "ARRIVED",
            }
        )

        req_spans: list[RequestSpan] = []
        tool_spans: list[ToolSpan] = []
        if emit_http200:
            order_no += 1
            step_no += 1
            rid = f"chatcmpl-syn-{seq_id:04d}"
            c_start = agent_start_ns + 100_000
            gw_arr = c_start + 50_000
            hold_ns = round(hold_ms * 1_000_000)
            gw_fwd = min(agent_end_ns - 600_000, gw_arr + hold_ns)
            gw_fwd = max(gw_arr, gw_fwd)
            actual_hold_ms = round((gw_fwd - gw_arr) / 1e6, 4)
            srv_arr = gw_fwd + 50_000
            w_at = max(srv_arr + 200_000, agent_end_ns - 300_000)
            w_before = w_at - 100_000
            srv_end = w_at + 20_000
            gw_end = srv_end + 20_000
            c_end = gw_end + 20_000
            tool_start = min(agent_end_ns - 10_000, c_end + 10_000)
            tool_end = max(tool_start + 1_000, agent_end_ns - 5_000)

            pt = 100 + seq_id * 5
            ct = 20 + seq_id
            total_pt += pt
            total_ct += ct
            total_ok += 1

            req_spans.append(
                RequestSpan(
                    request_id=rid,
                    role="agent",
                    turn=1,
                    start_ns=c_start,
                    end_ns=c_end,
                    input_tokens=pt,
                    output_tokens=ct,
                    first_token_ns=w_before + 10_000,
                    server_metrics={"queue_time_ms": 1.5, "time_to_first_token_ms": 4.0, "mean_itl_ms": 1.2},
                    status="completed",
                )
            )
            tool_spans.append(
                ToolSpan(
                    name="mock_tool",
                    role="agent",
                    start_ns=tool_start,
                    end_ns=tool_end,
                    blocking=True,
                    status="ok",
                )
            )
            gw_reqs.append(
                {
                    "run_task_id": tid,
                    "priority": priority,
                    "role": "agent",
                    "turn_index": 1,
                    "request_id": rid,
                    "streamed": True,
                    "http_status": 200,
                    "gateway_arrival_ns": gw_arr,
                    "gateway_forward_ns": gw_fwd,
                    "gateway_first_byte_ns": w_before + 5_000,
                    "gateway_end_ns": gw_end,
                    "gateway_hold_ms": actual_hold_ms,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "error": None,
                }
            )
            vllm_http.append(
                {
                    "order": order_no,
                    "server_arrival_ns": srv_arr,
                    "server_dispatch_ns": srv_arr + 5_000,
                    "server_end_ns": srv_end,
                    "gated": False,
                    "gate_timeout": False,
                    "http_status": 200,
                    "streamed": True,
                    "request_id": rid,
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                    "metrics": {"queue_time_ms": 1.5, "time_to_first_token_ms": 4.0, "mean_itl_ms": 1.2},
                    "first_stream_output_ns": w_before,
                }
            )
            internal_id = f"{rid}-deadbeef"
            worker_steps.append(
                {
                    "step": step_no,
                    "before_ns": w_before,
                    "at_ns": w_at,
                    "tokens_by_request": {internal_id: pt + ct},
                    "prefill_by_request": {internal_id: pt},
                    "new_requests": {internal_id: {"prompt_length": pt, "computed_before": 0}},
                    "resumed_request_ids": [],
                    "preempted_request_ids": [],
                }
            )

        gw_tasks.append(
            {
                "event": "task_end",
                "run_task_id": tid,
                "priority": priority,
                "finished_ns": online_end_ns + 10_000,
                "gateway_finished_ns": online_end_ns + 20_000,
                "status": online_status,
                "state": "FINISHED",
                "turn_count": len(req_spans),
                "total_prompt_tokens": sum(r.input_tokens for r in req_spans),
                "total_completion_tokens": sum(r.output_tokens for r in req_spans),
            }
        )

        tdir = run_dir / "tasks" / tid
        tdir.mkdir(parents=True, exist_ok=True)
        ores = OnlineRunResult(
            run_task_id=tid,
            benchmark=bench,
            case_id=case_id,
            priority=priority,
            status=online_status,
            online_start_ns=online_start_ns,
            agent_start_ns=agent_start_ns,
            agent_end_ns=agent_end_ns,
            online_end_ns=online_end_ns,
            requests=req_spans,
            tools=tool_spans,
            error=None if online_status == "completed" else f"Task ended with {online_status}",
        )
        atomic_write_json(tdir / "online-result.json", ores.to_dict())

        gres = GradeResult(
            run_task_id=tid,
            benchmark=bench,
            case_id=case_id,
            grade_status=grade_status,
            score=score,
            passed=passed,
            grade_start_ns=online_end_ns + SEC_NS,
            grade_end_ns=online_end_ns + SEC_NS + 1_000_000,
        )
        atomic_write_json(tdir / "grade-result.json", gres.to_dict())

        dispatch_windows.append(
            {
                "seq_id": seq_id,
                "run_task_id": tid,
                "benchmark": bench,
                "case_id": case_id,
                "priority": priority,
                "offset_s": offset_s,
                "planned_ns": planned_ns,
                "submitted_ns": submitted_ns,
                "dispatch_start_ns": submitted_ns,
                "online_start_ns": online_start_ns,
                "agent_start_ns": agent_start_ns,
                "agent_end_ns": agent_end_ns,
                "online_end_ns": online_end_ns,
                "dispatch_end_ns": online_end_ns + 50_000,
                "status": online_status,
                "error": ores.error,
            }
        )

    # Sort worker steps strictly by at_ns (single-GPU sequential BatchTraceWorker invariant)
    worker_steps.sort(key=lambda s: (s["at_ns"], s["before_ns"]))
    for idx, step in enumerate(worker_steps, start=1):
        step["step"] = idx

    write_arrivals_csv(run_dir / FILE_ARRIVALS_CSV, arrival_rows)
    atomic_write_json(
        run_dir / FILE_RUN_CONFIG_JSON,
        {"policy_spec": "noop", "scenario": "M3", "batch_mode": "urgent", "expose_benchmark_hint": False},
    )
    atomic_write_json(
        run_dir / FILE_RUN_START_JSON,
        {"monotonic_ns": origin_ns, "wall_time_ns": 1_795_000_000_000_000_000},
    )
    max_end = max(w["online_end_ns"] for w in dispatch_windows)
    atomic_write_json(
        run_dir / FILE_RUN_END_JSON,
        {"monotonic_ns": max_end + 500_000_000, "wall_time_ns": 1_795_000_100_000_000_000},
    )
    atomic_write_json(run_dir / "dispatch-windows.json", dispatch_windows)

    (run_dir / FILE_GATEWAY_TASKS_JSONL).write_text(
        "\n".join(json.dumps(r) for r in gw_tasks) + "\n", encoding="utf-8"
    )
    (run_dir / FILE_GATEWAY_REQUESTS_JSONL).write_text(
        "\n".join(json.dumps(r) for r in gw_reqs) + "\n", encoding="utf-8"
    )
    (run_dir / FILE_VLLM_HTTP_JSONL).write_text(
        "\n".join(json.dumps(r) for r in vllm_http) + "\n", encoding="utf-8"
    )
    (run_dir / FILE_VLLM_WORKER_JSONL).write_text(
        "\n".join(json.dumps(r) for r in worker_steps) + "\n", encoding="utf-8"
    )
    _write_prom(run_dir / FILE_METRICS_INITIAL_PROM, 0, 0, 0)
    _write_prom(run_dir / FILE_METRICS_FINAL_PROM, total_pt, total_ct, total_ok)


class TestEvaluatorMathAndWaveform(unittest.TestCase):
    """Tests duplicate case_id handling, urgent failure/timeout SLO math, and offline HTML waveform."""

    def test_nearest_rank_quantile_formula(self) -> None:
        self.assertIsNone(nearest_rank_quantile([], 0.5))
        vals = [10.0, 20.0, 30.0, 40.0, 50.0]
        self.assertEqual(nearest_rank_quantile(vals, 0.50), 30.0)
        self.assertEqual(nearest_rank_quantile(vals, 0.95), 50.0)
        self.assertEqual(nearest_rank_quantile(vals, 0.99), 50.0)
        vals20 = list(map(float, range(1, 21)))
        self.assertEqual(nearest_rank_quantile(vals20, 0.50), 10.0)
        self.assertEqual(nearest_rank_quantile(vals20, 0.95), 19.0)
        self.assertEqual(nearest_rank_quantile(vals20, 0.99), 20.0)

    def test_duplicate_case_id_no_primary_key_collision_in_audit_observations_and_waveform(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            # Same (benchmark='bfcl', case_id='irrelevance_135') repeated 3 times with distinct run_task_ids!
            specs = [
                {
                    "offset_s": 0.0,
                    "benchmark": "bfcl",
                    "case_id": "irrelevance_135",
                    "priority": "normal",
                    "solo_agent_s": 2.0,
                    "t_load_s": 2.4,
                    "passed": True,
                    "hold_ms": 0.5,
                },
                {
                    "offset_s": 3.0,
                    "benchmark": "bfcl",
                    "case_id": "irrelevance_135",
                    "priority": "urgent",
                    "solo_agent_s": 2.0,
                    "t_load_s": 3.6,
                    "passed": True,
                    "hold_ms": 55.0,
                },
                {
                    "offset_s": 7.0,
                    "benchmark": "bfcl",
                    "case_id": "irrelevance_135",
                    "priority": "urgent",
                    "solo_agent_s": 2.0,
                    "t_load_s": 5.0,
                    "passed": True,
                    "hold_ms": 30.0,
                },
            ]
            _populate_synthetic_run(run_dir, specs)

            slo = evaluate_run(run_dir)
            self.assertTrue(slo["audit_passed"])

            audit = json.loads((run_dir / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertTrue(audit["four_way_id_match_http200"])
            self.assertTrue(audit["exact_worker_set_match"])
            self.assertTrue(audit["prometheus_counter_match"])
            self.assertTrue(audit["privacy_boundary_verified"])
            self.assertEqual(audit["monotonic_chain_violations"], [])

            obs = json.loads((run_dir / FILE_OBSERVATIONS_JSON).read_text(encoding="utf-8"))
            task_ids = [t["task_id"] for t in obs["tasks"]]
            self.assertEqual(task_ids, ["seq_0001", "seq_0002", "seq_0003"])
            self.assertTrue(all(t["case_id"] == "irrelevance_135" for t in obs["tasks"]))

            # Render waveform and validate against legacy normalize_trace whitelist!
            outputs = render_benchmark_waveform(run_dir, window_s=1.0)
            self.assertTrue(outputs["canonical_html"].is_file())
            self.assertTrue(outputs["canonical_trace_json"].is_file())

            legacy_str = str(WAVEFORM_LEGACY_DIR)
            if legacy_str not in sys.path:
                sys.path.insert(0, legacy_str)
            import render_waveform  # type: ignore[import-not-found]

            raw_trace = render_waveform.strict_json(
                outputs["canonical_trace_json"].read_text(encoding="utf-8")
            )
            normalized = render_waveform.normalize_trace(raw_trace)
            self.assertEqual([t["id"] for t in normalized["tasks"]], ["seq_0001", "seq_0002", "seq_0003"])

            # Verify [URGENT] badge, gateway_queue spans, and zero external CDN links in HTML
            html = outputs["canonical_html"].read_text(encoding="utf-8")
            self.assertIn("[URGENT]", html)
            self.assertIn("[NORMAL]", html)
            self.assertIn('"category":"gateway_queue"', html)
            self.assertIn("中间层网关", html)
            self.assertIsNone(
                re.search(r'<(?:script|link|img)[^>]+(?:src|href)=["\']https?://', html, re.IGNORECASE),
                "HTML waveform is not self-contained offline; found external http(s) asset URL!",
            )

    def test_urgent_failed_error_timeout_count_as_unmet_in_denominator_without_polluting_slowdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            specs = [
                # 3 Passed scored Urgent tasks with exact slowdowns: 1.5x, 2.5x, 4.0x
                {
                    "offset_s": 0.0,
                    "benchmark": "bfcl",
                    "case_id": "u_pass_15",
                    "priority": "urgent",
                    "is_scored": 1,
                    "solo_agent_s": 10.0,
                    "t_load_s": 15.0,
                    "online_status": "completed",
                    "passed": True,
                    "score": 1.0,
                    "scenario_tag": "M3:U1",
                },
                {
                    "offset_s": 16.0,
                    "benchmark": "bfcl",
                    "case_id": "u_pass_25",
                    "priority": "urgent",
                    "is_scored": 1,
                    "solo_agent_s": 10.0,
                    "t_load_s": 25.0,
                    "online_status": "completed",
                    "passed": True,
                    "score": 1.0,
                    "scenario_tag": "M3:U2",
                },
                {
                    "offset_s": 42.0,
                    "benchmark": "swe",
                    "case_id": "u_pass_40",
                    "priority": "urgent",
                    "is_scored": 1,
                    "solo_agent_s": 10.0,
                    "t_load_s": 40.0,
                    "online_status": "completed",
                    "passed": True,
                    "score": 1.0,
                    "scenario_tag": "M3:U3",
                },
                # Urgent #4: completed online ULTRA-FAST (0.05s vs solo 100s -> raw ratio 0.0005!),
                # YET graded passed=False (score=0.0). MUST be unmet for ALL kappas & excluded from slowdown!
                {
                    "offset_s": 83.0,
                    "benchmark": "bfcl",
                    "case_id": "u_zero_score_fast",
                    "priority": "urgent",
                    "is_scored": 1,
                    "solo_agent_s": 100.0,
                    "t_load_s": 0.05,
                    "online_status": "completed",
                    "passed": False,
                    "score": 0.0,
                    "scenario_tag": "M3:U4",
                },
                # Urgent #5: online_status='error', ultra-fast (0.02s), even with a bogus passed=True in grade
                {
                    "offset_s": 84.0,
                    "benchmark": "tau",
                    "case_id": "u_online_err",
                    "priority": "urgent",
                    "is_scored": 1,
                    "solo_agent_s": 100.0,
                    "t_load_s": 0.02,
                    "online_status": "error",
                    "passed": True,  # evaluator must still force passed=False when online_status != 'completed'!
                    "score": None,
                    "emit_http200": False,
                },
                # Urgent #6: online_status='timeout', fast (0.10s)
                {
                    "offset_s": 85.0,
                    "benchmark": "sab",
                    "case_id": "u_timeout",
                    "priority": "urgent",
                    "is_scored": 1,
                    "solo_agent_s": 50.0,
                    "t_load_s": 0.10,
                    "online_status": "timeout",
                    "passed": False,
                    "score": None,
                    "emit_http200": False,
                },
                # Unscored warmup urgent task (is_scored=0): must NOT enter scored Urgent denominator!
                {
                    "offset_s": 86.0,
                    "benchmark": "bfcl",
                    "case_id": "u_warmup_unscored",
                    "priority": "urgent",
                    "is_scored": 0,
                    "solo_agent_s": 10.0,
                    "t_load_s": 10.0,
                    "online_status": "completed",
                    "passed": True,
                    "score": 1.0,
                },
                # 2 Scored Normal tasks (1 passed at 3.0x, 1 failed grade at 0.1x), ending at 120.0s (2.0 min window)
                {
                    "offset_s": 90.0,
                    "benchmark": "bfcl",
                    "case_id": "n_pass_30",
                    "priority": "normal",
                    "is_scored": 1,
                    "solo_agent_s": 5.0,
                    "t_load_s": 15.0,
                    "online_status": "completed",
                    "passed": True,
                    "score": 1.0,
                },
                {
                    "offset_s": 119.0,
                    "benchmark": "bfcl",
                    "case_id": "n_fail_grade",
                    "priority": "normal",
                    "is_scored": 1,
                    "solo_agent_s": 20.0,
                    "t_load_s": 1.0,  # ends at 120.0s -> serving_window_s == 120.0s == 2.0 min
                    "online_status": "completed",
                    "passed": False,
                    "score": 0.0,
                },
            ]
            _populate_synthetic_run(run_dir, specs)

            slo = evaluate_run(run_dir, kappa_thresholds=DEFAULT_KAPPA_THRESHOLDS)
            u = slo["urgent"]
            self.assertEqual(u["arrived_count"], 6)
            self.assertEqual(u["passed_count"], 3)
            self.assertEqual(u["failed_count"], 3)
            self.assertAlmostEqual(u["failure_rate"], 0.5, places=6)

            # Verify exact SLO attainment at every default kappa: (1.5, 2.0, 3.0, 5.0, 10.0)
            details_by_k = {item["kappa"]: item for item in u["slo_attainment_details"]}
            expected_met = {
                1.5: 1,   # only 1.5x
                2.0: 1,   # only 1.5x
                3.0: 2,   # 1.5x, 2.5x
                5.0: 3,   # 1.5x, 2.5x, 4.0x
                10.0: 3,  # still ONLY 3/6 — failed/error/timeout NEVER count as met!
            }
            for kappa, exp_cnt in expected_met.items():
                d = details_by_k[kappa]
                self.assertEqual(d["arrived_urgent_count"], 6)
                self.assertEqual(d["met_count"], exp_cnt, f"Wrong met_count at kappa={kappa}")
                self.assertEqual(d["unmet_count"], 6 - exp_cnt)
                self.assertAlmostEqual(d["attainment_rate"], round(exp_cnt / 6.0, 6), places=6)

            # Even at extreme kappa=1000.0, attainment must remain 3/6 = 0.5
            slo_extreme = evaluate_run(run_dir, kappa_thresholds=(1.0, 1000.0))
            ext_details = {d["kappa"]: d for d in slo_extreme["urgent"]["slo_attainment_details"]}
            self.assertEqual(ext_details[1.0]["met_count"], 0)
            self.assertEqual(ext_details[1000.0]["met_count"], 3)
            self.assertAlmostEqual(ext_details[1000.0]["attainment_rate"], 0.5, places=6)

            # Urgent slowdown quantiles must include ONLY the 3 passed tasks [1.5, 2.5, 4.0]
            u_sd = u["slowdown"]
            self.assertEqual(u_sd["count"], 3)
            self.assertAlmostEqual(u_sd["min"], 1.5, places=6)
            self.assertAlmostEqual(u_sd["p50"], 2.5, places=6)
            self.assertAlmostEqual(u_sd["p95"], 4.0, places=6)
            self.assertAlmostEqual(u_sd["p99"], 4.0, places=6)
            self.assertAlmostEqual(u_sd["max"], 4.0, places=6)
            self.assertAlmostEqual(u_sd["mean"], round((1.5 + 2.5 + 4.0) / 3.0, 6), places=6)

            # Normal goodput & slowdown: 1 passed normal out of 2 arrived over ~120s (~2.0 min) -> ~0.5 tasks/min
            n = slo["normal"]
            self.assertAlmostEqual(slo["serving_window_s"], 120.0, places=2)
            self.assertEqual(n["arrived_count"], 2)
            self.assertEqual(n["completed_count"], 2)
            self.assertEqual(n["passed_count"], 1)
            self.assertEqual(n["failed_count"], 1)
            self.assertAlmostEqual(n["goodput_tasks_per_min"], round(1.0 / slo["serving_window_min"], 6), places=6)
            self.assertAlmostEqual(n["goodput_tasks_per_min"], 0.5, places=4)
            self.assertAlmostEqual(n["completion_throughput_tasks_per_min"], 1.0, places=4)
            self.assertEqual(n["slowdown"]["count"], 1)
            self.assertAlmostEqual(n["slowdown"]["p50"], 3.0, places=6)

            # Also verify waveform renders cleanly even with failed/error/timeout tasks lacking HTTP calls!
            wf = render_benchmark_waveform(run_dir)
            self.assertTrue(wf["canonical_html"].is_file())
            self.assertTrue((run_dir / FILE_SLO_REPORT_JSON).is_file())
            self.assertTrue((run_dir / "SUMMARY.md").is_file())

    def test_evaluator_detects_privacy_violation_and_token_mismatch_in_tampered_traces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            _populate_synthetic_run(
                run_dir,
                [
                    {
                        "offset_s": 0.0,
                        "benchmark": "bfcl",
                        "case_id": "irrelevance_135",
                        "priority": "urgent",
                        "solo_agent_s": 2.0,
                        "t_load_s": 3.0,
                        "passed": True,
                    }
                ],
            )
            # Tamper gateway-tasks.jsonl with a leaked case_id and tamper client input_tokens
            gw_tasks_path = run_dir / FILE_GATEWAY_TASKS_JSONL
            tampered_line = json.dumps(
                {
                    "event": "task_start",
                    "run_task_id": "seq_0001",
                    "priority": "urgent",
                    "case_id": "irrelevance_135",
                }
            )
            gw_tasks_path.write_text(
                gw_tasks_path.read_text(encoding="utf-8") + tampered_line + "\n", encoding="utf-8"
            )
            ores_path = run_dir / "tasks/seq_0001/online-result.json"
            ores = json.loads(ores_path.read_text(encoding="utf-8"))
            ores["requests"][0]["input_tokens"] = 999999
            atomic_write_json(ores_path, ores)

            slo = evaluate_run(run_dir)
            self.assertFalse(slo["audit_passed"])
            audit = json.loads((run_dir / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertFalse(audit["privacy_boundary_verified"])
            self.assertGreater(len(audit["privacy_violations"]), 0)
            self.assertFalse(audit["token_usage_match_http200"])
            self.assertGreater(len(audit["token_mismatches"]), 0)

    def test_full_telemetry_service_metrics_and_nvml_join_waveform_path(self) -> None:
        """Exercises has_full_telemetry=True (service_metrics.build + NVML gpu-samples.jsonl join)."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            origin_ns = 2_000_000_000_000
            _populate_synthetic_run(
                run_dir,
                [
                    {
                        "offset_s": 0.0,
                        "benchmark": "swe",
                        "case_id": "django__django-11049",
                        "priority": "normal",
                        "solo_agent_s": 4.0,
                        "t_load_s": 4.0,
                        "passed": True,
                        "hold_ms": 5.0,
                    },
                    {
                        "offset_s": 1.0,
                        "benchmark": "bfcl",
                        "case_id": "multi_turn_base_108",
                        "priority": "urgent",
                        "solo_agent_s": 2.0,
                        "t_load_s": 2.5,
                        "passed": True,
                        "hold_ms": 48.0,
                    },
                ],
                origin_ns=origin_ns,
            )

            # Write run-device.json, engine-samples.jsonl, and gpu-samples.jsonl matching same host/GPU
            device_info = {
                "model": DEFAULT_MODEL_ID,
                "endpoint": "http://127.0.0.1:18110/v1",
                "vllm_endpoint": "http://127.0.0.1:18120/v1",
                "gpu_index": 0,
                "gpu_uuid": "GPU-00000000-1111-2222-3333-444444444444",
                "gpu_name": "NVIDIA A800-SXM4-80GB",
                "hostname": "verify-host",
                "boot_id": "boot-verify-1234",
            }
            atomic_write_json(run_dir / "run-device.json", device_info)

            # Monotonically increasing Prometheus engine samples inside [origin_ns, origin_ns + 4s]
            prom_final_vals = {
                "num_requests_running": 1.0,
                "num_requests_waiting": 0.0,
                "kv_cache_usage_perc": 0.05,
                "prefix_cache_hits_total": 0.0,
                "prefix_cache_queries_total": 215.0,
                "num_preemptions_total": 0.0,
                "prompt_tokens_total": 215.0,
                "generation_tokens_total": 43.0,
                "request_success_total": 2.0,
            }
            engine_samples = [
                {
                    "at": origin_ns + 500_000_000,
                    "values": {**prom_final_vals, "generation_tokens_total": 21.0, "prefix_cache_queries_total": 105.0},
                },
                {
                    "at": origin_ns + 2_500_000_000,
                    "values": prom_final_vals,
                },
            ]
            (run_dir / "engine-samples.jsonl").write_text(
                "\n".join(json.dumps(s) for s in engine_samples) + "\n", encoding="utf-8"
            )

            gpu_records = [
                {
                    "type": "header",
                    "hostname": "verify-host",
                    "boot_id": "boot-verify-1234",
                    "gpu_uuid": "GPU-00000000-1111-2222-3333-444444444444",
                    "gpu_name": "NVIDIA A800-SXM4-80GB",
                    "driver_version": "550.54",
                    "interval_ns": 500_000_000,
                    "clock": "CLOCK_MONOTONIC",
                    "metrics": [
                        {
                            "id": "memory_used_gib",
                            "label": "已用显存",
                            "unit": "GiB",
                            "source": "NVIDIA NVML",
                            "description": "GPU memory used.",
                        }
                    ],
                },
                {
                    "type": "sample",
                    "monotonic_ns": origin_ns + 1_000_000_000,
                    "values": {"memory_used_gib": 68.5},
                },
                {
                    "type": "sample",
                    "monotonic_ns": origin_ns + 3_000_000_000,
                    "values": {"memory_used_gib": 69.1},
                },
            ]
            (run_dir / "gpu-samples.jsonl").write_text(
                "\n".join(json.dumps(r) for r in gpu_records) + "\n", encoding="utf-8"
            )

            slo = evaluate_run(run_dir)
            self.assertTrue(slo["audit_passed"])
            outputs = render_benchmark_waveform(run_dir, window_s=1.0)

            legacy_str = str(WAVEFORM_LEGACY_DIR)
            if legacy_str not in sys.path:
                sys.path.insert(0, legacy_str)
            import render_waveform  # type: ignore[import-not-found]

            trace = render_waveform.strict_json(outputs["canonical_trace_json"].read_text(encoding="utf-8"))
            render_waveform.normalize_trace(trace)
            metric_ids = {m["id"] for m in trace["metrics"]}
            self.assertIn("kv_cache_usage_perc", metric_ids)
            self.assertIn("memory_used_gib", metric_ids)
            self.assertIn("worker_request_width", metric_ids)

    def test_gateway_unmatched_request_recovery_when_client_crashes_mid_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            _populate_synthetic_run(
                run_dir,
                [
                    {
                        "offset_s": 0.0,
                        "benchmark": "bfcl",
                        "case_id": "irrelevance_135",
                        "priority": "urgent",
                        "solo_agent_s": 2.0,
                        "t_load_s": 3.0,
                        "online_status": "error",
                        "passed": False,
                        "emit_http200": False,
                    }
                ],
            )
            # Inject an aborted gateway-requests.jsonl record missing from client's online-result.json
            ores = json.loads((run_dir / "tasks/seq_0001/online-result.json").read_text(encoding="utf-8"))
            gw_aborted = {
                "run_task_id": "seq_0001",
                "priority": "urgent",
                "role": "agent",
                "turn_index": 1,
                "request_id": "chatcmpl-aborted-1",
                "streamed": True,
                "http_status": 200,
                "gateway_arrival_ns": ores["online_start_ns"] + 100_000,
                "gateway_forward_ns": ores["online_start_ns"] + 500_000,
                "gateway_first_byte_ns": ores["online_start_ns"] + 600_000,
                "gateway_end_ns": ores["online_end_ns"] - 100_000,
                "gateway_hold_ms": 0.4,
                "prompt_tokens": 50,
                "completion_tokens": 3,
                "error": "stream_aborted",
            }
            (run_dir / FILE_GATEWAY_REQUESTS_JSONL).write_text(json.dumps(gw_aborted) + "\n", encoding="utf-8")

            slo = evaluate_run(run_dir)
            self.assertFalse(slo["audit_passed"])
            audit = json.loads((run_dir / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertEqual(len(audit["incomplete_or_failed_requests"]), 1)
            self.assertEqual(audit["incomplete_or_failed_requests"][0]["client_status"], "missing_on_client")

            obs = json.loads((run_dir / FILE_OBSERVATIONS_JSON).read_text(encoding="utf-8"))
            self.assertEqual(len(obs["requests"]), 1)
            self.assertEqual(obs["requests"][0]["request_id"], "chatcmpl-aborted-1")
            wf = render_benchmark_waveform(run_dir)
            self.assertTrue(wf["canonical_html"].is_file())

    def test_zero_load_slowdown_excludes_local_python_import_delay_and_records_wall_online_s(self) -> None:
        """5.0s local Python import prior to agent_start_ns yields slowdown == 1.0x while wall_online_s >= 6.0s."""
        import csv

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            _populate_synthetic_run(
                run_dir,
                [
                    {
                        "offset_s": 0.0,
                        "benchmark": "bfcl",
                        "case_id": "irrelevance_135",
                        "priority": "urgent",
                        "is_scored": 1,
                        "solo_agent_s": 1.0,
                        "t_load_s": 1.0,
                        "dispatch_lag_ns": 0,
                        "pre_online_ns": 0,
                        "import_delay_ns": 5 * SEC_NS,  # 5.0s local bfcl_eval import before agent_start_ns
                        "post_agent_ns": 100_000,
                        "passed": True,
                        "score": 1.0,
                        "scenario_tag": "M3:U1",
                    }
                ],
            )
            slo = evaluate_run(run_dir)
            self.assertTrue(slo["audit_passed"])

            task_row = slo["tasks"][0]
            self.assertEqual(task_row["t_load_s"], 1.0)
            self.assertEqual(task_row["slowdown"], 1.0)
            self.assertGreaterEqual(task_row["wall_online_s"], 6.0)
            self.assertEqual(slo["urgent"]["slowdown"]["p50"], 1.0)
            self.assertGreaterEqual(slo["urgent"]["wall_online_s"]["p50"], 6.0)

            obs = json.loads((run_dir / FILE_OBSERVATIONS_JSON).read_text(encoding="utf-8"))
            self.assertEqual(obs["tasks"][0]["t_load_s"], 1.0)
            self.assertEqual(obs["tasks"][0]["slowdown"], 1.0)
            self.assertGreaterEqual(obs["tasks"][0]["wall_online_s"], 6.0)

            with (run_dir / "benchmark-tasks.csv").open(encoding="utf-8", newline="") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 1)
            self.assertEqual(float(csv_rows[0]["t_load_s"]), 1.0)
            self.assertEqual(float(csv_rows[0]["slowdown"]), 1.0)
            self.assertGreaterEqual(float(csv_rows[0]["wall_online_s"]), 6.0)

    def test_waveform_preserves_vllm_engine_series_when_gpu_samples_miss_short_window(self) -> None:
        """When gpu-samples.jsonl has 0 samples inside [origin, end], vLLM Prometheus & worker curves remain intact."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            origin_ns = 3_000_000_000_000
            _populate_synthetic_run(
                run_dir,
                [
                    {
                        "offset_s": 0.0,
                        "benchmark": "bfcl",
                        "case_id": "irrelevance_135",
                        "priority": "urgent",
                        "solo_agent_s": 0.5,
                        "t_load_s": 0.5,
                        "passed": True,
                    }
                ],
                origin_ns=origin_ns,
            )
            device_info = {
                "model": DEFAULT_MODEL_ID,
                "endpoint": "http://127.0.0.1:18110/v1",
                "vllm_endpoint": "http://127.0.0.1:18120/v1",
                "gpu_index": 0,
                "gpu_uuid": "GPU-00000000-1111-2222-3333-444444444444",
                "gpu_name": "NVIDIA A800-SXM4-80GB",
                "hostname": "verify-host",
                "boot_id": "boot-verify-1234",
            }
            atomic_write_json(run_dir / "run-device.json", device_info)

            prom_vals = {
                "num_requests_running": 1.0,
                "num_requests_waiting": 0.0,
                "kv_cache_usage_perc": 0.04,
                "prefix_cache_hits_total": 0.0,
                "prefix_cache_queries_total": 105.0,
                "num_preemptions_total": 0.0,
                "prompt_tokens_total": 105.0,
                "generation_tokens_total": 21.0,
                "request_success_total": 1.0,
            }
            (run_dir / "engine-samples.jsonl").write_text(
                json.dumps({"at": origin_ns + 200_000_000, "values": prom_vals}) + "\n",
                encoding="utf-8",
            )
            # NVML gpu-samples.jsonl exists, but its 1Hz samples lie strictly BEFORE and AFTER the 0.5s window!
            gpu_records = [
                {
                    "type": "header",
                    "hostname": "verify-host",
                    "boot_id": "boot-verify-1234",
                    "gpu_uuid": "GPU-00000000-1111-2222-3333-444444444444",
                    "gpu_name": "NVIDIA A800-SXM4-80GB",
                    "driver_version": "550.54",
                    "interval_ns": 1_000_000_000,
                    "clock": "CLOCK_MONOTONIC",
                    "metrics": [
                        {
                            "id": "memory_used_gib",
                            "label": "已用显存",
                            "unit": "GiB",
                            "source": "NVIDIA NVML",
                            "description": "GPU memory used.",
                        }
                    ],
                },
                {
                    "type": "sample",
                    "monotonic_ns": origin_ns - 200_000_000,
                    "values": {"memory_used_gib": 68.5},
                },
                {
                    "type": "sample",
                    "monotonic_ns": origin_ns + 2_000_000_000,
                    "values": {"memory_used_gib": 68.7},
                },
            ]
            (run_dir / "gpu-samples.jsonl").write_text(
                "\n".join(json.dumps(r) for r in gpu_records) + "\n",
                encoding="utf-8",
            )

            slo = evaluate_run(run_dir)
            self.assertTrue(slo["audit_passed"])
            outputs = render_benchmark_waveform(run_dir, window_s=0.25)
            trace = json.loads(outputs["canonical_trace_json"].read_text(encoding="utf-8"))
            metric_ids = {m["id"] for m in trace["metrics"]}
            self.assertIn("kv_cache_usage_perc", metric_ids)
            self.assertIn("num_requests_running", metric_ids)
            self.assertIn("worker_request_width", metric_ids)
            self.assertIn("generated", metric_ids)
            self.assertNotIn("memory_used_gib", metric_ids)

    def test_m1_pdi_shock_causal_waveform_series_and_zones(self) -> None:
        """M1 scenario with low KV (<58%) activates `pdi_shock` causal mode, duty/speed curves, and shock zone."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            origin_ns = 4_000_000_000_000
            _populate_synthetic_run(
                run_dir,
                [
                    {
                        "offset_s": 0.0,
                        "benchmark": "bfcl",
                        "case_id": "irrelevance_135",
                        "priority": "normal",
                        "solo_agent_s": 10.0,
                        "t_load_s": 20.0,
                        "passed": True,
                    },
                    {
                        "offset_s": 25.0,
                        "benchmark": "bfcl",
                        "case_id": "multi_turn_long_context_1",
                        "priority": "urgent",
                        "solo_agent_s": 5.0,
                        "t_load_s": 22.0,
                        "passed": True,
                        "scenario_tag": "M1:prefill_shock",
                    },
                ],
                origin_ns=origin_ns,
            )
            atomic_write_json(run_dir / "run-config.json", {"scenario": "M1", "policy_spec": "noop"})
            slo = evaluate_run(run_dir)
            self.assertTrue(slo["audit_passed"])

            # Write dense worker steps across [0s, 45s] with a heavy prefill surge in [25s, 45s]
            extra_steps = []
            cur_ns = origin_ns + 5_000_000_000
            step_id = 1
            while cur_ns < origin_ns + 46_000_000_000:
                in_shock = cur_ns >= origin_ns + 25_000_000_000
                dt_ns = 150_000_000 if in_shock else 20_000_000
                p_tok = 1024 if in_shock else 0
                rid = "chatcmpl-0002-1" if in_shock else "chatcmpl-0001-1"
                extra_steps.append(
                    {
                        "step": step_id,
                        "before_ns": cur_ns - dt_ns,
                        "at_ns": cur_ns,
                        "tokens_by_request": {rid: p_tok + 1},
                        "prefill_by_request": {rid: p_tok},
                    }
                )
                step_id += 1
                cur_ns += dt_ns
            (run_dir / "gpu-worker-steps.jsonl").write_text(
                "\n".join(json.dumps(st) for st in extra_steps) + "\n", encoding="utf-8"
            )

            outputs = render_benchmark_waveform(run_dir, window_s=1.0)
            trace = json.loads(outputs["canonical_trace_json"].read_text(encoding="utf-8"))
            cv = trace["metadata"]["causal_view"]
            self.assertEqual(cv["mode"], "pdi_shock")
            self.assertIn("causal_prefill_duty_pct", cv["default_visible_ids"])
            self.assertIn("causal_per_req_decode_tps", cv["default_visible_ids"])
            self.assertGreaterEqual(len(cv["zones"]), 1)
            self.assertEqual(cv["zones"][0]["kind"], "prefill_shock")


if __name__ == "__main__":
    unittest.main()
