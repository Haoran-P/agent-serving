"""Regression suite for P0/NF audit hardening, trajectory packaging, waveform telemetry, and script guards."""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from bench.contracts import (
    DEFAULT_MODEL_ID,
    FILE_ARRIVALS_CSV,
    FILE_DATA_AUDIT_JSON,
    FILE_ENGINE_SAMPLES_JSONL,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_GATEWAY_TASKS_JSONL,
    FILE_METRICS_FINAL_PROM,
    FILE_METRICS_INITIAL_PROM,
    FILE_OBSERVATIONS_JSON,
    FILE_RUN_CONFIG_JSON,
    FILE_RUN_DEVICE_JSON,
    FILE_RUN_END_JSON,
    FILE_RUN_START_JSON,
    FILE_SLO_REPORT_JSON,
    FILE_VLLM_HTTP_JSONL,
    FILE_VLLM_WORKER_JSONL,
    ArrivalRow,
    GradeResult,
    OnlineRunResult,
    RequestSpan,
    atomic_write_json,
)
from bench.harness.evaluator import evaluate_run
from bench.harness.scenario_builder import write_arrivals_csv
from bench.harness.waveform_ext import _ensure_legacy_waveform_imports, _inject_causal_metrics_and_zones
from bench.replay.orchestrator import execute_multi_engine_replay_run, validate_replay_audits
from bench.replay.scenario_v2 import (
    _StrictUniqueDualTierDeck,
    build_disjoint_subpools,
    build_v2_replay_arrivals,
    load_trajectory_catalog,
)
from bench.replay.trajectory_loader import (
    audit_single_task_traces,
    package_and_save_task_trajectory,
    unpack_trajectories_to_replay_bundle,
    zstd_decompress_bytes,
)

SEC_NS = 1_000_000_000
REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_prom(path: Path, pt: int, ct: int, ok: int, *, local_pt: int | None = None, engine: str = "vllm") -> None:
    lpt = pt if local_pt is None else local_pt
    if engine == "vllm":
        lines = [
            f'vllm:num_requests_running{{model_name="{DEFAULT_MODEL_ID}"}} 0.0',
            f'vllm:num_requests_waiting{{model_name="{DEFAULT_MODEL_ID}"}} 0.0',
            f'vllm:kv_cache_usage_perc{{model_name="{DEFAULT_MODEL_ID}"}} 0.05',
            f'vllm:prefix_cache_hits_total{{model_name="{DEFAULT_MODEL_ID}"}} 0.0',
            f'vllm:prefix_cache_queries_total{{model_name="{DEFAULT_MODEL_ID}"}} {float(pt)}',
            f'vllm:num_preemptions_total{{model_name="{DEFAULT_MODEL_ID}"}} 0.0',
            f'vllm:prompt_tokens_total{{model_name="{DEFAULT_MODEL_ID}"}} {float(pt)}',
            f'vllm:prompt_tokens_by_source_total{{model_name="{DEFAULT_MODEL_ID}",source="local_compute"}} {float(lpt)}',
            f'vllm:generation_tokens_total{{model_name="{DEFAULT_MODEL_ID}"}} {float(ct)}',
            f'vllm:request_success_total{{model_name="{DEFAULT_MODEL_ID}"}} {float(ok)}',
        ]
    else:
        lines = [f'{engine}:token_usage{{model_name="m"}} 0.0']
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_clean_run(
    root: Path,
    *,
    engine: str = "vllm",
    capabilities: dict | None = None,
    include_prom: bool = True,
    include_worker: bool = True,
    solo_s: float = 1.0,
    t_load_ns: int = SEC_NS,
    gw_reg_ns: int | None = None,
    gw_adm_ns: int | None = None,
    server_metrics: dict | None = None,
) -> int:
    t0 = 10_000_000_000_000
    rid = "chatcmpl-clean-0001"
    write_arrivals_csv(
        root / FILE_ARRIVALS_CSV,
        [
            ArrivalRow(
                seq_id=1,
                run_task_id="seq_0001",
                offset_s=0.0,
                benchmark="bfcl",
                case_id="case_alpha",
                priority="urgent",
                is_scored=1,
                solo_agent_s=solo_s,
                scenario_tag="M0:U1",
            )
        ],
    )
    planned_ns = t0
    submitted_ns = t0 + 1_000_000
    online_start_ns = submitted_ns + 1_000_000
    if gw_adm_ns is not None:
        online_start_ns = max(online_start_ns, gw_adm_ns + 1_000_000)
    agent_start_ns = online_start_ns + 1_000_000
    agent_end_ns = agent_start_ns + (t_load_ns - 1_000_000)
    online_end_ns = agent_end_ns + 1_000_000

    c_start = agent_start_ns + 10_000_000
    gw_arr = c_start + 1_000_000
    gw_fwd = gw_arr + 1_000_000
    srv_arr = gw_fwd + 1_000_000
    w_before = srv_arr + 1_000_000
    w_at = w_before + 5_000_000
    srv_end = w_at + 1_000_000
    gw_end = srv_end + 1_000_000
    c_end = gw_end + 1_000_000

    atomic_write_json(root / FILE_RUN_START_JSON, {"monotonic_ns": t0, "wall_time_ns": 1_800_000_000_000_000_000})
    atomic_write_json(root / FILE_RUN_END_JSON, {"monotonic_ns": online_end_ns + 10_000_000})
    atomic_write_json(root / FILE_RUN_CONFIG_JSON, {"engine": engine, "policy_spec": "noop"})
    dev_doc: dict = {"engine": engine, "model": DEFAULT_MODEL_ID}
    if capabilities is not None:
        dev_doc["capabilities"] = capabilities
    atomic_write_json(root / FILE_RUN_DEVICE_JSON, dev_doc)
    atomic_write_json(
        root / "dispatch-windows.json",
        [
            {
                "run_task_id": "seq_0001",
                "planned_ns": planned_ns,
                "submitted_ns": submitted_ns,
                "online_start_ns": online_start_ns,
                "agent_start_ns": agent_start_ns,
                "agent_end_ns": agent_end_ns,
                "online_end_ns": online_end_ns,
                "status": "completed",
            }
        ],
    )
    tdir = root / "tasks" / "seq_0001"
    tdir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        tdir / "online-result.json",
        OnlineRunResult(
            run_task_id="seq_0001",
            benchmark="bfcl",
            case_id="case_alpha",
            priority="urgent",
            status="completed",
            online_start_ns=online_start_ns,
            agent_start_ns=agent_start_ns,
            agent_end_ns=agent_end_ns,
            online_end_ns=online_end_ns,
            requests=[
                RequestSpan(
                    request_id=rid,
                    role="agent",
                    turn=1,
                    start_ns=c_start,
                    end_ns=c_end,
                    input_tokens=40,
                    output_tokens=10,
                    first_token_ns=w_before,
                    server_metrics=server_metrics,
                    status="completed",
                )
            ],
        ).to_dict(),
    )
    atomic_write_json(
        tdir / "grade-result.json",
        GradeResult(
            run_task_id="seq_0001",
            benchmark="bfcl",
            case_id="case_alpha",
            grade_status="graded",
            score=1.0,
            passed=True,
            grade_start_ns=online_end_ns + 1000,
            grade_end_ns=online_end_ns + 2000,
        ).to_dict(),
    )
    ts_row: dict = {
        "event": "task_start",
        "run_task_id": "seq_0001",
        "priority": "urgent",
        "submitted_ns": submitted_ns,
        "gateway_registered_ns": submitted_ns + 10_000 if gw_reg_ns is None else gw_reg_ns,
        "benchmark": None,
    }
    if gw_adm_ns is not None:
        ts_row["gateway_admitted_ns"] = gw_adm_ns
    (root / FILE_GATEWAY_TASKS_JSONL).write_text(json.dumps(ts_row) + "\n", encoding="utf-8")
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
                "gateway_arrival_ns": gw_arr,
                "gateway_forward_ns": gw_fwd,
                "gateway_first_byte_ns": w_before,
                "gateway_end_ns": gw_end,
                "gateway_hold_ms": 1.0,
                "prompt_tokens": 40,
                "completion_tokens": 10,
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
                "request_id": rid,
                "http_status": 200,
                "streamed": True,
                "server_arrival_ns": srv_arr,
                "server_end_ns": srv_end,
                "usage": {"prompt_tokens": 40, "completion_tokens": 10},
                "metrics": server_metrics if server_metrics is not None else {"time_to_first_token_ms": 2.0, "mean_itl_ms": 0.5},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    if include_worker:
        (root / FILE_VLLM_WORKER_JSONL).write_text(
            json.dumps(
                {
                    "step": 1,
                    "before_ns": w_before,
                    "at_ns": w_at,
                    "tokens_by_request": {f"{rid}-deadbeef": 50},
                    "prefill_by_request": {f"{rid}-deadbeef": 40},
                    "new_requests": {f"{rid}-deadbeef": {"prompt_length": 40, "computed_before": 0}},
                    "resumed_request_ids": [],
                    "preempted_request_ids": [],
                }
            )
            + "\n",
            encoding="utf-8",
        )
    else:
        (root / FILE_VLLM_WORKER_JSONL).write_text("", encoding="utf-8")
    if include_prom:
        _write_prom(root / FILE_METRICS_INITIAL_PROM, 0, 0, 0, engine=engine)
        _write_prom(root / FILE_METRICS_FINAL_PROM, 40, 10, 1, engine=engine)
    return t0


def _sample_data_audit(**overrides):
    doc = {
        "audit_passed": True,
        "engine": "vllm",
        "audit_mode": "4-way",
        "privacy_boundary_verified": True,
        "three_way_id_match_http200": True,
        "four_way_id_match_http200": True,
        "token_usage_match_http200": True,
        "requests_vllm_http200": 4,
        "worker_steps": 12,
    }
    doc.update(overrides)
    return doc


class TestEvaluatorFaultInjection(unittest.TestCase):
    def test_tc_fi_01_all_missing_and_all_empty(self) -> None:
        # all_missing: online-result.json and traces absent -> FAIL
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t0 = _make_clean_run(root)
            (root / "tasks/seq_0001/online-result.json").unlink()
            for fn in (FILE_GATEWAY_REQUESTS_JSONL, FILE_VLLM_HTTP_JSONL, FILE_VLLM_WORKER_JSONL):
                (root / fn).write_text("", encoding="utf-8")
            _write_prom(root / FILE_METRICS_FINAL_PROM, 0, 0, 0)
            slo = evaluate_run(root)
            audit = json.loads((root / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertFalse(slo["audit_passed"])
            self.assertEqual(audit["missing_online_result_tasks"], ["seq_0001"])
            self.assertFalse(audit["non_empty_requests_ok"])

        # all_empty: present online-result.json with 0 requests -> FAIL unless allow_empty_requests=True
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_run(root)
            ores_p = root / "tasks/seq_0001/online-result.json"
            ores = json.loads(ores_p.read_text(encoding="utf-8"))
            ores["requests"] = []
            atomic_write_json(ores_p, ores)
            for fn in (FILE_GATEWAY_REQUESTS_JSONL, FILE_VLLM_HTTP_JSONL, FILE_VLLM_WORKER_JSONL):
                (root / fn).write_text("", encoding="utf-8")
            _write_prom(root / FILE_METRICS_FINAL_PROM, 0, 0, 0)
            self.assertFalse(evaluate_run(root)["audit_passed"])
            self.assertTrue(evaluate_run(root, allow_empty_requests=True)["audit_passed"])

    def test_tc_fi_01_non_vllm_empty_worker_no_silent_downgrade(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_run(
                root,
                engine="sglang",
                capabilities={"has_worker_steps": True, "has_exact_prom_counters": False},
                include_worker=False,
                include_prom=False,
            )
            slo = evaluate_run(root)
            audit = json.loads((root / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertFalse(slo["audit_passed"])
            self.assertEqual(audit["audit_mode"], "4-way")
            self.assertFalse(audit["four_way_id_match_http200"])

    def test_tc_fi_01_wrong_completed_client_id_vs_incomplete_backfill(self) -> None:
        # Completed client request with wrong non-empty ID must FAIL (never silently overwritten)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_run(root)
            ores_p = root / "tasks/seq_0001/online-result.json"
            ores = json.loads(ores_p.read_text(encoding="utf-8"))
            ores["requests"][0]["request_id"] = "WRONG-CLIENT-ID"
            atomic_write_json(ores_p, ores)
            slo = evaluate_run(root)
            audit = json.loads((root / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertFalse(slo["audit_passed"])
            self.assertEqual(audit["id_backfilled_request_count"], 0)
            self.assertGreater(len(audit["client_id_mismatches"]), 0)

        # Empty client request_id is backfilled and recorded in audit_report
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_run(root)
            ores_p = root / "tasks/seq_0001/online-result.json"
            ores = json.loads(ores_p.read_text(encoding="utf-8"))
            ores["requests"][0]["request_id"] = ""
            atomic_write_json(ores_p, ores)
            slo = evaluate_run(root)
            audit = json.loads((root / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertTrue(slo["audit_passed"])
            self.assertEqual(audit["id_backfilled_request_count"], 1)
            self.assertEqual(audit["id_backfilled_requests"][0]["adopted_gateway_request_id"], "chatcmpl-clean-0001")

    def test_tc_fi_01_cross_layer_timestamp_reversals_and_missing_prom(self) -> None:
        # 1) server_arrival_ns < gateway_forward_ns
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_run(root)
            hp = root / FILE_VLLM_HTTP_JSONL
            h = json.loads(hp.read_text(encoding="utf-8"))
            h["server_arrival_ns"] -= 5_000_000
            hp.write_text(json.dumps(h) + "\n", encoding="utf-8")
            self.assertFalse(evaluate_run(root)["audit_passed"])
            audit = json.loads((root / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertTrue(any("server_arrival_ns" in v for v in audit["monotonic_chain_violations"]))

        # 2) server_end_ns < server_arrival_ns even when gateway_forward_ns is None
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_run(root)
            gp = root / FILE_GATEWAY_REQUESTS_JSONL
            g = json.loads(gp.read_text(encoding="utf-8"))
            g["gateway_forward_ns"] = None
            gp.write_text(json.dumps(g) + "\n", encoding="utf-8")
            hp = root / FILE_VLLM_HTTP_JSONL
            h = json.loads(hp.read_text(encoding="utf-8"))
            h["server_end_ns"] = h["server_arrival_ns"] - 10
            hp.write_text(json.dumps(h) + "\n", encoding="utf-8")
            self.assertFalse(evaluate_run(root)["audit_passed"])
            audit = json.loads((root / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertTrue(any("server_end_ns" in v for v in audit["monotonic_chain_violations"]))

        # 3) client_end_ns < client_start_ns recorded BEFORE clamping
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_run(root)
            op = root / "tasks/seq_0001/online-result.json"
            o = json.loads(op.read_text(encoding="utf-8"))
            o["requests"][0]["end_ns"] = o["requests"][0]["start_ns"] - 100
            atomic_write_json(op, o)
            self.assertFalse(evaluate_run(root)["audit_passed"])
            audit = json.loads((root / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertTrue(any("client_end_ns" in v for v in audit["monotonic_chain_violations"]))

        # 3b) Streaming teardown tolerance: default 0 rejects -1 ns; explicit tolerance applies only to the 2 streamed teardown edges
        for edge in ("gw_lt_srv", "cli_lt_gw"):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_run(root)
                gp = root / FILE_GATEWAY_REQUESTS_JSONL
                hp = root / FILE_VLLM_HTTP_JSONL
                op = root / "tasks/seq_0001/online-result.json"
                g = json.loads(gp.read_text(encoding="utf-8"))
                h = json.loads(hp.read_text(encoding="utf-8"))
                o = json.loads(op.read_text(encoding="utf-8"))
                if edge == "gw_lt_srv":
                    g["gateway_end_ns"] = h["server_end_ns"] - 1
                    gp.write_text(json.dumps(g) + "\n", encoding="utf-8")
                else:
                    o["requests"][0]["end_ns"] = g["gateway_end_ns"] - 1
                    atomic_write_json(op, o)
                self.assertFalse(evaluate_run(root)["audit_passed"], f"0 ns default must fail {edge}")
                self.assertTrue(evaluate_run(root, streaming_teardown_tolerance_ns=25_000_000)["audit_passed"], f"tol must pass {edge}")
                # Exceeding tolerance still fails
                if edge == "gw_lt_srv":
                    g["gateway_end_ns"] = h["server_end_ns"] - 26_000_000
                    gp.write_text(json.dumps(g) + "\n", encoding="utf-8")
                else:
                    o["requests"][0]["end_ns"] = g["gateway_end_ns"] - 26_000_000
                    atomic_write_json(op, o)
                self.assertFalse(evaluate_run(root, streaming_teardown_tolerance_ns=25_000_000)["audit_passed"])
                # Non-streamed still fails even within tolerance
                if edge == "gw_lt_srv":
                    g["gateway_end_ns"] = h["server_end_ns"] - 1
                else:
                    o["requests"][0]["end_ns"] = g["gateway_end_ns"] - 1
                    atomic_write_json(op, o)
                g["streamed"] = False
                h["streamed"] = False
                gp.write_text(json.dumps(g) + "\n", encoding="utf-8")
                hp.write_text(json.dumps(h) + "\n", encoding="utf-8")
                self.assertFalse(evaluate_run(root, streaming_teardown_tolerance_ns=25_000_000)["audit_passed"])

        # Non-teardown edge is NOT relaxed by streaming_teardown_tolerance_ns
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_run(root)
            hp = root / FILE_VLLM_HTTP_JSONL
            h = json.loads(hp.read_text(encoding="utf-8"))
            h["server_arrival_ns"] -= 5_000_000
            hp.write_text(json.dumps(h) + "\n", encoding="utf-8")
            self.assertFalse(evaluate_run(root, streaming_teardown_tolerance_ns=25_000_000)["audit_passed"])

        # 4) Missing .prom when require_exact_prom=True (vllm default) -> FAIL
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_run(root, include_prom=False)
            self.assertFalse(evaluate_run(root)["audit_passed"])

    def test_tc_fi_02_incomplete_request_cannot_waive_prom_or_rogue_worker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t0 = _make_clean_run(root)
            # Add 1 failed/incomplete client request (no http/gw)
            op = root / "tasks/seq_0001/online-result.json"
            o = json.loads(op.read_text(encoding="utf-8"))
            o["requests"].append(
                {
                    "request_id": "client-fail-local",
                    "role": "agent",
                    "turn": 2,
                    "start_ns": t0 + 30_000_000,
                    "end_ns": t0 + 31_000_000,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "status": "error",
                }
            )
            atomic_write_json(op, o)
            # Inflate Prometheus counter by +999,999 AND add ROGUE_REQ to worker steps
            _write_prom(root / FILE_METRICS_FINAL_PROM, 40 + 999_999, 10, 1)
            wp = root / FILE_VLLM_WORKER_JSONL
            w = json.loads(wp.read_text(encoding="utf-8"))
            w["tokens_by_request"]["ROGUE_REQ"] = 12
            w["prefill_by_request"]["ROGUE_REQ"] = 12
            wp.write_text(json.dumps(w) + "\n", encoding="utf-8")

            slo = evaluate_run(root)
            audit = json.loads((root / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertFalse(slo["audit_passed"])
            self.assertFalse(audit["prometheus_counter_match"])
            self.assertIn("ROGUE_REQ", audit["unexplained_worker_request_ids"])

    def test_evaluator_task_start_hold_none_metrics_and_rounding_consistency(self) -> None:
        # task_start_hold_ns adds to t_load_s; None TTFT/ITL stay None
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t0 = 10_000_000_000_000
            _make_clean_run(
                root,
                solo_s=1.0,
                t_load_ns=SEC_NS,
                gw_reg_ns=t0 + 1_010_000,
                gw_adm_ns=t0 + 251_010_000,  # +250 ms hold
                server_metrics={"time_to_first_token_ms": None, "mean_itl_ms": None},
            )
            slo = evaluate_run(root)
            self.assertTrue(slo["audit_passed"])
            row = slo["tasks"][0]
            self.assertAlmostEqual(row["task_start_hold_ms"], 250.0, places=3)
            self.assertAlmostEqual(row["t_load_s"], 1.25, places=6)
            obs = json.loads((root / FILE_OBSERVATIONS_JSON).read_text(encoding="utf-8"))
            self.assertIsNone(obs["requests"][0]["ttft_ms"])
            self.assertIsNone(obs["requests"][0]["mean_itl_ms"])

        # When agent_start_ns < gateway_admitted_ns (errored task started at dispatch_start_ns), do NOT double-count hold
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t0 = 10_000_000_000_000
            _make_clean_run(
                root,
                solo_s=1.0,
                t_load_ns=SEC_NS,
                gw_reg_ns=t0 + 1_010_000,
                gw_adm_ns=t0 + 251_010_000,
            )
            op = root / "tasks/seq_0001/online-result.json"
            o = json.loads(op.read_text(encoding="utf-8"))
            o["status"] = "error"
            o["online_start_ns"] = t0 + 1_000_000
            o["agent_start_ns"] = t0 + 1_000_000
            o["agent_end_ns"] = o["agent_start_ns"] + (SEC_NS - 1_000_000)
            o["online_end_ns"] = o["agent_end_ns"] + 1_000_000
            atomic_write_json(op, o)
            slo_err = evaluate_run(root)
            row_err = slo_err["tasks"][0]
            self.assertAlmostEqual(row_err["task_start_hold_ms"], 250.0, places=3)
            self.assertAlmostEqual(row_err["t_load_s"], 1.0, places=6)

        # Rounding consistency: 2.0000004 <= 2.0 is False in both task row and slo_attainment
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_run(root, solo_s=1.0, t_load_ns=2_000_000_400)
            slo = evaluate_run(root)
            self.assertFalse(slo["tasks"][0]["slo_met_k2_0"])
            self.assertEqual(slo["urgent"]["slo_attainment_by_kappa"]["2"], 0.0)


class TestReplayAuditValidationAndOrchestrator(unittest.TestCase):
    def test_tc_fi_03_04_validate_replay_audits(self) -> None:
        da = _sample_data_audit(requests_vllm_http200=1000)
        base_wa = {
            "token_drift_mismatches": [],
            "output_token_drift_mismatches": [],
            "token_verified_count": 1000,
            "output_verified_count": 5000,
            "replay_moe_steps": 500,
            "replay_moe_total_tokens": 10000,
            "replay_moe_fallback_rows": 0,
            "replay_moe_unmatched_tokens": 0,
            "output_overrun_tokens": 0,
        }
        self.assertTrue(
            validate_replay_audits(
                engine="vllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="override", data_audit=da, worker_audit=base_wa,
                expected_turns=1000, expected_output_tokens=5000,
            )["audit_passed"]
        )

        # 1/1000 verified -> FAIL
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="vllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="override", data_audit=da,
                worker_audit={**base_wa, "token_verified_count": 1},
            )

        # explicit 0 output_verified_count -> FAIL
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="vllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="override", data_audit=da,
                worker_audit={**base_wa, "output_verified_count": 0},
            )

        # missing output_verified_count when expected_output_tokens > 0 -> FAIL
        wa_no_ov = {k: v for k, v in base_wa.items() if k != "output_verified_count"}
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="vllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="override", data_audit=da,
                worker_audit=wa_no_ov, expected_output_tokens=5000,
            )

        # 0 replay_moe_steps -> FAIL
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="vllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="override", data_audit=da,
                worker_audit={**base_wa, "replay_moe_steps": 0},
            )

        # unmatched_tokens > 0 -> FAIL (passes with explicit allow_unmatched_tokens=True)
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="vllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="override", data_audit=da,
                worker_audit={**base_wa, "replay_moe_unmatched_tokens": 3},
            )
        self.assertTrue(
            validate_replay_audits(
                engine="vllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="override", data_audit=da,
                worker_audit={**base_wa, "replay_moe_unmatched_tokens": 3},
                allow_unmatched_tokens=True,
            )["audit_passed"]
        )

        # output_overrun_tokens > 0 -> FAIL
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="vllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="override", data_audit=da,
                worker_audit={**base_wa, "output_overrun_tokens": 1},
            )

        # explicit None output_token_drift_mismatches in live mode -> FAIL
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="vllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="live", data_audit=da,
                worker_audit={**base_wa, "output_token_drift_mismatches": None},
            )

        # router_stats unconsumed / extra turns -> FAIL
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="vllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="live", data_audit=da, worker_audit=base_wa,
                router_stats={"total_unmatched_extra_turns": 0, "total_unconsumed_turns": 2},
            )
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="vllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="live", data_audit=da, worker_audit=base_wa,
                router_stats={"total_unmatched_extra_turns": 1, "total_unconsumed_turns": 0},
            )

        # 3-way downgrade for engine expecting worker steps -> FAIL
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="sglang", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="override",
                data_audit=_sample_data_audit(engine="sglang", audit_mode="3-way", requests_vllm_http200=1000),
                worker_audit=base_wa,
            )

        # TRT-LLM default 0.0 fallback + replay_moe_total_tokens denominator
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="trtllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="override", data_audit=_sample_data_audit(engine="trtllm", requests_vllm_http200=1000),
                worker_audit={**base_wa, "replay_moe_fallback_rows": 1, "replay_moe_total_tokens": 10000},
            )
        # 5 / 100 = 0.05 > 0.03 (even though replay_moe_steps=1000!) -> FAIL
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="trtllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="override", data_audit=_sample_data_audit(engine="trtllm", requests_vllm_http200=1000),
                worker_audit={**base_wa, "replay_moe_steps": 1000, "replay_moe_total_tokens": 100, "replay_moe_fallback_rows": 5},
                max_moe_fallback_rate=0.03,
            )
        # fb_rows > 0 with missing or <=0 replay_moe_total_tokens and eff_max_fb > 0 -> FAIL
        for bad_tot in (None, 0):
            wa_bad = {**base_wa, "replay_moe_fallback_rows": 999}
            if bad_tot is not None:
                wa_bad["replay_moe_total_tokens"] = bad_tot
            with self.assertRaises(RuntimeError):
                validate_replay_audits(
                    engine="trtllm", scenario="M0", replay_mode="replay_moe",
                    prompt_replay_mode="override", data_audit=_sample_data_audit(engine="trtllm", requests_vllm_http200=1000),
                    worker_audit=wa_bad,
                    max_moe_fallback_rate=0.05,
                )

        # 5 / 1000 = 0.005 <= 0.03 -> PASS
        self.assertTrue(
            validate_replay_audits(
                engine="trtllm", scenario="M0", replay_mode="replay_moe",
                prompt_replay_mode="override", data_audit=_sample_data_audit(engine="trtllm", requests_vllm_http200=1000),
                worker_audit={**base_wa, "replay_moe_steps": 100, "replay_moe_total_tokens": 1000, "replay_moe_fallback_rows": 5},
                max_moe_fallback_rate=0.03,
            )["audit_passed"]
        )

    def test_orchestrator_failure_exports_diagnostics_cleans_shm_and_restores_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_path = root / "arr.csv"
            write_arrivals_csv(
                csv_path,
                [ArrivalRow(1, "seq_0001", 0.0, "bfcl", "c1", "normal", 1, 5.0)],
            )
            shm_dir = root / "shm_fail"
            exp_dir = root / "exported"

            def _fake_run(run_dir: Path, **kwargs):
                (run_dir / "data-path-audit.json").write_text(
                    json.dumps(_sample_data_audit(engine="sglang", requests_vllm_http200=5)),
                    encoding="utf-8",
                )
                tdir = run_dir.parent / "trace_bundle"
                (tdir / "WORKER_FLUSH_DONE_replay_non_moe").write_text(
                    json.dumps({"token_drift_mismatches": [], "token_verified_count": 1}),
                    encoding="utf-8",
                )
                return {}

            with mock.patch.dict(os.environ, {"BENCH_SWE_SKIP_BASELINE_PYTEST": "1", "MOE_TRACE_DIR": "/orig"}, clear=False):
                with mock.patch(
                    "bench.replay.trajectory_loader.unpack_trajectories_to_replay_bundle",
                    return_value={"seq_0001": {"turns": [{"completion_tokens": 10}]}},
                ), mock.patch("bench.replay.orchestrator.run_benchmark", side_effect=_fake_run):
                    with self.assertRaises(RuntimeError):
                        execute_multi_engine_replay_run(
                            engine="sglang",
                            replay_mode="replay_non_moe",
                            arrivals_csv=csv_path,
                            shm_work_dir=shm_dir,
                            traj_root=root / "trajectories_qwen4_custom",
                            export_dir=exp_dir,
                            tool_exec_mode="simulated",
                        )
                self.assertEqual(os.environ.get("MOE_TRACE_DIR"), "/orig")
                self.assertEqual(os.environ.get("BENCH_SWE_SKIP_BASELINE_PYTEST"), "1")
            self.assertFalse(shm_dir.exists())
            mw = json.loads((exp_dir / "monitor_window.json").read_text(encoding="utf-8"))
            self.assertEqual(mw["status"], "failed")
            self.assertIn("error", mw)
            self.assertTrue((exp_dir / "data-path-audit.json").is_file())


    def test_orchestrator_export_failure_preserves_shm_and_restores_moe_probe_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_path = root / "arr.csv"
            write_arrivals_csv(
                csv_path,
                [ArrivalRow(1, "seq_0001", 0.0, "bfcl", "c1", "normal", 1, 5.0)],
            )
            shm_dir = root / "shm_ok_expfail"
            exp_dir = root / "exported"

            def _fake_run_ok(run_dir: Path, **kwargs):
                (run_dir / "data-path-audit.json").write_text(
                    json.dumps(_sample_data_audit(engine="sglang", requests_vllm_http200=1)),
                    encoding="utf-8",
                )
                (run_dir / "slo-evaluation.json").write_text(
                    json.dumps({"urgent": {}, "normal": {}}),
                    encoding="utf-8",
                )
                tdir = run_dir.parent / "trace_bundle"
                (tdir / "WORKER_FLUSH_DONE_replay_non_moe").write_text(
                    json.dumps(
                        {
                            "token_drift_mismatches": [],
                            "token_verified_count": 1,
                            "output_verified_count": 10,
                        }
                    ),
                    encoding="utf-8",
                )
                return {"service_cleanup": {}}

            with mock.patch.dict(os.environ, {"MOE_PROBE_MODE": "record_solo"}, clear=False):
                with mock.patch(
                    "bench.replay.trajectory_loader.unpack_trajectories_to_replay_bundle",
                    return_value={"seq_0001": {"turns": [{"completion_tokens": 10}]}},
                ), mock.patch("bench.replay.orchestrator.run_benchmark", side_effect=_fake_run_ok), mock.patch(
                    "bench.replay.orchestrator.export_replay_artifacts", side_effect=OSError("disk full")
                ):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        execute_multi_engine_replay_run(
                            engine="sglang",
                            replay_mode="replay_non_moe",
                            arrivals_csv=csv_path,
                            shm_work_dir=shm_dir,
                            traj_root=root / "trajectories_qwen4_custom",
                            export_dir=exp_dir,
                            tool_exec_mode="simulated",
                        )
                self.assertEqual(os.environ.get("MOE_PROBE_MODE"), "record_solo")
            self.assertTrue(shm_dir.is_dir(), "shm_work_dir must be preserved when export fails after success")

            # Also verify legacy list[ArrivalRow] branch uses DEFAULT_SCENARIO_DURATIONS_S.get(scen, 300.0)
            captured_dur: dict = {}
            shm_dir2 = root / "shm_legacy"
            exp_dir2 = root / "exported2"

            def _fake_build_legacy(**kwargs):
                out_c = kwargs["out_csv"]
                rows = [ArrivalRow(1, "seq_0001", 0.0, "bfcl", "c1", "normal", 1, 5.0)]
                write_arrivals_csv(out_c, rows)
                return rows

            def _fake_run_capture(run_dir: Path, **kwargs):
                captured_dur["duration_s"] = kwargs.get("duration_s")
                return _fake_run_ok(run_dir, **kwargs)

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MOE_PROBE_MODE", None)
                with mock.patch(
                    "bench.replay.orchestrator.build_scenario_arrivals", side_effect=_fake_build_legacy
                ), mock.patch(
                    "bench.replay.trajectory_loader.unpack_trajectories_to_replay_bundle",
                    return_value={"seq_0001": {"turns": [{"completion_tokens": 10}]}},
                ), mock.patch("bench.replay.orchestrator.run_benchmark", side_effect=_fake_run_capture):
                    execute_multi_engine_replay_run(
                        engine="sglang",
                        scenario="SMOKE4",
                        replay_mode="replay_non_moe",
                        shm_work_dir=shm_dir2,
                        traj_root=root / "trajectories_qwen4_custom",
                        export_dir=exp_dir2,
                        tool_exec_mode="simulated",
                    )
                self.assertNotIn("MOE_PROBE_MODE", os.environ)
            self.assertEqual(captured_dur["duration_s"], 300.0)

            # When run fails AND export also raises, original error propagates and shm_work_dir is cleaned
            shm_dir3 = root / "shm_both_fail"
            with mock.patch(
                "bench.replay.trajectory_loader.unpack_trajectories_to_replay_bundle",
                return_value={"seq_0001": {"turns": [{"completion_tokens": 10}]}},
            ), mock.patch(
                "bench.replay.orchestrator.run_benchmark", side_effect=RuntimeError("boom")
            ), mock.patch(
                "bench.replay.orchestrator.export_replay_artifacts", side_effect=OSError("disk full")
            ):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    execute_multi_engine_replay_run(
                        engine="sglang",
                        replay_mode="replay_non_moe",
                        arrivals_csv=csv_path,
                        shm_work_dir=shm_dir3,
                        traj_root=root / "trajectories_qwen4_custom",
                        export_dir=root / "exported3",
                        tool_exec_mode="simulated",
                    )
            self.assertFalse(shm_dir3.exists())


class TestTrajectoryLoaderAndServiceMetrics(unittest.TestCase):
    def test_trajectory_loader_dense_rows_valid_lens_and_no_orphan_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dump = root / "dump"
            dump.mkdir()
            export = root / "export"
            X1, Y1 = [1, 2, 3, 4], [10, 11]
            X2, Y2 = [1, 2, 3, 4, 10, 11], [20]
            with (dump / "recorded_XY.pkl").open("wb") as f:
                pickle.dump({"X": {"r1": X1, "r2": X2}, "Y": {"r1": Y1, "r2": Y2}}, f)
            n_layers, top_k = 2, 2
            arena = np.zeros((20, n_layers, top_k), dtype=np.uint8)
            for i in range(20):
                arena[i] = i % 16
            np.save(dump / "record_arena_u8.npy", arena)
            steps_meta = {
                "num_layers": n_layers,
                "top_k": top_k,
                "num_experts": 32,
                "steps": [
                    ([("r1", 0, len(X1) + len(Y1) - 1, 0, len(X1) + len(Y1) - 1)], 0, len(X1) + len(Y1) - 1),
                    ([("r2", 0, len(X2) + len(Y2) - 1, 0, len(X2) + len(Y2) - 1)], 10, len(X2) + len(Y2) - 1),
                ],
            }
            with (dump / "record_steps_meta.pkl").open("wb") as f:
                pickle.dump(steps_meta, f)

            http_slice = [
                {"request_id": "r1", "order": 1, "http_status": 200, "usage": {"prompt_tokens": 4, "completion_tokens": 2}, "raw_body": "{}"},
                {"request_id": "r2", "order": 2, "http_status": 200, "usage": {"prompt_tokens": 6, "completion_tokens": 1}, "raw_body": "{}"},
            ]
            # When online_status="completed" and client drops r2 -> MUST raise
            with self.assertRaises(RuntimeError):
                package_and_save_task_trajectory(
                    slug="bfcl__t1",
                    roster_item={"benchmark": "bfcl", "case_id": "t1"},
                    summary_rec={"online_status": "completed", "passed": True, "trace_audit": {"audit_passed": True}, "solo_agent_s": 1.0},
                    ores_dict={"online_start_ns": 0, "agent_start_ns": 0, "agent_end_ns": 100, "online_end_ns": 100, "requests": [{"request_id": "r1", "start_ns": 1, "end_ns": 10}]},
                    gres_dict={"passed": True},
                    gw_slice=[],
                    http_turns_slice=http_slice,
                    worker_dump_dir=dump,
                    export_root=export,
                )

            # When online_status="error" and client only has r1 -> moe_total_dense_rows == sum(turn_moe_index[*][3])
            package_and_save_task_trajectory(
                slug="bfcl__t_err",
                roster_item={"benchmark": "bfcl", "case_id": "t_err"},
                summary_rec={"online_status": "error", "passed": False, "trace_audit": {"audit_passed": False}, "solo_agent_s": 1.0},
                ores_dict={"online_start_ns": 0, "agent_start_ns": 0, "agent_end_ns": 100, "online_end_ns": 100, "requests": [{"request_id": "r1", "start_ns": 1, "end_ns": 10}]},
                gres_dict={"passed": False},
                gw_slice=[],
                http_turns_slice=http_slice,
                worker_dump_dir=dump,
                export_root=export,
            )
            meta = json.loads(zstd_decompress_bytes((export / "meta_tokens/bfcl__t_err.json.zst").read_bytes()).decode("utf-8"))
            tmi = meta["moe_sidecar_meta"]["turn_moe_index"]
            self.assertEqual(meta["moe_sidecar_meta"]["total_dense_rows"], sum(e[3] for e in tmi))
            self.assertEqual(meta["moe_sidecar_meta"]["turn_moe_valid_lens"], [len(X1) + len(Y1) - 1])
            self.assertEqual(meta["packaging_audit"]["dropped_server_rids"], ["r2"])

            # Empty dag_rids -> NO orphan .moe.npy.zst
            package_and_save_task_trajectory(
                slug="bfcl__t_empty",
                roster_item={"benchmark": "bfcl", "case_id": "t_empty"},
                summary_rec={"online_status": "error", "passed": False, "trace_audit": {"audit_passed": False}, "solo_agent_s": 1.0},
                ores_dict={"online_start_ns": 0, "agent_start_ns": 0, "agent_end_ns": 100, "online_end_ns": 100, "requests": []},
                gres_dict={"passed": False},
                gw_slice=[],
                http_turns_slice=http_slice,
                worker_dump_dir=dump,
                export_root=export,
            )
            self.assertFalse((export / "moe_sidecar/bfcl__t_empty.moe.npy.zst").exists())

            # Full valid packaging + unpack exposes valid_len without breaking 4-tuple turn_moe_index
            package_and_save_task_trajectory(
                slug="bfcl__t_ok",
                roster_item={"benchmark": "bfcl", "case_id": "t_ok"},
                summary_rec={"online_status": "completed", "passed": True, "trace_audit": {"audit_passed": True}, "solo_agent_s": 1.0},
                ores_dict={
                    "online_start_ns": 0, "agent_start_ns": 0, "agent_end_ns": 100, "online_end_ns": 100,
                    "tools_complete": True,
                    "requests": [
                        {"request_id": "r1", "start_ns": 1, "end_ns": 10},
                        {"request_id": "r2", "start_ns": 20, "end_ns": 30},
                    ],
                },
                gres_dict={"passed": True, "score": 1.0},
                gw_slice=[],
                http_turns_slice=http_slice,
                worker_dump_dir=dump,
                export_root=export,
            )
            plan = unpack_trajectories_to_replay_bundle(export, [("seq_0001", "bfcl", "t_ok", "normal")], root / "bundle")
            self.assertEqual(plan["seq_0001"]["turns"][0]["valid_len"], 5)
            self.assertEqual(plan["seq_0001"]["turns"][1]["valid_len"], 6)

            # Explicit completion_tokens=0 is preserved (not overwritten with len(raw_Y_r))
            dump0 = root / "dump0"
            dump0.mkdir()
            with (dump0 / "recorded_XY.pkl").open("wb") as f:
                pickle.dump({"X": {"r0": [1, 2, 3]}, "Y": {"r0": [99]}}, f)
            np.save(dump0 / "record_arena_u8.npy", arena)
            with (dump0 / "record_steps_meta.pkl").open("wb") as f:
                pickle.dump({"num_layers": 2, "top_k": 2, "num_experts": 32, "steps": [([("r0", 0, 3, 0, 3)], 0, 3)]}, f)
            package_and_save_task_trajectory(
                slug="bfcl__t_zero",
                roster_item={"benchmark": "bfcl", "case_id": "t_zero"},
                summary_rec={"online_status": "completed", "passed": True, "trace_audit": {"audit_passed": True}, "solo_agent_s": 1.0},
                ores_dict={"online_start_ns": 0, "agent_start_ns": 0, "agent_end_ns": 100, "online_end_ns": 100, "requests": [{"request_id": "r0", "start_ns": 1, "end_ns": 10}]},
                gres_dict={"passed": True, "score": 1.0},
                gw_slice=[],
                http_turns_slice=[{"request_id": "r0", "order": 1, "http_status": 200, "usage": {"prompt_tokens": 3, "completion_tokens": 0}, "raw_body": "{}"}],
                worker_dump_dir=dump0,
                export_root=export,
            )
            meta0 = json.loads(zstd_decompress_bytes((export / "meta_tokens/bfcl__t_zero.json.zst").read_bytes()).decode("utf-8"))
            self.assertEqual(meta0["dag"]["turns"][0]["completion_tokens"], 0)
            self.assertEqual(meta0["dag"]["turns"][0]["output_token_ids"], [])

            # Non-completed client request_id does not fail completed packaging and is recorded in packaging_audit
            package_and_save_task_trajectory(
                slug="bfcl__t_retry",
                roster_item={"benchmark": "bfcl", "case_id": "t_retry"},
                summary_rec={"online_status": "completed", "passed": True, "trace_audit": {"audit_passed": True}, "solo_agent_s": 1.0},
                ores_dict={
                    "online_start_ns": 0, "agent_start_ns": 0, "agent_end_ns": 100, "online_end_ns": 100,
                    "requests": [
                        {"request_id": "r_failed_attempt", "start_ns": 1, "end_ns": 5, "status": "error"},
                        {"request_id": "r1", "start_ns": 6, "end_ns": 10, "status": "completed"},
                        {"request_id": "r2", "start_ns": 20, "end_ns": 30, "status": "completed"},
                    ],
                },
                gres_dict={"passed": True, "score": 1.0},
                gw_slice=[],
                http_turns_slice=http_slice,
                worker_dump_dir=dump,
                export_root=export,
            )
            meta_r = json.loads(zstd_decompress_bytes((export / "meta_tokens/bfcl__t_retry.json.zst").read_bytes()).decode("utf-8"))
            self.assertEqual(meta_r["packaging_audit"]["non_completed_client_rids"], ["r_failed_attempt"])
            self.assertEqual(meta_r["packaging_audit"]["dropped_client_rids"], [])

            # unpack_trajectories_to_replay_bundle handles worker_sampled_len=None without crashing
            from bench.replay.trajectory_loader import zstd_compress_bytes
            meta_r["dag"]["turns"][0]["worker_sampled_len"] = None
            (export / "meta_tokens/bfcl__t_none_wsl.json.zst").write_bytes(
                zstd_compress_bytes(json.dumps(meta_r).encode("utf-8"))
            )
            b_none = root / "bundle_none_wsl"
            unpack_trajectories_to_replay_bundle(
                export, [("seq_0001", "bfcl", "t_none_wsl", "normal")], b_none, include_moe=False
            )
            tol = json.loads((b_none / "turn_output_lens.json").read_text(encoding="utf-8"))
            self.assertTrue(any(v["worker_sampled_len"] is None for v in tol.values()))

    def test_service_metrics_non_vllm_and_waveform_guards(self) -> None:
        _, service_metrics, _ = _ensure_legacy_waveform_imports()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            atomic_write_json(root / FILE_RUN_DEVICE_JSON, {"engine": "lmdeploy", "model": "Qwen4-35B-A3B"})
            (root / FILE_METRICS_INITIAL_PROM).write_text('lmdeploy:num_requests_running{model_name="m"} 0.0\n', encoding="utf-8")
            (root / FILE_METRICS_FINAL_PROM).write_text(
                'lmdeploy:num_requests_running{model_name="m"} 0.0\nlmdeploy:prompt_tokens_total{model_name="m"} 25.0\n',
                encoding="utf-8",
            )
            (root / FILE_ENGINE_SAMPLES_JSONL).write_text(
                json.dumps({"at": 1000, "error": "timeout"}) + "\n"
                + json.dumps({"at": 2000, "values": {"num_requests_running": 1.0, "kv_cache_usage_perc": 0.2}}) + "\n",
                encoding="utf-8",
            )
            win = service_metrics.Windows(0, 5000, 1000)
            series_list, totals = service_metrics.read_engine(root, win)
            self.assertTrue(len(series_list) >= 4)
            self.assertEqual(totals.get("prompt_tokens_total"), 25.0)

        # Waveform: missing prom + empty samples -> preempt_delta stays None; non-Qwen3.6 skips proxy
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            trace = {
                "metadata": {"engine": "vllm", "model": "Qwen4-35B-A3B", "capabilities": {"has_preemption_counter": True}, "engine_counter_deltas": {}},
                "metrics": [],
                "tasks": [{"benchmark": "bfcl", "task_id": "t1", "start": 0, "end": 10 * SEC_NS}],
            }
            obs = {
                "tasks": [],
                "requests": [{"benchmark": "bfcl", "task_id": "t1", "status": "completed", "start_ns": 0, "end_ns": SEC_NS, "input_tokens": 10, "output_tokens": 5, "ttft_ms": None, "mean_itl_ms": None}],
            }
            _inject_causal_metrics_and_zones(trace, obs, root, 0)
            cv = trace["metadata"]["causal_view"]
            self.assertIsNone(cv["preemptions_total"])
            self.assertFalse(cv["turn_slowdown_baseline_applied"])

            # Authoritative init=10, final=12 -> 2 (must NOT be overwritten by lazy sample 12!)
            (root / FILE_METRICS_INITIAL_PROM).write_text('vllm:num_preemptions_total{model_name="m"} 10.0\n', encoding="utf-8")
            (root / FILE_METRICS_FINAL_PROM).write_text('vllm:num_preemptions_total{model_name="m"} 12.0\n', encoding="utf-8")
            trace2 = {
                "metadata": {"engine": "vllm", "model": DEFAULT_MODEL_ID, "capabilities": {"has_preemption_counter": True}, "engine_counter_deltas": {}},
                "metrics": [
                    {"id": "kv_cache_usage_perc", "samples": [{"at": 0, "value": 10.0}]},
                    {"id": "num_preemptions_total", "samples": [{"at": 5 * SEC_NS, "value": 12.0}]},
                ],
                "tasks": [{"benchmark": "bfcl", "task_id": "t1", "start": 0, "end": 10 * SEC_NS}],
            }
            _inject_causal_metrics_and_zones(trace2, {"tasks": [], "requests": []}, root, 0)
            self.assertEqual(trace2["metadata"]["causal_view"]["preemptions_total"], 2)


class TestScriptsContractsAndScenarioV2(unittest.TestCase):
    def test_p0_01_shared_helper_and_no_hardcoded_audit_passed_true(self) -> None:
        # Empty fails by default, passes with allow_empty=True
        self.assertFalse(audit_single_task_traces("t1", {"requests": []}, [], [])["audit_passed"])
        self.assertTrue(audit_single_task_traces("t1", {"requests": []}, [], [], allow_empty=True)["audit_passed"])
        # Extra vllm ID fails (==, not issubset)
        ores = {"requests": [{"request_id": "r1", "status": "completed", "input_tokens": 5, "output_tokens": 2}]}
        gw = [{"run_task_id": "t1", "request_id": "r1", "http_status": 200, "prompt_tokens": 5, "completion_tokens": 2}]
        vllm = [
            {"request_id": "r1", "http_status": 200, "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
            {"request_id": "r2", "http_status": 200, "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
        ]
        res = audit_single_task_traces("t1", ores, gw, vllm)
        self.assertFalse(res["audit_passed"])
        self.assertEqual(res["extra_in_vllm"], ["r2"])

        # No hardcoded literal `"audit_passed": True` in collector/gate scripts
        for rel in (
            "scripts/collect_qwen4_solo.py",
            "scripts/collect_dsv41_646_solo.py",
            "scripts/run_multi_engine_gate.py",
            "scripts/run_solo_consistency_4engines.py",
            "scripts/run_tac_175_qwen.py",
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn('"audit_passed": True', txt, f"Hardcoded audit_passed=True found in {rel}")

    def test_run_6gpu_canary_gate_computed_percentages(self) -> None:
        from scripts.run_6gpu_canary_gate import cmd_analyze

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def _doc(tag, passed, audited):
                return {
                    "worker_tag": tag,
                    "hostname": "h",
                    "gpu": 0,
                    "cpu_affinity": [0, 1],
                    "all_passed": passed,
                    "all_audits_passed": audited,
                    "max_preemptions": 0,
                    "bundle_solo_s_mean": 10.0,
                    "overall_median_ttft_ms": 5.0,
                    "overall_median_itl_ms": 2.0,
                    "tasks": {
                        "bfcl:multi_turn_base_108": {"solo_agent_s": 3.0},
                        "bfcl:multi_turn_long_context_52": {"solo_agent_s": 4.0},
                        "hotpotqa:5a7bbb64554299042af8f7cc": {"solo_agent_s": 3.0},
                    },
                    "raw_records": [{"passed": passed, "trace_audit": {"audit_passed": audited}}],
                }
            b_p = root / "base.json"
            c_p = root / "conc.json"
            md_p = root / "out.md"
            atomic_write_json(b_p, _doc("base", True, True))
            atomic_write_json(c_p, _doc("nscc3_4way_gpu0", False, False))
            rc = cmd_analyze(
                argparse.Namespace(
                    solo_baseline=b_p,
                    concurrent=[c_p],
                    same_gpu_tag="nscc3_4way_gpu0",
                    max_intra_delta_pct=3.0,
                    out_json=None,
                    out_md=md_p,
                )
            )
            self.assertEqual(rc, 2)
            md = md_p.read_text(encoding="utf-8")
            self.assertNotIn("`100%`", md)
            self.assertIn("`50.0%`", md)
            self.assertIn("`1/2`", md)

            # None overall_median_itl_ms must not crash and fails closed with n/a
            d_b_none = _doc("base", True, True)
            d_b_none["overall_median_itl_ms"] = None
            d_c_none = _doc("nscc3_4way_gpu0", True, True)
            d_c_none["overall_median_itl_ms"] = None
            b_p2 = root / "base_none.json"
            c_p2 = root / "conc_none.json"
            md_p2 = root / "out_none.md"
            atomic_write_json(b_p2, d_b_none)
            atomic_write_json(c_p2, d_c_none)
            rc2 = cmd_analyze(
                argparse.Namespace(
                    solo_baseline=b_p2,
                    concurrent=[c_p2],
                    same_gpu_tag="nscc3_4way_gpu0",
                    max_intra_delta_pct=3.0,
                    out_json=None,
                    out_md=md_p2,
                )
            )
            self.assertEqual(rc2, 2)
            self.assertIn("`n/a`", md_p2.read_text(encoding="utf-8"))

    def test_contracts_atomic_write_json_concurrent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "shared.json"
            errors: list[Exception] = []
            def _worker(i: int) -> None:
                try:
                    for j in range(15):
                        atomic_write_json(target, {"tid": i, "iter": j})
                except Exception as exc:
                    errors.append(exc)
            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            self.assertEqual(errors, [])
            self.assertEqual(list(Path(td).glob("*.tmp")), [])
            data = json.loads(target.read_text(encoding="utf-8"))
            self.assertIn("tid", data)

    def test_scenario_v2_fallback_cap_refill_and_lazy_decks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            alt_csv = root / "all_solo_64k_summary.csv"
            fields = [
                "slug", "benchmark", "case_id", "pool_role", "tier", "replay_eligible",
                "passed", "solo_agent_s", "llm_calls", "tool_calls", "first_turn_prompt_tokens",
                "max_prompt_tokens", "total_input_tokens", "total_output_tokens", "tool_wait_s",
            ]
            rows = []
            for i in range(8):
                rows.append({
                    "slug": f"bfcl__s{i}", "benchmark": "bfcl", "case_id": f"s{i}",
                    "pool_role": "multi_turn_short_med", "tier": "S", "replay_eligible": "True",
                    "passed": "True", "solo_agent_s": "5.0", "llm_calls": "2", "tool_calls": "1",
                    "first_turn_prompt_tokens": "100", "max_prompt_tokens": "200",
                    "total_input_tokens": "300", "total_output_tokens": "50", "tool_wait_s": "0.5",
                })
            for i in range(4):
                rows.append({
                    "slug": f"swe__d{i}", "benchmark": "swe", "case_id": f"d{i}",
                    "pool_role": "core", "tier": "S", "replay_eligible": "True",
                    "passed": "True", "solo_agent_s": "100.0", "llm_calls": "5", "tool_calls": "3",
                    "first_turn_prompt_tokens": "1000", "max_prompt_tokens": "2000",
                    "total_input_tokens": "5000", "total_output_tokens": "200", "tool_wait_s": "10.0",
                })
            for i in range(4):
                rows.append({
                    "slug": f"sab__d{i}", "benchmark": "sab", "case_id": f"d{i}",
                    "pool_role": "core", "tier": "S", "replay_eligible": "True",
                    "passed": "True", "solo_agent_s": "100.0", "llm_calls": "5", "tool_calls": "3",
                    "first_turn_prompt_tokens": "1000", "max_prompt_tokens": "2000",
                    "total_input_tokens": "5000", "total_output_tokens": "200", "tool_wait_s": "10.0",
                })
            # 205s tasks must be excluded from sab_chunky_wait / swe_hi_wait (<=200s cap)
            rows.append({
                "slug": "sab__over", "benchmark": "sab", "case_id": "over",
                "pool_role": "core", "tier": "S", "replay_eligible": "True",
                "passed": "True", "solo_agent_s": "205.0", "llm_calls": "5", "tool_calls": "3",
                "first_turn_prompt_tokens": "1000", "max_prompt_tokens": "2000",
                "total_input_tokens": "5000", "total_output_tokens": "200", "tool_wait_s": "120.0",
            })
            rows.append({
                "slug": "swe__over", "benchmark": "swe", "case_id": "over",
                "pool_role": "core", "tier": "S", "replay_eligible": "True",
                "passed": "True", "solo_agent_s": "205.0", "llm_calls": "5", "tool_calls": "3",
                "first_turn_prompt_tokens": "1000", "max_prompt_tokens": "2000",
                "total_input_tokens": "5000", "total_output_tokens": "200", "tool_wait_s": "80.0",
            })
            with alt_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)

            cat = load_trajectory_catalog(root)
            self.assertIn(("bfcl", "s0"), cat)
            sub = build_disjoint_subpools(cat)
            self.assertNotIn("over", [x["case_id"] for x in sub["sab_chunky_wait"]])
            self.assertNotIn("over", [x["case_id"] for x in sub["swe_hi_wait"]])
            # Lazy deck construction: M2 succeeds without tac/tau/hotpotqa pools
            arr_rows, _ = build_v2_replay_arrivals("M2", rate_per_min=2.0, warmup_s=0.0, scored_s=30.0, guard_s=0.0, traj_root=root)
            self.assertGreater(len(arr_rows), 0)

        # _refill_unscored excludes already-drawn scored items when non-scored items exist
        items = [{"benchmark": "bfcl", "case_id": f"c{i}", "tier": "S"} for i in range(2)]
        deck = _StrictUniqueDualTierDeck("seed_refill", items)
        scored = deck.draw_scored("urgent", 0.0)
        u1 = deck.draw_unscored(0.0)
        u2 = deck.draw_unscored(0.0)  # triggers refill
        self.assertNotEqual(u1["case_id"], scored["case_id"])
        self.assertNotEqual(u2["case_id"], scored["case_id"])

    def test_dsv41_qwen4_gate_and_m3_sweep_guards(self) -> None:
        from scripts.collect_dsv41_646_solo import export_solo_profiles, is_slug_completed
        from scripts.run_m3_sweep import analyze_m3_run, build_sweep_markdown
        from scripts.run_multi_engine_gate import _assert_gate_replay_audit, _send_solo_ipc_cmd

        # dsv41 source checks & raw_runs/__pass1.json lookup
        ds_src = (REPO_ROOT / "scripts/collect_dsv41_646_solo.py").read_text(encoding="utf-8")
        self.assertNotIn("_engine_proc", ds_src)
        self.assertNotIn("_{slug}", ds_src)
        with tempfile.TemporaryDirectory() as td:
            exp = Path(td)
            for s in ("raw_runs", "meta_tokens", "moe_sidecar"):
                (exp / s).mkdir()
            slug = "bfcl__x"
            (exp / "meta_tokens" / f"{slug}.json.zst").write_bytes(b"m")
            (exp / "moe_sidecar" / f"{slug}.moe.npy.zst").write_bytes(b"e")
            atomic_write_json(exp / "raw_runs" / f"{slug}__pass1.json", {"replay_eligible": True, "passed": True, "solo_agent_s": 2.0})
            self.assertTrue(is_slug_completed(exp, slug))
            pp = export_solo_profiles(exp, [{"slug": slug, "benchmark": "bfcl", "case_id": "x"}], model_id="m", engine="vllm", tp_size=8)
            self.assertEqual(json.loads(pp.read_text(encoding="utf-8"))["num_profiles"], 1)

        # gate audit checks
        with self.assertRaises(RuntimeError):
            _assert_gate_replay_audit("vllm", "t", {"token_drift_mismatches": [], "output_token_drift_mismatches": None, "token_verified_count": 1, "replay_moe_steps": 1})
        with self.assertRaises(RuntimeError):
            _assert_gate_replay_audit("vllm", "t", {"token_drift_mismatches": [], "output_verified_count": 0, "token_verified_count": 1, "replay_moe_steps": 1})
        with self.assertRaises(RuntimeError):
            _assert_gate_replay_audit("vllm", "t", {"token_drift_mismatches": [], "replay_moe_unmatched_tokens": 2, "token_verified_count": 1, "replay_moe_steps": 1})

        # gate IPC ignores stale cmd_id
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            ipc = tdir / "ipc"
            ipc.mkdir()
            def _responder():
                req = ipc / "cmd_req.json"
                import time
                while not req.is_file():
                    time.sleep(0.01)
                cid = json.loads(req.read_text(encoding="utf-8"))["cmd_id"]
                (ipc / "cmd_ack.json").write_text(json.dumps({"cmd_id": "stale_old", "ok": True}), encoding="utf-8")
                time.sleep(0.06)
                (ipc / "cmd_ack.json").write_text(json.dumps({"cmd_id": cid, "ok": True, "fresh": True}), encoding="utf-8")
            th = threading.Thread(target=_responder)
            th.start()
            ack = _send_solo_ipc_cmd(tdir, {"action": "start_task"}, timeout_s=2.0)
            th.join()
            self.assertTrue(ack.get("fresh"))

        # run_m3_sweep skips scrape-error records and keeps missing counters as None
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            atomic_write_json(rdir / "run-start.json", {"monotonic_ns": 0})
            atomic_write_json(rdir / "run-config.json", {"rate_per_min": 8.0, "max_num_seqs": 24})
            atomic_write_json(
                rdir / FILE_SLO_REPORT_JSON,
                {
                    "audit_passed": True, "serving_window_s": 10.0, "scored_window_s": 10.0,
                    "total_tasks": 0, "scored_tasks": 0, "total_passed_tasks": 0, "tasks": [],
                    "urgent": {"arrived_count": 0, "passed_count": 0, "slo_attainment_by_kappa": {}, "slowdown": {"p50": 0.0, "p95": 0.0, "max": 0.0}},
                    "normal": {"arrived_count": 0, "passed_count": 0, "goodput_tasks_per_min": 0.0, "scored_goodput_tasks_per_min": 0.0, "slowdown": {"p50": 0.0, "p95": 0.0}},
                },
            )
            (rdir / "engine-samples.jsonl").write_text(
                json.dumps({"at": 1000, "error": "scrape_failed"}) + "\n"
                + json.dumps({"at": 2000, "values": {"kv_cache_usage_perc": 0.5, "num_requests_running": 2.0}}) + "\n",
                encoding="utf-8",
            )
            diag = analyze_m3_run(rdir, warmup_s=0.0, scored_s=10.0)
            self.assertIsNone(diag["engine_scored_window"]["num_preemptions_total"])
            md = build_sweep_markdown([diag], rdir)
            self.assertIn("| `n/a` | `n/a` |", md)

        # run_nscc_full_solo: idle check rejects missing gauges; 4way rejects empty & extra worker ID
        from scripts.run_nscc_full_solo import SUTController, audit_single_task_4way
        self.assertFalse(audit_single_task_4way("t1", {"requests": []}, [], [], [])["audit_passed"])
        ores = {"requests": [{"request_id": "r1", "status": "completed", "input_tokens": 5, "output_tokens": 2}]}
        gw = [{"run_task_id": "t1", "request_id": "r1", "http_status": 200, "prompt_tokens": 5, "completion_tokens": 2}]
        vl = [{"request_id": "r1", "http_status": 200, "usage": {"prompt_tokens": 5, "completion_tokens": 2}}]
        ws = [{"tokens_by_request": {"r1": 7, "r_extra": 3}}]
        self.assertFalse(audit_single_task_4way("t1", ores, gw, vl, ws)["audit_passed"])
        self.assertTrue(audit_single_task_4way("t1", ores, gw, vl, [{"tokens_by_request": {"r1": 7}}])["audit_passed"])
        with tempfile.TemporaryDirectory() as td:
            sut = SUTController(Path(td), gpu_index=0)
            sut.mgr = mock.MagicMock(vllm_url="http://127.0.0.1:1")
            times = iter([0.0, 0.0, 31.0, 31.0])
            with mock.patch("scripts.run_nscc_full_solo.http_get_text", return_value=(200, "")), \
                 mock.patch("scripts.run_nscc_full_solo.time.monotonic", side_effect=times), \
                 mock.patch("scripts.run_nscc_full_solo.time.sleep"):
                with self.assertRaises(RuntimeError):
                    sut.wait_engine_idle_and_reset_cache()

        # collect_qwen4_solo --freeze refuses incomplete corpus without --force-freeze
        from scripts.collect_qwen4_solo import main as q4_main
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("scripts.collect_qwen4_solo.resolve_model_profile", return_value=mock.MagicMock()), \
                 mock.patch("bench.plugins._tac_judge.resolve_judge_config", return_value={}), \
                 mock.patch("scripts.collect_qwen4_solo.build_roster_646", return_value=([{"slug": "bfcl__a", "benchmark": "bfcl", "case_id": "a", "uses_shared_tac": False, "batch_name": "b"}], {})):
                with self.assertRaises(RuntimeError):
                    q4_main(["--export-only", "--freeze", "--export-root", str(Path(td) / "exp")])

        # run_tac_175_qwen: _audit_task_traces rejects empty & extra vllm; static_skip marker present
        from scripts.run_tac_175_qwen import _audit_task_traces
        self.assertFalse(_audit_task_traces("t1", {"requests": []}, [], [])["audit_passed"])
        self.assertFalse(_audit_task_traces("t1", ores, gw, vl + [{"request_id": "r2", "http_status": 200, "usage": {"prompt_tokens": 1, "completion_tokens": 1}}])["audit_passed"])
        tac_src = (REPO_ROOT / "scripts/run_tac_175_qwen.py").read_text(encoding="utf-8")
        self.assertIn('"audit_skipped": True', tac_src)
        self.assertIn('"audit_skip_reason": "static_skip"', tac_src)

        # NF-03: legacy build_scenario_arrivals returning list[ArrivalRow] + derived solo_denominator_ref
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            legacy_row = ArrivalRow(1, "seq_0001", 0.0, "bfcl", "c1", "normal", 1, 5.0)
            def _fake_legacy(**kw):
                write_arrivals_csv(kw["out_csv"], [legacy_row])
                return [legacy_row]
            def _fake_bench(run_dir: Path, **kw):
                (run_dir / "run-config.json").write_text("{}", encoding="utf-8")
                (run_dir / "data-path-audit.json").write_text(json.dumps(_sample_data_audit(engine="sglang", requests_vllm_http200=1)), encoding="utf-8")
                (run_dir / "slo-evaluation.json").write_text(json.dumps({"urgent": {}, "normal": {}}), encoding="utf-8")
                (run_dir.parent / "trace_bundle" / "WORKER_FLUSH_DONE_replay_non_moe").write_text(
                    json.dumps({"token_drift_mismatches": [], "token_verified_count": 1, "output_verified_count": 5}),
                    encoding="utf-8",
                )
                return {}
            with mock.patch("bench.replay.orchestrator.build_scenario_arrivals", side_effect=_fake_legacy), \
                 mock.patch("bench.replay.trajectory_loader.unpack_trajectories_to_replay_bundle", return_value={"seq_0001": {"turns": [{"completion_tokens": 5}]}}), \
                 mock.patch("bench.replay.orchestrator.run_benchmark", side_effect=_fake_bench):
                res_leg = execute_multi_engine_replay_run(
                    engine="sglang", replay_mode="replay_non_moe", scenario="LEGACY_CUSTOM",
                    shm_work_dir=root / "shm_leg", traj_root=root / "trajectories_v035_qwen4_64k",
                )
            self.assertEqual(res_leg["solo_denominator_ref"], "trajectories_v035_qwen4_64k")


if __name__ == "__main__":
    unittest.main()
