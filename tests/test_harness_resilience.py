"""Regression tests for harness resilience, process/port cleanup, two-pass matching, and strict audit."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import unittest
from unittest.mock import patch

from bench.contracts import (
    DEFAULT_MODEL_ID,
    FILE_ARRIVALS_CSV,
    FILE_DATA_AUDIT_JSON,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_GATEWAY_TASKS_JSONL,
    FILE_OBSERVATIONS_JSON,
    FILE_RUN_CONFIG_JSON,
    FILE_RUN_END_JSON,
    FILE_RUN_START_JSON,
    FILE_VLLM_HTTP_JSONL,
    FILE_VLLM_WORKER_JSONL,
    ArrivalRow,
    BenchmarkPlugin,
    GradeResult,
    OnlineRunResult,
    RequestSpan,
    atomic_write_json,
)
from bench.harness import cli as harness_cli
from bench.harness.engine_manager import (
    EngineManager,
    _pgid_alive,
    _terminate_process_group,
    is_port_free,
    pick_free_port,
)
from bench.harness.evaluator import evaluate_run
from bench.harness.orchestrator import _stage3_grade_and_cleanup, run_benchmark
from bench.harness.scenario_builder import write_arrivals_csv
from bench.harness.waveform_ext import _build_fallback_trace, _ensure_legacy_waveform_imports, render_benchmark_waveform
from tests.test_evaluator_and_waveform import _populate_synthetic_run, _write_prom

SEC_NS = 1_000_000_000


class TestPortAndProcessGroupCleanup(unittest.TestCase):
    """Tests TIME_WAIT port reuse, excluded-port fallback, process group SIGKILL, GPU wait, and CLI SIGTERM."""

    def test_is_port_free_allows_time_wait_while_rejecting_active_listener(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(8)
        port = int(srv.getsockname()[1])
        try:
            # 1. Actively listening socket MUST report False
            self.assertFalse(is_port_free("127.0.0.1", port))
            # Drain the completed probe connection from is_port_free()
            probe_conn, _ = srv.accept()
            probe_conn.close()

            # 2. Establish TCP connection and have server close first -> puts (127.0.0.1, port) into TIME_WAIT
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as cli:
                conn, _ = srv.accept()
                try:
                    conn.sendall(b"ok")
                    self.assertEqual(cli.recv(2), b"ok")
                finally:
                    conn.close()
                srv.close()
                # Drain EOF on client before context manager closes cli
                cli.recv(1)
        finally:
            try:
                srv.close()
            except OSError:
                pass

        # Confirm kernel actually holds TIME_WAIT (raw bind WITHOUT SO_REUSEADDR fails with EADDRINUSE)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as raw_sock:
            with self.assertRaises(OSError):
                raw_sock.bind(("127.0.0.1", port))

        # With SO_REUSEADDR after connect_ex probe, is_port_free MUST return True immediately!
        self.assertTrue(is_port_free("127.0.0.1", port))

    def test_pick_free_port_respects_excluded_set_during_ephemeral_fallback(self) -> None:
        # Force pick_free_port into ephemeral bind((host, 0)) path and make first bind hit an excluded port
        real_socket = socket.socket
        calls = 0

        class _FakeSock:
            def __init__(self, chosen_port: int) -> None:
                self._port = chosen_port
                self.closed = False

            def setsockopt(self, *_args: Any) -> None:
                pass

            def bind(self, _addr: Any) -> None:
                pass

            def getsockname(self) -> tuple[str, int]:
                return ("127.0.0.1", self._port)

            def close(self) -> None:
                self.closed = True

        created_fakes: list[_FakeSock] = []

        def _fake_socket(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                f = _FakeSock(18991)  # excluded!
            else:
                f = _FakeSock(18992)  # allowed!
            created_fakes.append(f)
            return f

        with patch("bench.harness.engine_manager.is_port_free", return_value=False):
            with patch("bench.harness.engine_manager.socket.socket", side_effect=_fake_socket):
                chosen = pick_free_port(
                    "127.0.0.1",
                    preferred_port=18110,
                    default_port=18110,
                    exclude={18991},
                    allow_fallback=True,
                )
        self.assertEqual(chosen, 18992)
        self.assertEqual(len(created_fakes), 2)
        self.assertTrue(all(f.closed for f in created_fakes))
        self.assertIsNotNone(real_socket)

    def test_terminate_process_group_kills_sigterm_ignoring_child_after_leader_exits(self) -> None:
        """Parent session leader exits immediately on SIGTERM while child ignores SIGTERM; pgid must be killed."""
        child_code = (
            "import os, signal, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print(os.getpid(), flush=True); "
            "time.sleep(120)"
        )
        parent_code = (
            "import subprocess, sys, time; "
            f"c = subprocess.Popen([sys.executable, '-c', {child_code!r}], stdout=subprocess.PIPE, text=True); "
            "print(c.stdout.readline().strip(), flush=True); "
            "time.sleep(120)"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", parent_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
        try:
            assert proc.stdout is not None
            child_pid_line = proc.stdout.readline().strip()
            self.assertTrue(child_pid_line.isdigit(), f"Expected child PID, got {child_pid_line!r}")
            child_pid = int(child_pid_line)
            pgid = os.getpgid(proc.pid)
            self.assertEqual(pgid, proc.pid)
            self.assertTrue(_pgid_alive(pgid))

            t0 = time.monotonic()
            _terminate_process_group(proc, timeout_s=0.25)
            elapsed = time.monotonic() - t0

            self.assertLess(elapsed, 5.0)
            self.assertIsNotNone(proc.poll())
            self.assertFalse(_pgid_alive(pgid), f"Process group {pgid} survived _terminate_process_group!")
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass

    def test_engine_manager_stop_all_polls_gpu_release_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mgr = EngineManager(run_dir, gpu_index=0)
            self.assertIsNone(mgr.gpu_memory_utilization)
            self.assertEqual(mgr.max_num_seqs, 48)
            parsed = harness_cli.build_parser().parse_args(["run", str(run_dir)])
            self.assertIsNone(parsed.gpu_memory_utilization)
            self.assertEqual(parsed.max_num_seqs, 48)
            mgr.gpu_info = {
                "gpu_index": 0,
                "gpu_uuid": "GPU-TEST-UUID-0",
                "gpu_name": "NVIDIA A800-SXM4-80GB",
                "memory_used_mib": 120,
            }
            gpu_sequence = [
                {0: {"gpu_index": 0, "gpu_uuid": "GPU-TEST-UUID-0", "memory_used_mib": 18400}},
                {0: {"gpu_index": 0, "gpu_uuid": "GPU-TEST-UUID-0", "memory_used_mib": 180}},
            ]
            with patch("bench.harness.engine_manager.query_gpus", side_effect=gpu_sequence) as mock_q:
                res1 = mgr.stop_all()
                self.assertEqual(mock_q.call_count, 2)
                self.assertEqual(res1["gpu_memory_used_after_mib"], 180)
                self.assertTrue((run_dir / "service-cleanup.json").is_file())

                # Second call (e.g. from atexit) must be an instant no-op returning cached cleanup result
                res2 = mgr.stop_all()
                self.assertEqual(mock_q.call_count, 2)
                self.assertEqual(res2, res1)

    def test_orchestrator_failure_cleans_workspaces_nonblocking_and_grade_error_sets_score_none(self) -> None:
        class _FailStage1Plugin(BenchmarkPlugin):
            family = "bfcl"

            def __init__(self) -> None:
                self.cleaned: list[str] = []

            def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
                (workdir / "rootfs_heavy").mkdir(parents=True, exist_ok=True)
                if case_id == "boom_case":
                    raise RuntimeError("prepare boom")
                return {"ok": True}

            def run_online(self, *args: Any, **kwargs: Any) -> OnlineRunResult:
                raise NotImplementedError

            def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
                raise RuntimeError("grader crashed")

            def cleanup(self, case_id: str, workdir: Path) -> dict[str, Any]:
                self.cleaned.append(case_id)
                marker = workdir / "rootfs_heavy"
                if marker.exists():
                    marker.rmdir()
                return {"cleaned": True}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arrivals_csv = root / "arrivals.csv"
            rows = [
                ArrivalRow(1, "seq_0001", 0.0, "bfcl", "ok_case_1", "normal", 1, 1.0, None, "TEST"),
                ArrivalRow(2, "seq_0002", 0.1, "bfcl", "boom_case", "urgent", 1, 1.0, None, "TEST"),
            ]
            write_arrivals_csv(arrivals_csv, rows)
            plugin = _FailStage1Plugin()

            with self.assertRaises(RuntimeError):
                run_benchmark(
                    root / "failed_stage1_run",
                    arrivals_csv=arrivals_csv,
                    prepare_workers=1,
                    cleanup_workspaces=True,
                    plugin_getter=lambda _fam: plugin,
                )
            # Every task whose workdir was created before the failure MUST have been cleaned up!
            self.assertIn("ok_case_1", plugin.cleaned)
            self.assertFalse((root / "failed_stage1_run/tasks/seq_0001/rootfs_heavy").exists())

            # Stage 3 fallback GradeResult on exception must set score=None (not 0.0!)
            grade_root = root / "grade_err_tasks"
            (grade_root / "seq_0001").mkdir(parents=True, exist_ok=True)
            _stage3_grade_and_cleanup(
                [rows[0]],
                grade_root,
                lambda _fam: plugin,
                max_workers=1,
                cleanup_workspaces=False,
            )
            saved_grade = json.loads((grade_root / "seq_0001/grade-result.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_grade["grade_status"], "error")
            self.assertIsNone(saved_grade["score"])
            self.assertFalse(saved_grade["passed"])

            # Stage 3b BaseException (e.g. SystemExit(143) from SIGTERM) must also run _best_effort_cleanup_workspaces!
            class _Stage3AbortPlugin(BenchmarkPlugin):
                family = "swe"

                def __init__(self) -> None:
                    self.cleaned: list[str] = []

                def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
                    (workdir / "rootfs_stage3").mkdir(parents=True, exist_ok=True)
                    return {"ok": True}

                def run_online(self, run_task_id: str, case_id: str, priority: str, workdir: Path, gateway_url: str, timeout_s: float = 1800.0) -> OnlineRunResult:
                    t0 = time.monotonic_ns()
                    return OnlineRunResult(
                        run_task_id=run_task_id,
                        benchmark=self.family,
                        case_id=case_id,
                        priority=priority,
                        status="completed",
                        online_start_ns=t0,
                        agent_start_ns=t0,
                        agent_end_ns=t0 + 1000,
                        online_end_ns=t0 + 2000,
                    )

                def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
                    raise SystemExit(143)

                def cleanup(self, case_id: str, workdir: Path) -> dict[str, Any]:
                    self.cleaned.append(case_id)
                    marker = workdir / "rootfs_stage3"
                    if marker.exists():
                        marker.rmdir()
                    return {"cleaned": True}

            stage3_arrivals = root / "stage3_arrivals.csv"
            write_arrivals_csv(
                stage3_arrivals,
                [ArrivalRow(1, "seq_0001", 0.0, "swe", "swe_case_1", "urgent", 1, 1.0, None, "TEST")],
            )
            stage3_plugin = _Stage3AbortPlugin()
            with patch("bench.harness.orchestrator._post_json", return_value=(200, '{"ok":true}')):
                with self.assertRaises(SystemExit) as se_ctx:
                    run_benchmark(
                        root / "aborted_stage3_run",
                        arrivals_csv=stage3_arrivals,
                        external_gateway_url="http://127.0.0.1:18110",
                        cleanup_workspaces=True,
                        plugin_getter=lambda _fam: stage3_plugin,
                    )
                self.assertEqual(se_ctx.exception.code, 143)
            self.assertEqual(stage3_plugin.cleaned, ["swe_case_1"])
            self.assertFalse((root / "aborted_stage3_run/tasks/seq_0001/rootfs_stage3").exists())

    def test_cli_cmd_run_installs_and_restores_sigterm_handler(self) -> None:
        sentinel_prev = signal.getsignal(signal.SIGTERM)

        def _trigger_sigterm(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            os.kill(os.getpid(), signal.SIGTERM)
            return {}

        with tempfile.TemporaryDirectory() as tmp:
            with patch("bench.harness.cli.run_benchmark", side_effect=_trigger_sigterm):
                with self.assertRaises(SystemExit) as ctx:
                    harness_cli.main(["run", "--run-dir", tmp, "--scenario", "SMOKE4"])
                self.assertEqual(ctx.exception.code, 143)
        self.assertEqual(signal.getsignal(signal.SIGTERM), sentinel_prev)


class TestTwoPassMatchingFallbackTraceAndStrictAudit(unittest.TestCase):
    """Tests two-pass Gateway request matching, orphan worker step resilience, and strict audit_passed."""

    def test_two_pass_gateway_matching_and_fallback_waveform_with_unowned_worker_steps(self) -> None:
        """Turn 1 fails locally before Gateway; Turn 2 reaches Gateway (client timeout) + orphan worker ID."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            origin_ns = 5_000_000_000_000
            planned_ns = origin_ns
            submitted_ns = origin_ns + 1_000_000
            online_start_ns = origin_ns + 2_000_000
            agent_start_ns = origin_ns + 3_000_000

            # Turn 1: local failure before reaching Gateway (synthetic ID bfcl-local-fail-1)
            t1_start = origin_ns + 10_000_000
            t1_end = origin_ns + 15_000_000

            # Turn 2: reaches Gateway (chatcmpl-real-2), client times out early with synthetic ID bfcl-timeout-2,
            # while worker decode step finishes slightly AFTER client disconnect!
            t2_c_start = origin_ns + 30_000_000
            t2_gw_arr = origin_ns + 32_000_000
            t2_gw_fwd = origin_ns + 35_000_000
            t2_srv_arr = origin_ns + 36_000_000
            t2_c_end = origin_ns + 60_000_000        # client disconnects/times out at +60ms
            agent_end_ns = origin_ns + 61_000_000
            online_end_ns = origin_ns + 62_000_000   # task online_end_ns is +62ms
            t2_w_before = origin_ns + 55_000_000
            t2_w_at = origin_ns + 75_000_000         # worker decode finishes at +75ms (> online_end_ns!)
            t2_srv_end = origin_ns + 76_000_000
            t2_gw_end = origin_ns + 77_000_000

            rows = [
                ArrivalRow(
                    seq_id=1,
                    run_task_id="seq_0001",
                    offset_s=0.0,
                    benchmark="bfcl",
                    case_id="multi_turn_base_108",
                    priority="urgent",
                    is_scored=1,
                    solo_agent_s=2.0,
                    scenario_tag="M3:U1",
                )
            ]
            write_arrivals_csv(run_dir / FILE_ARRIVALS_CSV, rows)
            atomic_write_json(
                run_dir / FILE_RUN_CONFIG_JSON,
                {"policy_spec": "noop", "scenario": "M3", "expose_benchmark_hint": False},
            )
            atomic_write_json(
                run_dir / FILE_RUN_START_JSON,
                {"monotonic_ns": origin_ns, "wall_time_ns": 1_795_000_000_000_000_000},
            )
            atomic_write_json(
                run_dir / FILE_RUN_END_JSON,
                {"monotonic_ns": origin_ns + SEC_NS, "wall_time_ns": 1_795_000_001_000_000_000},
            )
            atomic_write_json(
                run_dir / "dispatch-windows.json",
                [
                    {
                        "seq_id": 1,
                        "run_task_id": "seq_0001",
                        "benchmark": "bfcl",
                        "case_id": "multi_turn_base_108",
                        "priority": "urgent",
                        "offset_s": 0.0,
                        "planned_ns": planned_ns,
                        "submitted_ns": submitted_ns,
                        "online_start_ns": online_start_ns,
                        "agent_start_ns": agent_start_ns,
                        "agent_end_ns": agent_end_ns,
                        "online_end_ns": online_end_ns,
                        "status": "timeout",
                    }
                ],
            )

            tdir = run_dir / "tasks/seq_0001"
            tdir.mkdir(parents=True, exist_ok=True)
            ores = OnlineRunResult(
                run_task_id="seq_0001",
                benchmark="bfcl",
                case_id="multi_turn_base_108",
                priority="urgent",
                status="timeout",
                online_start_ns=online_start_ns,
                agent_start_ns=agent_start_ns,
                agent_end_ns=agent_end_ns,
                online_end_ns=online_end_ns,
                requests=[
                    RequestSpan(
                        request_id="bfcl-local-fail-1",
                        role="agent",
                        turn=1,
                        start_ns=t1_start,
                        end_ns=t1_end,
                        input_tokens=0,
                        output_tokens=0,
                        status="error",
                    ),
                    RequestSpan(
                        request_id="bfcl-timeout-2",
                        role="agent",
                        turn=2,
                        start_ns=t2_c_start,
                        end_ns=t2_c_end,
                        input_tokens=80,
                        output_tokens=15,
                        status="timeout",
                    ),
                ],
                error="Client read timeout on turn 2",
            )
            atomic_write_json(tdir / "online-result.json", ores.to_dict())
            atomic_write_json(
                tdir / "grade-result.json",
                GradeResult(
                    run_task_id="seq_0001",
                    benchmark="bfcl",
                    case_id="multi_turn_base_108",
                    grade_status="ungraded",
                    score=None,
                    passed=False,
                    grade_start_ns=origin_ns + 2 * SEC_NS,
                    grade_end_ns=origin_ns + 2 * SEC_NS + 100_000,
                ).to_dict(),
            )

            (run_dir / FILE_GATEWAY_TASKS_JSONL).write_text(
                json.dumps(
                    {
                        "event": "task_start",
                        "run_task_id": "seq_0001",
                        "priority": "urgent",
                        "submitted_ns": submitted_ns,
                        "benchmark": None,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (run_dir / FILE_GATEWAY_REQUESTS_JSONL).write_text(
                json.dumps(
                    {
                        "run_task_id": "seq_0001",
                        "priority": "urgent",
                        "role": "agent",
                        "turn_index": 1,
                        "request_id": "chatcmpl-real-2",
                        "streamed": True,
                        "http_status": 200,
                        "gateway_arrival_ns": t2_gw_arr,
                        "gateway_forward_ns": t2_gw_fwd,
                        "gateway_first_byte_ns": t2_w_before,
                        "gateway_end_ns": t2_gw_end,
                        "gateway_hold_ms": 3.0,
                        "prompt_tokens": 80,
                        "completion_tokens": 15,
                        "error": None,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (run_dir / FILE_VLLM_HTTP_JSONL).write_text(
                json.dumps(
                    {
                        "order": 1,
                        "server_arrival_ns": t2_srv_arr,
                        "server_dispatch_ns": t2_srv_arr + 10_000,
                        "server_end_ns": t2_srv_end,
                        "http_status": 200,
                        "streamed": True,
                        "request_id": "chatcmpl-real-2",
                        "usage": {"prompt_tokens": 80, "completion_tokens": 15, "total_tokens": 95},
                        "metrics": {"queue_time_ms": 1.0, "time_to_first_token_ms": 5.0, "mean_itl_ms": 1.1},
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            # Include BOTH the real worker step (finishing after online_end_ns) AND an unowned orphan request step!
            worker_steps = [
                {
                    "step": 1,
                    "before_ns": t2_w_before,
                    "at_ns": t2_w_at,
                    "tokens_by_request": {
                        "chatcmpl-real-2-deadbeef": 95,
                        "chatcmpl-orphan-999-cafebabe": 40,
                    },
                    "prefill_by_request": {
                        "chatcmpl-real-2-deadbeef": 80,
                        "chatcmpl-orphan-999-cafebabe": 40,
                    },
                    "new_requests": {
                        "chatcmpl-real-2-deadbeef": {"prompt_length": 80, "computed_before": 0},
                        "chatcmpl-orphan-999-cafebabe": {"prompt_length": 40, "computed_before": 0},
                    },
                },
                {
                    "step": 2,
                    "before_ns": t2_w_at + 100_000,
                    "at_ns": t2_w_at + 50_000_000,  # purely orphan step outside task window!
                    "tokens_by_request": {"chatcmpl-orphan-999-cafebabe": 1},
                    "prefill_by_request": {"chatcmpl-orphan-999-cafebabe": 0},
                },
            ]
            (run_dir / FILE_VLLM_WORKER_JSONL).write_text(
                "\n".join(json.dumps(s) for s in worker_steps) + "\n",
                encoding="utf-8",
            )
            _write_prom(run_dir / "metrics-initial.prom", 0, 0, 0)
            _write_prom(run_dir / "metrics-final.prom", 80, 15, 1)

            evaluate_run(run_dir)
            obs = json.loads((run_dir / FILE_OBSERVATIONS_JSON).read_text(encoding="utf-8"))
            audit = json.loads((run_dir / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))

            # Verify Turn 1 did NOT steal Turn 2's Gateway record!
            self.assertEqual(len(obs["requests"]), 2)
            req_t1, req_t2 = obs["requests"][0], obs["requests"][1]
            self.assertEqual(req_t1["turn"], 1)
            self.assertEqual(req_t1["request_id"], "bfcl-local-fail-1")
            self.assertIsNone(req_t1["gateway_arrival_ns"])
            self.assertIsNone(req_t1["server_arrival_ns"])

            # Verify Turn 2 adopted chatcmpl-real-2 and reconciled with Gateway + vLLM HTTP + Worker!
            self.assertEqual(req_t2["turn"], 2)
            self.assertEqual(req_t2["request_id"], "chatcmpl-real-2")
            self.assertEqual(req_t2["gateway_arrival_ns"], t2_gw_arr)
            self.assertEqual(req_t2["server_arrival_ns"], t2_srv_arr)
            self.assertEqual(req_t2["server_end_ns"], t2_srv_end)
            self.assertNotIn("chatcmpl-real-2", audit["unattributed_worker_request_ids"])
            self.assertIn("chatcmpl-orphan-999", audit["unattributed_worker_request_ids"])

            # Verify task envelope end_ns expanded to cover worker decode step at_ns!
            self.assertGreaterEqual(obs["tasks"][0]["end_ns"], t2_w_at)

            # Verify _build_fallback_trace AND render_benchmark_waveform succeed without ValueError!
            render_waveform, service_metrics, _ = _ensure_legacy_waveform_imports()
            fb_trace, _, _, _ = _build_fallback_trace(
                run_dir, obs, SEC_NS, service_metrics, render_waveform
            )
            self.assertEqual(len(fb_trace["tasks"]), 1)

            wf_out = render_benchmark_waveform(run_dir, window_s=0.5)
            self.assertTrue(wf_out["canonical_html"].is_file())
            wf_trace = json.loads(wf_out["canonical_trace_json"].read_text(encoding="utf-8"))
            worker_cats = {
                e["category"]
                for e in wf_trace["tasks"][0]["events"]
                if e.get("track") == "vLLM worker"
            }
            self.assertIn("prefill", worker_cats)
            self.assertIn("decode", worker_cats)

    def test_strict_audit_fails_on_monotonic_violation_or_benchmark_leak_or_request_case_id_leak(self) -> None:
        # Case A: monotonic_chain_violations non-empty -> audit_passed MUST be False
        with tempfile.TemporaryDirectory() as tmp_a:
            run_a = Path(tmp_a)
            _populate_synthetic_run(
                run_a,
                [
                    {
                        "offset_s": 0.0,
                        "benchmark": "bfcl",
                        "case_id": "irrelevance_135",
                        "priority": "urgent",
                        "solo_agent_s": 2.0,
                        "t_load_s": 2.0,
                        "passed": True,
                    }
                ],
            )
            ores_path = run_a / "tasks/seq_0001/online-result.json"
            ores = json.loads(ores_path.read_text(encoding="utf-8"))
            # Corrupt agent_start_ns < online_start_ns
            ores["agent_start_ns"] = ores["online_start_ns"] - 500_000
            atomic_write_json(ores_path, ores)

            slo_a = evaluate_run(run_a)
            audit_a = json.loads((run_a / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertGreater(len(audit_a["monotonic_chain_violations"]), 0)
            self.assertFalse(audit_a["audit_passed"])
            self.assertFalse(slo_a["audit_passed"])

        # Case B: gateway-tasks.jsonl leaks benchmark when expose_benchmark_hint=False -> audit_passed MUST be False
        with tempfile.TemporaryDirectory() as tmp_b:
            run_b = Path(tmp_b)
            _populate_synthetic_run(
                run_b,
                [
                    {
                        "offset_s": 0.0,
                        "benchmark": "bfcl",
                        "case_id": "irrelevance_135",
                        "priority": "urgent",
                        "solo_agent_s": 2.0,
                        "t_load_s": 2.0,
                        "passed": True,
                    }
                ],
            )
            gw_tasks_path = run_b / FILE_GATEWAY_TASKS_JSONL
            lines = [json.loads(x) for x in gw_tasks_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            lines[0]["benchmark"] = "bfcl"
            gw_tasks_path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

            slo_b = evaluate_run(run_b)
            audit_b = json.loads((run_b / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertFalse(audit_b["privacy_boundary_verified"])
            self.assertTrue(any("benchmark" in v for v in audit_b["privacy_violations"]))
            self.assertFalse(audit_b["audit_passed"])
            self.assertFalse(slo_b["audit_passed"])

        # Case C: gateway-requests.jsonl leaks case_id inside request_id -> audit_passed MUST be False
        with tempfile.TemporaryDirectory() as tmp_c:
            run_c = Path(tmp_c)
            _populate_synthetic_run(
                run_c,
                [
                    {
                        "offset_s": 0.0,
                        "benchmark": "bfcl",
                        "case_id": "irrelevance_135",
                        "priority": "urgent",
                        "solo_agent_s": 2.0,
                        "t_load_s": 2.0,
                        "passed": True,
                    }
                ],
            )
            leaked_rid = "chatcmpl-irrelevance_135-0001"
            for p_file in (FILE_GATEWAY_REQUESTS_JSONL, FILE_VLLM_HTTP_JSONL, FILE_VLLM_WORKER_JSONL):
                txt = (run_c / p_file).read_text(encoding="utf-8").replace("chatcmpl-syn-0001", leaked_rid)
                (run_c / p_file).write_text(txt, encoding="utf-8")
            ores_c_path = run_c / "tasks/seq_0001/online-result.json"
            ores_c = json.loads(ores_c_path.read_text(encoding="utf-8"))
            ores_c["requests"][0]["request_id"] = leaked_rid
            atomic_write_json(ores_c_path, ores_c)

            slo_c = evaluate_run(run_c)
            audit_c = json.loads((run_c / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertFalse(audit_c["privacy_boundary_verified"])
            self.assertTrue(any("irrelevance_135" in v for v in audit_c["privacy_violations"]))
            self.assertFalse(audit_c["audit_passed"])
            self.assertFalse(slo_c["audit_passed"])


if __name__ == "__main__":
    unittest.main()
