"""Checklist #5: Plugin contracts and full Mock E2E pipeline (prepare -> online -> stop SUT -> grade -> evaluate -> waveform)."""
from __future__ import annotations

import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
import unittest
from unittest.mock import patch

import httpx

from bench.contracts import (
    ALL_FAMILIES,
    DEFAULT_MODEL_ID,
    FILE_DATA_AUDIT_JSON,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_GATEWAY_TASKS_JSONL,
    FILE_OBSERVATIONS_JSON,
    FILE_SLO_REPORT_JSON,
    HDR_TASK_ID,
    HDR_TASK_PRIORITY,
    HDR_TASK_ROLE,
    ROUTE_CHAT_COMPLETIONS,
    ROUTE_TOKENIZE,
    WAVEFORM_LEGACY_DIR,
    ArrivalRow,
    BenchmarkPlugin,
    GradeResult,
    OnlineRunResult,
    RequestSpan,
    StageSpan,
    ToolSpan,
    atomic_write_json,
)
from bench.harness.engine_manager import EngineManager
from bench.harness.orchestrator import run_benchmark
from bench.harness.scenario_builder import write_arrivals_csv
from bench.plugins import (
    BFCLPlugin,
    HotpotQAPlugin,
    HotpotQAStubPlugin,
    SABPlugin,
    SWEPlugin,
    TACPlugin,
    TACStubPlugin,
    TauPlugin,
    get_plugin,
    list_plugins,
)
from bench.plugins.registry import UnknownBenchmarkError
from tests.mock_vllm import MockVLLMBackend, find_ephemeral_port


def _is_tcp_listening(host: str, port: int) -> bool:
    """Return True iff a live TCP listener accepts connections on (host, port)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.3)
        return probe.connect_ex((host, port)) == 0


class _MockBackedEngineManager(EngineManager):
    """Subclasses real EngineManager: replaces GPU vLLM with MockVLLMBackend while running REAL Gateway subprocess!"""

    active_instances: list["_MockBackedEngineManager"] = []

    def __init__(self, run_dir: Path, **kwargs: Any) -> None:
        super().__init__(run_dir, **kwargs)
        self.mock_vllm = MockVLLMBackend(self.run_dir, model_id=self.model_id)
        self.started = False
        self.stopped = False
        _MockBackedEngineManager.active_instances.append(self)

    def start_all(self) -> None:
        self.vllm_port = find_ephemeral_port(self.vllm_host)
        self.gateway_port = find_ephemeral_port(self.gateway_host)
        while self.gateway_port == self.vllm_port:
            self.gateway_port = find_ephemeral_port(self.gateway_host)
        self.mock_vllm.start(port=self.vllm_port)
        try:
            # Launch the REAL Layer 2 Gateway CLI subprocess (`python -m bench.gateway.cli serve`)!
            self.start_gateway()
            self.started = True
        except Exception:
            self.stop_all()
            raise

    def stop_all(self) -> dict[str, Any]:
        self.mock_vllm.stop()
        res = super().stop_all()
        self.stopped = True
        return res


class _StageLifecyclePlugin(BenchmarkPlugin):
    """Multi-turn streaming + non-streaming + tokenize + user_simulator plugin verifying strict stage isolation."""

    family = "tau"

    def __init__(self) -> None:
        self.prepare_calls: list[tuple[str, bool]] = []
        self.grade_calls: list[tuple[str, bool, bool]] = []
        self.cleanup_calls: list[str] = []

    def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
        # Stage 1 MUST execute BEFORE EngineManager.start_all() launches Gateway or vLLM!
        sut_started = any(inst.started for inst in _MockBackedEngineManager.active_instances)
        self.prepare_calls.append((case_id, sut_started))
        if sut_started:
            raise AssertionError("Stage 1 prepare() was called AFTER SUT started!")
        (workdir / "sandbox_rootfs").mkdir(parents=True, exist_ok=True)
        (workdir / "sandbox_rootfs/heavy.bin").write_bytes(b"x" * 64)
        meta = {"case_id": case_id, "prepared": True}
        atomic_write_json(workdir / "prepare-meta.json", meta)
        return meta

    def run_online(
        self,
        run_task_id: str,
        case_id: str,
        priority: str,
        workdir: Path,
        gateway_url: str,
        timeout_s: float = 60.0,
    ) -> OnlineRunResult:
        if not (workdir / "prepare-meta.json").is_file():
            raise RuntimeError("Workdir was not prepared before run_online()")
        if case_id == "sim_timeout_case":
            raise TimeoutError("Simulated online agent timeout")

        online_start_ns = time.monotonic_ns()
        reqs: list[RequestSpan] = []
        tools: list[ToolSpan] = []
        events: list[StageSpan] = []

        with httpx.Client(base_url=gateway_url.rstrip("/"), trust_env=False, timeout=15.0) as client:
            # 1. /tokenize call
            t0 = time.monotonic_ns()
            tok_resp = client.post(
                ROUTE_TOKENIZE,
                headers={HDR_TASK_ID: run_task_id, HDR_TASK_PRIORITY: priority, HDR_TASK_ROLE: "agent"},
                json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": f"Task {case_id}"}]},
            )
            tok_resp.raise_for_status()
            t1 = time.monotonic_ns()
            events.append(StageSpan(label="输入分词", category="tokenize", start_ns=t0, end_ns=t1))

            agent_start_ns = time.monotonic_ns()

            # 2. Turn 1: Streaming SSE call as 'agent'
            c1_start = time.monotonic_ns()
            first_tok_ns: int | None = None
            rid1 = ""
            usage1: dict[str, Any] = {}
            metrics1: dict[str, Any] = {}
            with client.stream(
                "POST",
                ROUTE_CHAT_COMPLETIONS,
                headers={HDR_TASK_ID: run_task_id, HDR_TASK_PRIORITY: priority, HDR_TASK_ROLE: "agent"},
                json={
                    "model": DEFAULT_MODEL_ID,
                    "messages": [{"role": "user", "content": f"Solve {case_id} turn 1"}],
                    "stream": True,
                },
            ) as r1:
                r1.raise_for_status()
                raw1 = b"".join(r1.iter_bytes())
                for line in raw1.splitlines():
                    s = line.strip()
                    if s.startswith(b"data:") and s[5:].strip() not in (b"", b"[DONE]"):
                        obj = json.loads(s[5:].strip())
                        rid1 = obj.get("id") or rid1
                        if obj.get("usage"):
                            usage1 = obj["usage"]
                        if obj.get("metrics"):
                            metrics1 = obj["metrics"]
                        if first_tok_ns is None and obj.get("choices"):
                            first_tok_ns = time.monotonic_ns()
            c1_end = time.monotonic_ns()
            if first_tok_ns is not None:
                first_tok_ns = max(c1_start, min(first_tok_ns, c1_end))
            reqs.append(
                RequestSpan(
                    request_id=rid1,
                    role="agent",
                    turn=1,
                    start_ns=c1_start,
                    end_ns=c1_end,
                    input_tokens=int(usage1["prompt_tokens"]),
                    output_tokens=int(usage1["completion_tokens"]),
                    first_token_ns=first_tok_ns,
                    server_metrics=metrics1,
                    status="completed",
                )
            )

            # 3. Simulated blocking tool call
            tool_start = time.monotonic_ns()
            time.sleep(0.005)
            tool_end = time.monotonic_ns()
            tools.append(
                ToolSpan(
                    name="lookup_order",
                    role="agent",
                    start_ns=tool_start,
                    end_ns=tool_end,
                    blocking=True,
                    status="ok",
                )
            )

            # 4. Turn 2: Non-streaming call as 'user_simulator'
            c2_start = time.monotonic_ns()
            r2 = client.post(
                ROUTE_CHAT_COMPLETIONS,
                headers={
                    HDR_TASK_ID: run_task_id,
                    HDR_TASK_PRIORITY: priority,
                    HDR_TASK_ROLE: "user_simulator",
                },
                json={
                    "model": DEFAULT_MODEL_ID,
                    "messages": [{"role": "user", "content": f"User simulator reply {case_id}"}],
                    "stream": False,
                },
            )
            r2.raise_for_status()
            c2_end = time.monotonic_ns()
            b2 = r2.json()
            reqs.append(
                RequestSpan(
                    request_id=b2["id"],
                    role="user_simulator",
                    turn=2,
                    start_ns=c2_start,
                    end_ns=c2_end,
                    input_tokens=int(b2["usage"]["prompt_tokens"]),
                    output_tokens=int(b2["usage"]["completion_tokens"]),
                    server_metrics=dict(b2.get("metrics") or {}),
                    status="completed",
                )
            )

            agent_end_ns = time.monotonic_ns()

        online_end_ns = time.monotonic_ns()
        atomic_write_json(workdir / "trajectory.json", {"case_id": case_id, "turns": 2})
        res = OnlineRunResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=case_id,
            priority=priority,
            status="completed",
            online_start_ns=online_start_ns,
            agent_start_ns=agent_start_ns,
            agent_end_ns=agent_end_ns,
            online_end_ns=online_end_ns,
            requests=reqs,
            tools=tools,
            events=events,
        )
        atomic_write_json(workdir / "online-result.json", res.to_dict())
        return res

    def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
        # Stage 3b MUST execute ONLY AFTER EngineManager.stop_all() has shut down Gateway & vLLM!
        inst = _MockBackedEngineManager.active_instances[-1]
        gw_dead = inst.gateway_proc is not None and inst.gateway_proc.poll() is not None
        gw_closed = gw_dead and not _is_tcp_listening(inst.gateway_host, inst.gateway_port)
        vllm_closed = not _is_tcp_listening(inst.vllm_host, inst.vllm_port)
        self.grade_calls.append((run_task_id, inst.stopped, gw_closed and vllm_closed))
        if not inst.stopped or not gw_closed or not vllm_closed:
            raise AssertionError(
                f"SUT was NOT stopped before offline grade()! stopped={inst.stopped}, "
                f"gw_closed={gw_closed}, vllm_closed={vllm_closed}"
            )

        g0 = time.monotonic_ns()
        ores = json.loads((workdir / "online-result.json").read_text(encoding="utf-8"))
        if ores.get("status") != "completed":
            g1 = time.monotonic_ns()
            res = GradeResult(
                run_task_id=run_task_id,
                benchmark=self.family,
                case_id=case_id,
                grade_status="ungraded",
                score=None,
                passed=False,
                grade_start_ns=g0,
                grade_end_ns=g1,
                error=ores.get("error"),
            )
        else:
            passed = case_id != "fail_grade_case"
            g1 = time.monotonic_ns()
            res = GradeResult(
                run_task_id=run_task_id,
                benchmark=self.family,
                case_id=case_id,
                grade_status="graded",
                score=1.0 if passed else 0.0,
                passed=passed,
                grade_start_ns=g0,
                grade_end_ns=g1,
            )
        atomic_write_json(workdir / "grade-result.json", res.to_dict())
        return res

    def cleanup(self, case_id: str, workdir: Path) -> dict[str, Any]:
        import shutil

        self.cleanup_calls.append(case_id)
        rootfs = workdir / "sandbox_rootfs"
        if rootfs.exists():
            shutil.rmtree(rootfs)
        return {"cleaned": not rootfs.exists()}


class TestPluginContractsAndMockE2E(unittest.TestCase):
    """End-to-end verification of plugin contracts, 3-stage SUT isolation, and real BFCLPlugin."""

    def test_plugin_registry_stubs_and_input_guards(self) -> None:
        plugins = list_plugins()
        self.assertEqual(set(plugins.keys()), set(ALL_FAMILIES))
        for fam, plugin in plugins.items():
            self.assertIsInstance(plugin, BenchmarkPlugin)
            self.assertEqual(plugin.family, fam)

        with self.assertRaises(UnknownBenchmarkError):
            get_plugin("nonexistent_benchmark")

        # Legacy stub plugins must raise NotImplementedError on prepare/run_online/grade
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            for stub in (HotpotQAStubPlugin(), TACStubPlugin()):
                with self.assertRaises(NotImplementedError):
                    stub.prepare("1", wdir)
                with self.assertRaises(NotImplementedError):
                    stub.run_online("seq_0001", "1", "normal", wdir, "http://127.0.0.1:18110")
                with self.assertRaises(NotImplementedError):
                    stub.grade("seq_0001", "1", wdir)
                self.assertTrue(stub.cleanup("1", wdir)["cleaned"])

            # Active plugins must validate priority, run_task_id, and unprepared workdir
            for active in (BFCLPlugin(), SWEPlugin(), SABPlugin(), TauPlugin(), TACPlugin(), HotpotQAPlugin()):
                with self.assertRaises(ValueError):
                    active.run_online("seq_0001", "1", "invalid_prio", wdir, "http://127.0.0.1:18110")
                with self.assertRaises(ValueError):
                    active.run_online("   ", "1", "urgent", wdir, "http://127.0.0.1:18110")
                with self.assertRaises(RuntimeError):
                    active.run_online("seq_0001", "17", "urgent", wdir / "unprepared", "http://127.0.0.1:18110")

            # BFCL & Tau offline prepare validation and ungraded fallback
            bfcl = BFCLPlugin()
            with self.assertRaises(ValueError):
                bfcl.prepare("web_search_0", wdir / "bfcl_bad_cat")
            with self.assertRaises(ValueError):
                bfcl.prepare("irrelevance_999999", wdir / "bfcl_missing")

            tau = TauPlugin()
            with self.assertRaises(ValueError):
                tau.prepare("999999", wdir / "tau_missing")
            tau_meta = tau.prepare("17", wdir / "tau_ok")
            self.assertEqual(tau_meta["case_id"], "17")
            tau_ungraded = tau.grade("seq_0001", "17", wdir / "tau_ok")
            self.assertEqual(tau_ungraded.grade_status, "ungraded")
            self.assertFalse(tau_ungraded.passed)

            hp = HotpotQAPlugin()
            with self.assertRaises(ValueError):
                hp.prepare("nonexistent_hotpot_id_999", wdir / "hp_missing")
            hp_meta = hp.prepare("5a8b57f25542995d1e6f1371", wdir / "hp_ok")
            self.assertEqual(hp_meta["case_id"], "5a8b57f25542995d1e6f1371")
            hp_ungraded = hp.grade("seq_0001", "5a8b57f25542995d1e6f1371", wdir / "hp_ok")
            self.assertEqual(hp_ungraded.grade_status, "ungraded")
            self.assertFalse(hp_ungraded.passed)

    def test_mock_e2e_stage_separation_with_real_gateway_subprocess_and_slow_policy(self) -> None:
        _MockBackedEngineManager.active_instances.clear()
        plugin = _StageLifecyclePlugin()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "e2e_lifecycle_run"
            arrivals_csv = root / "arrivals.csv"

            # Include duplicate case_id ('case_alpha' twice), failed grade urgent task, and timeout urgent task
            rows = [
                ArrivalRow(1, "seq_0001", 0.0, "tau", "case_alpha", "normal", 1, 5.0, None, "BG"),
                ArrivalRow(2, "seq_0002", 0.05, "tau", "case_alpha", "urgent", 1, 5.0, None, "M3:U1"),
                ArrivalRow(3, "seq_0003", 0.10, "tau", "fail_grade_case", "urgent", 1, 50.0, None, "M3:U2"),
                ArrivalRow(4, "seq_0004", 0.12, "tau", "sim_timeout_case", "urgent", 1, 50.0, None, "M3:U3"),
            ]
            write_arrivals_csv(arrivals_csv, rows)

            with patch("bench.harness.orchestrator.EngineManager", _MockBackedEngineManager):
                summary = run_benchmark(
                    run_dir,
                    arrivals_csv=arrivals_csv,
                    policy_spec="tests.mock_vllm:SlowPolicy",
                    expose_benchmark_hint=False,
                    cleanup_workspaces=True,
                    window_s=0.5,
                    plugin_getter=lambda _fam: plugin,
                )

            # 1. Stage 1 ran BEFORE SUT started; Stage 3b ran AFTER SUT stopped; workspaces cleaned!
            self.assertEqual(len(plugin.prepare_calls), 4)
            self.assertTrue(all(not started for _, started in plugin.prepare_calls))
            self.assertEqual(len(plugin.grade_calls), 4)
            self.assertTrue(all(stopped and ports_free for _, stopped, ports_free in plugin.grade_calls))
            self.assertEqual(len(plugin.cleanup_calls), 4)
            for r in rows:
                self.assertFalse((run_dir / "tasks" / r.run_task_id / "sandbox_rootfs").exists())

            # 2. Check Gateway subprocess trace records (SlowPolicy >= 45ms hold & zero privacy leaks)
            gw_reqs = [
                json.loads(line)
                for line in (run_dir / FILE_GATEWAY_REQUESTS_JSONL).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            # 3 non-timeout tasks * 2 turns each = 6 LLM requests
            self.assertEqual(len(gw_reqs), 6)
            roles_seen = {r["role"] for r in gw_reqs}
            self.assertEqual(roles_seen, {"agent", "user_simulator"})
            for r in gw_reqs:
                self.assertGreaterEqual(r["gateway_hold_ms"], 45.0)

            gw_tasks = [
                json.loads(line)
                for line in (run_dir / FILE_GATEWAY_TASKS_JSONL).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            # 4 task_start + 4 task_end = 8 lifecycle events (including timeout task via finally block!)
            self.assertEqual(len(gw_tasks), 8)
            end_by_tid = {r["run_task_id"]: r for r in gw_tasks if r["event"] == "task_end"}
            self.assertEqual(end_by_tid["seq_0004"]["status"], "timeout")

            # 3. Audit & SLO evaluation checks
            audit = json.loads((run_dir / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertTrue(audit["audit_passed"], f"Audit failed: {audit}")
            self.assertTrue(audit["four_way_id_match_http200"])
            self.assertTrue(audit["prometheus_counter_match"])
            self.assertTrue(audit["privacy_boundary_verified"])

            slo = json.loads((run_dir / FILE_SLO_REPORT_JSON).read_text(encoding="utf-8"))
            # 3 arrived urgent tasks: seq_0002 passed (~0.06x slowdown), seq_0003 failed grade, seq_0004 timed out
            self.assertEqual(slo["urgent"]["arrived_count"], 3)
            self.assertEqual(slo["urgent"]["passed_count"], 1)
            self.assertEqual(slo["urgent"]["failed_count"], 2)
            self.assertEqual(slo["urgent"]["slowdown"]["count"], 1)
            for item in slo["urgent"]["slo_attainment_details"]:
                self.assertEqual(item["met_count"], 1)
                self.assertEqual(item["arrived_urgent_count"], 3)
                self.assertAlmostEqual(item["attainment_rate"], round(1 / 3, 6), places=6)

            self.assertGreater(summary["normal_goodput_tasks_per_min"], 0.0)
            self.assertTrue(Path(summary["waveform_html"]).is_file())
            self.assertTrue(Path(summary["summary_md"]).is_file())

            # 4. Also exercise CLI `evaluate` and `render-waveform` commands against finished run_dir
            repo_root = Path(__file__).resolve().parents[1]
            eval_cli = subprocess.run(
                [sys.executable, "-m", "bench.harness.cli", "evaluate", "--run-dir", str(run_dir)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(json.loads(eval_cli.stdout)["audit_passed"])

            custom_html = root / "re_rendered.html"
            wave_cli = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "bench.harness.cli",
                    "render-waveform",
                    "--run-dir",
                    str(run_dir),
                    "--output",
                    str(custom_html),
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(custom_html.is_file())
            self.assertEqual(Path(json.loads(wave_cli.stdout)["html"]), custom_html.resolve())

    def test_real_bfcl_plugin_irrelevance_135_and_136_full_pipeline_e2e(self) -> None:
        """Full E2E using REAL BFCLPlugin (BFCL_PYTHON subprocess + official offline grader) + REAL Gateway."""
        _MockBackedEngineManager.active_instances.clear()
        real_bfcl = get_plugin("bfcl")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "bfcl_real_plugin_e2e"
            arrivals_csv = root / "bfcl_arrivals.csv"

            # seq_0001: irrelevance_135 (urgent) -> MockVLLM returns plain text -> official BFCL grades PASS
            # seq_0002: irrelevance_136 (urgent) -> MockVLLM returns tool_call -> official BFCL grades FAIL (score 0.0)
            # seq_0003: irrelevance_135 (normal, duplicate case_id!) -> grades PASS
            rows = [
                ArrivalRow(1, "seq_0001", 0.0, "bfcl", "irrelevance_135", "urgent", 1, 1.2083, None, "BFCL_E2E"),
                ArrivalRow(2, "seq_0002", 0.1, "bfcl", "irrelevance_136", "urgent", 1, 0.8682, None, "BFCL_E2E"),
                ArrivalRow(3, "seq_0003", 0.2, "bfcl", "irrelevance_135", "normal", 1, 1.2083, None, "BFCL_E2E"),
            ]
            write_arrivals_csv(arrivals_csv, rows)

            with patch("bench.harness.orchestrator.EngineManager", _MockBackedEngineManager):
                summary = run_benchmark(
                    run_dir,
                    arrivals_csv=arrivals_csv,
                    policy_spec="noop",
                    expose_benchmark_hint=False,
                    prepare_workers=2,
                    grade_workers=2,
                    plugin_getter=lambda _fam: real_bfcl,
                )

            inst = _MockBackedEngineManager.active_instances[-1]
            self.assertTrue(inst.stopped)
            self.assertIsNotNone(inst.gateway_proc)
            self.assertIsNotNone(inst.gateway_proc.poll())
            self.assertFalse(_is_tcp_listening(inst.gateway_host, inst.gateway_port))
            self.assertFalse(_is_tcp_listening(inst.vllm_host, inst.vllm_port))

            # Verify zero leakage of 'irrelevance_135' or 'irrelevance_136' in any header sent to vLLM
            for cap in inst.mock_vllm.captured_requests:
                for hk, hv in cap["headers"].items():
                    self.assertNotIn("irrelevance_135", hv, f"BFCL leaked case_id in header {hk}: {hv}")
                    self.assertNotIn("irrelevance_136", hv, f"BFCL leaked case_id in header {hk}: {hv}")

            # Verify 4-way reconciliation passed 100% across real BFCL telemetry, Gateway, Mock vLLM & Prometheus!
            self.assertTrue(summary["audit_passed"])
            audit = json.loads((run_dir / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertEqual(audit["requests_client_http200"], 3)
            self.assertEqual(audit["requests_gateway_http200"], 3)
            self.assertEqual(audit["requests_vllm_http200"], 3)
            self.assertEqual(audit["requests_worker_observed"], 3)
            self.assertTrue(audit["four_way_id_match_http200"])
            self.assertTrue(audit["exact_worker_set_match"])
            self.assertTrue(audit["token_usage_match_http200"])
            self.assertTrue(audit["prometheus_counter_match"])
            self.assertTrue(audit["privacy_boundary_verified"])

            # Verify official BFCL grading results and Urgent/Normal SLO metrics
            slo = json.loads((run_dir / FILE_SLO_REPORT_JSON).read_text(encoding="utf-8"))
            tasks_by_id = {t["run_task_id"]: t for t in slo["tasks"]}
            self.assertTrue(tasks_by_id["seq_0001"]["passed"])
            self.assertEqual(tasks_by_id["seq_0001"]["score"], 1.0)
            self.assertFalse(tasks_by_id["seq_0002"]["passed"])
            self.assertEqual(tasks_by_id["seq_0002"]["score"], 0.0)
            self.assertTrue(tasks_by_id["seq_0003"]["passed"])
            self.assertEqual(tasks_by_id["seq_0003"]["score"], 1.0)

            self.assertEqual(slo["urgent"]["arrived_count"], 2)
            self.assertEqual(slo["urgent"]["passed_count"], 1)
            self.assertEqual(slo["urgent"]["failed_count"], 1)
            self.assertEqual(slo["urgent"]["slowdown"]["count"], 1)
            # At generous kappa=10.0, seq_0001 meets SLO while failed seq_0002 stays unmet -> rate == 0.5
            details_by_k = {d["kappa"]: d for d in slo["urgent"]["slo_attainment_details"]}
            self.assertAlmostEqual(details_by_k[10.0]["attainment_rate"], 0.5, places=6)
            self.assertGreater(slo["normal"]["goodput_tasks_per_min"], 0.0)

            # Verify observations & self-contained waveform HTML pass strict normalize_trace validation
            obs = json.loads((run_dir / FILE_OBSERVATIONS_JSON).read_text(encoding="utf-8"))
            self.assertEqual([t["task_id"] for t in obs["tasks"]], ["seq_0001", "seq_0002", "seq_0003"])

            legacy_str = str(WAVEFORM_LEGACY_DIR)
            if legacy_str not in sys.path:
                sys.path.insert(0, legacy_str)
            import render_waveform  # type: ignore[import-not-found]

            wf_trace = render_waveform.strict_json((run_dir / "waveform-trace.json").read_text(encoding="utf-8"))
            render_waveform.normalize_trace(wf_trace)
            wf_html = (run_dir / "waveform.html").read_text(encoding="utf-8")
            self.assertIn("[URGENT]", wf_html)
            self.assertIn('"category":"gateway_queue"', wf_html)

            # Verify orchestrator refuses to overwrite an existing run_dir that already has run-start.json
            with self.assertRaises(FileExistsError):
                run_benchmark(
                    run_dir,
                    arrivals_csv=arrivals_csv,
                    plugin_getter=lambda _fam: real_bfcl,
                )


if __name__ == "__main__":
    unittest.main()
