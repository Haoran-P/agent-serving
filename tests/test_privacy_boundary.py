"""Checklist #1: Information Isolation Boundary (Privacy / Anti-Oracle Red Line) tests."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Any
import unittest
from urllib.request import ProxyHandler, Request as UrlRequest, build_opener

from fastapi import FastAPI, Request
import httpx

from bench.contracts import (
    DEFAULT_MODEL_ID,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_GATEWAY_TASKS_JSONL,
    HDR_TASK_ID,
    HDR_TASK_PRIORITY,
    HDR_TASK_ROLE,
    ROUTE_CHAT_COMPLETIONS,
    ROUTE_TASK_END,
    ROUTE_TASK_START,
    ROUTE_TOKENIZE,
    ArrivalRow,
    BenchmarkPlugin,
    GradeResult,
    OnlineRunResult,
    RequestSpan,
    atomic_write_json,
)
from bench.gateway.server import _is_strict_number, create_gateway_app
from bench.harness.orchestrator import _execute_online_task, run_benchmark
from bench.harness.scenario_builder import write_arrivals_csv
from tests.mock_vllm import MockVLLMBackend, UvicornThreadServer


class _PrivacyProbePlugin(BenchmarkPlugin):
    """Lightweight plugin sending /v1/models, /tokenize, and /v1/chat/completions with required headers."""

    family = "bfcl"

    def __init__(self, on_run_complete: Any = None) -> None:
        self._on_run_complete = on_run_complete

    def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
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
        opener = build_opener(ProxyHandler({}))
        base = gateway_url.rstrip("/")
        headers = {
            HDR_TASK_ID: run_task_id,
            HDR_TASK_PRIORITY: priority,
            HDR_TASK_ROLE: "agent",
            "Content-Type": "application/json",
            "X-Request-Id": f"req-{run_task_id}-1",
        }
        online_start_ns = time.monotonic_ns()
        # Hit /v1/models and /tokenize too so header inspection covers passthrough endpoints
        with opener.open(UrlRequest(f"{base}/v1/models", headers=headers, method="GET"), timeout=10.0) as r:
            r.read()
        tok_body = json.dumps({"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "hi"}]}).encode()
        with opener.open(UrlRequest(f"{base}/tokenize", data=tok_body, headers=headers, method="POST"), timeout=10.0) as r:
            r.read()

        agent_start_ns = time.monotonic_ns()
        c_start = time.monotonic_ns()
        chat_body = json.dumps(
            {
                "model": DEFAULT_MODEL_ID,
                "messages": [{"role": "user", "content": "Hello privacy check"}],
                "stream": False,
            }
        ).encode("utf-8")
        with opener.open(
            UrlRequest(f"{base}{ROUTE_CHAT_COMPLETIONS}", data=chat_body, headers=headers, method="POST"),
            timeout=10.0,
        ) as resp:
            resp_obj = json.loads(resp.read().decode("utf-8"))
        c_end = time.monotonic_ns()
        agent_end_ns = time.monotonic_ns()
        online_end_ns = time.monotonic_ns()

        usage = resp_obj.get("usage") or {}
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
            requests=[
                RequestSpan(
                    request_id=str(resp_obj["id"]),
                    role="agent",
                    turn=1,
                    start_ns=c_start,
                    end_ns=c_end,
                    input_tokens=int(usage.get("prompt_tokens", 0)),
                    output_tokens=int(usage.get("completion_tokens", 0)),
                    server_metrics=dict(resp_obj.get("metrics") or {}),
                    status="completed",
                )
            ],
        )
        atomic_write_json(workdir / "online-result.json", res.to_dict())
        if self._on_run_complete is not None:
            self._on_run_complete()
        return res

    def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
        g0 = time.monotonic_ns()
        g1 = time.monotonic_ns()
        res = GradeResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=case_id,
            grade_status="graded",
            score=1.0,
            passed=True,
            grade_start_ns=g0,
            grade_end_ns=g1,
        )
        atomic_write_json(workdir / "grade-result.json", res.to_dict())
        return res


class TestPrivacyBoundary(unittest.TestCase):
    """Adversarial verification of Layer-1 <-> Layer-2 anti-oracle privacy red lines."""

    def test_gateway_rejects_forbidden_keys_and_malformed_task_lifecycle_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mock_vllm = MockVLLMBackend(run_dir).start()
            self.addCleanup(mock_vllm.stop)

            gw_app = create_gateway_app(vllm_base_url=mock_vllm.base_url, run_dir=run_dir)
            gw_srv = UvicornThreadServer(gw_app).start("/gateway/health")
            self.addCleanup(gw_srv.stop)

            with httpx.Client(base_url=gw_srv.base_url, trust_env=False, timeout=10.0) as client:
                forbidden_start_payloads = [
                    # Direct solo_agent_s leak (positive float, zero, and explicit None)
                    {
                        "run_task_id": "seq_0001",
                        "priority": "urgent",
                        "submitted_ns": 1000,
                        "solo_agent_s": 12.34,
                    },
                    {
                        "run_task_id": "seq_0002",
                        "priority": "normal",
                        "submitted_ns": 1000,
                        "solo_agent_s": None,
                    },
                    # Direct case_id leak (string and explicit None)
                    {
                        "run_task_id": "seq_0003",
                        "priority": "urgent",
                        "submitted_ns": 1000,
                        "case_id": "django__django-11049",
                    },
                    {
                        "run_task_id": "seq_0004",
                        "priority": "normal",
                        "submitted_ns": 1000,
                        "case_id": None,
                    },
                    # Deeply nested dict/list leaks
                    {
                        "run_task_id": "seq_0005",
                        "priority": "urgent",
                        "submitted_ns": 1000,
                        "extra": {"nested": [{"solo_agent_s": 3.14}]},
                    },
                    {
                        "run_task_id": "seq_0006",
                        "priority": "urgent",
                        "submitted_ns": 1000,
                        "extra": [{"deep": {"case_id": "irrelevance_135"}}],
                    },
                ]
                for idx, bad_payload in enumerate(forbidden_start_payloads):
                    resp = client.post(ROUTE_TASK_START, json=bad_payload)
                    self.assertEqual(
                        resp.status_code,
                        400,
                        f"Payload #{idx} with forbidden key was not rejected with HTTP 400: {resp.text}",
                    )
                    self.assertIn("Information boundary violation", resp.json().get("error", ""))

                # /v1/tasks/end must also reject solo_agent_s and case_id
                for forbidden_end in (
                    {"run_task_id": "seq_0001", "finished_ns": 2000, "status": "completed", "solo_agent_s": 5.0},
                    {"run_task_id": "seq_0001", "finished_ns": 2000, "status": "completed", "case_id": "58"},
                    {"run_task_id": "seq_0001", "finished_ns": 2000, "status": "completed", "nested": [{"case_id": "x"}]},
                ):
                    resp_end = client.post(ROUTE_TASK_END, json=forbidden_end)
                    self.assertEqual(resp_end.status_code, 400)

                # Adversarial type & malformed JSON validation on /v1/tasks/start & /v1/tasks/end & /v1/chat/completions
                malformed_starts: list[Any] = [
                    {"run_task_id": "", "priority": "urgent", "submitted_ns": 100},
                    {"run_task_id": "   ", "priority": "urgent", "submitted_ns": 100},
                    {"run_task_id": "seq_ok", "priority": "high", "submitted_ns": 100},
                    {"run_task_id": "seq_ok", "priority": "urgent", "submitted_ns": True},
                    {"run_task_id": "seq_ok", "priority": "urgent", "submitted_ns": "100"},
                    {"run_task_id": "seq_ok", "priority": "urgent", "submitted_ns": 100, "deadline_s": True},
                    {"run_task_id": "seq_ok", "priority": "urgent", "submitted_ns": 100, "benchmark": 123},
                    ["not", "a", "dict"],
                ]
                for bad in malformed_starts:
                    r = client.post(ROUTE_TASK_START, json=bad)
                    self.assertEqual(r.status_code, 400, f"Malformed payload accepted: {bad!r}")

                raw_bad = client.post(
                    ROUTE_TASK_START,
                    content=b"{malformed_json",
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(raw_bad.status_code, 400)

                # Chat completions header validation
                no_tid = client.post(ROUTE_CHAT_COMPLETIONS, json={"model": DEFAULT_MODEL_ID, "messages": []})
                self.assertEqual(no_tid.status_code, 400)
                bad_prio = client.post(
                    ROUTE_CHAT_COMPLETIONS,
                    headers={HDR_TASK_ID: "seq_0099", HDR_TASK_PRIORITY: "critical"},
                    json={"model": DEFAULT_MODEL_ID, "messages": []},
                )
                self.assertEqual(bad_prio.status_code, 400)

                # Confirm zero rejected tasks polluted Gateway state or gateway-tasks.jsonl
                self.assertEqual(len(gw_app.state.tasks), 0)
                tasks_jsonl = run_dir / FILE_GATEWAY_TASKS_JSONL
                self.assertFalse(tasks_jsonl.exists() and tasks_jsonl.read_text(encoding="utf-8").strip())

    def test_orchestrator_default_hides_benchmark_and_never_leaks_case_id_or_solo_s(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_default = root / "run_default_no_hint"
            mock_vllm = MockVLLMBackend(run_default).start()
            self.addCleanup(mock_vllm.stop)

            # Attach an ASGI middleware directly onto real_gw so lifespan closes httpx.AsyncClient cleanly
            gw_wire_log: list[dict[str, Any]] = []
            real_gw = create_gateway_app(vllm_base_url=mock_vllm.base_url, run_dir=run_default)

            @real_gw.middleware("http")
            async def _inspect_wire(request: Request, call_next: Any) -> Any:
                raw_body = await request.body()
                parsed: Any = None
                if raw_body:
                    try:
                        parsed = json.loads(raw_body.decode("utf-8"))
                    except Exception:
                        parsed = raw_body.decode("utf-8", errors="replace")
                gw_wire_log.append(
                    {
                        "method": request.method,
                        "path": request.url.path,
                        "headers": dict(request.headers),
                        "raw_body": raw_body.decode("utf-8", errors="replace"),
                        "json": parsed,
                    }
                )
                return await call_next(request)

            gw_srv = UvicornThreadServer(real_gw).start("/gateway/health")
            self.addCleanup(gw_srv.stop)

            secret_case_id = "SECRET_CASE_AST_98765"
            secret_solo_s = 73.4192
            arrivals_csv = root / "custom_arrivals.csv"
            rows = [
                ArrivalRow(
                    seq_id=1,
                    run_task_id="seq_0001",
                    offset_s=0.0,
                    benchmark="bfcl",
                    case_id=secret_case_id,
                    priority="urgent",
                    is_scored=1,
                    solo_agent_s=secret_solo_s,
                    deadline_s=120.0,
                    scenario_tag="PRIVACY_TEST",
                )
            ]
            write_arrivals_csv(arrivals_csv, rows)

            # Run full run_benchmark with default expose_benchmark_hint=False
            plugin = _PrivacyProbePlugin(
                on_run_complete=lambda: mock_vllm.write_prom_snapshot("metrics-final.prom")
            )
            summary = run_benchmark(
                run_default,
                arrivals_csv=arrivals_csv,
                external_gateway_url=gw_srv.base_url,
                plugin_getter=lambda _fam: plugin,
                # Intentionally omit expose_benchmark_hint to verify default is False!
            )
            self.assertTrue(summary["audit_passed"])

            start_calls = [c for c in gw_wire_log if c["path"] == ROUTE_TASK_START]
            self.assertEqual(len(start_calls), 1)
            start_json = start_calls[0]["json"]
            self.assertIsNone(
                start_json.get("benchmark"),
                f"Expected benchmark=None when expose_benchmark_hint=False, got {start_json}",
            )
            self.assertNotIn("case_id", start_json)
            self.assertNotIn("solo_agent_s", start_json)

            # Inspect EVERY HTTP header and payload sent to Layer 2 Gateway and Layer 3 vLLM
            for entry in [*gw_wire_log, *mock_vllm.captured_requests]:
                for hk, hv in entry["headers"].items():
                    self.assertNotIn(
                        secret_case_id,
                        hv,
                        f"Header {hk!r} leaked secret case_id on {entry['path']}: {hv!r}",
                    )
                    self.assertNotIn(
                        str(secret_solo_s),
                        hv,
                        f"Header {hk!r} leaked secret solo_agent_s on {entry['path']}: {hv!r}",
                    )
                    self.assertNotIn("case_id", hk.lower())
                    self.assertNotIn("solo_agent", hk.lower())
                raw_str = json.dumps(entry.get("json", entry.get("body", "")))
                self.assertNotIn(secret_case_id, raw_str)
                self.assertNotIn(str(secret_solo_s), raw_str)

            # Verify gateway-tasks.jsonl also recorded benchmark: null and zero forbidden keys
            gw_task_lines = [
                json.loads(line)
                for line in (run_default / FILE_GATEWAY_TASKS_JSONL).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(gw_task_lines), 2)
            self.assertEqual(gw_task_lines[0]["event"], "task_start")
            self.assertIsNone(gw_task_lines[0]["benchmark"])
            for rec in gw_task_lines:
                self.assertNotIn("case_id", rec)
                self.assertNotIn("solo_agent_s", rec)

            # Now test expose_benchmark_hint=True: benchmark is populated, while case_id & solo_agent_s remain absent
            gw_wire_log.clear()
            workdir_hint = root / "workdir_hint"
            workdir_hint.mkdir(parents=True, exist_ok=True)
            plugin.prepare(secret_case_id, workdir_hint)
            now_ns = time.monotonic_ns()
            _execute_online_task(
                rows[0],
                workdir=workdir_hint,
                gateway_url=gw_srv.base_url,
                planned_ns=now_ns,
                submitted_ns=now_ns,
                expose_benchmark_hint=True,
                task_timeout_s=30.0,
                plugin_getter=lambda _fam: plugin,
            )
            hint_starts = [c for c in gw_wire_log if c["path"] == ROUTE_TASK_START]
            self.assertEqual(len(hint_starts), 1)
            self.assertEqual(hint_starts[0]["json"]["benchmark"], "bfcl")
            self.assertNotIn("case_id", hint_starts[0]["json"])
            self.assertNotIn("solo_agent_s", hint_starts[0]["json"])

    def test_chat_and_tokenize_top_level_forbidden_keys_vs_allowed_message_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mock_vllm = MockVLLMBackend(run_dir).start()
            self.addCleanup(mock_vllm.stop)

            gw_app = create_gateway_app(vllm_base_url=mock_vllm.base_url, run_dir=run_dir)
            gw_srv = UvicornThreadServer(gw_app).start("/gateway/health")
            self.addCleanup(gw_srv.stop)

            base_hdrs = {
                HDR_TASK_ID: "seq_0101",
                HDR_TASK_PRIORITY: "urgent",
                HDR_TASK_ROLE: "agent",
            }
            with httpx.Client(base_url=gw_srv.base_url, trust_env=False, timeout=10.0) as client:
                # 1. Top-level case_id or solo_agent_s on /v1/chat/completions -> HTTP 400
                for bad_top in (
                    {"case_id": "django__django-11049"},
                    {"case_id": None},
                    {"solo_agent_s": 42.5},
                    {"solo_agent_s": None},
                ):
                    r_chat_bad = client.post(
                        ROUTE_CHAT_COMPLETIONS,
                        headers=base_hdrs,
                        json={
                            "model": DEFAULT_MODEL_ID,
                            "messages": [{"role": "user", "content": "hello"}],
                            **bad_top,
                        },
                    )
                    self.assertEqual(r_chat_bad.status_code, 400, f"Expected 400 for {bad_top}: {r_chat_bad.text}")
                    self.assertIn("Information boundary violation", r_chat_bad.json().get("error", ""))

                    r_tok_bad = client.post(
                        ROUTE_TOKENIZE,
                        headers=base_hdrs,
                        json={
                            "model": DEFAULT_MODEL_ID,
                            "messages": [{"role": "user", "content": "hello"}],
                            **bad_top,
                        },
                    )
                    self.assertEqual(r_tok_bad.status_code, 400, f"Expected 400 for {bad_top}: {r_tok_bad.text}")
                    self.assertIn("Information boundary violation", r_tok_bad.json().get("error", ""))

                # Verify none of the rejected chat requests created TaskContext or leaked upstream
                self.assertEqual(len(gw_app.state.tasks), 0)

                # 2. Coding prompt & nested tool schema legitimately referencing `case_id` / `solo_agent_s` -> HTTP 200!
                legit_payload = {
                    "model": DEFAULT_MODEL_ID,
                    "messages": [{"role": "user", "content": "fix bug in case_id parser and solo_agent_s helper"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "parse_case",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "case_id": {"type": "string"},
                                        "solo_agent_s": {"type": "number"},
                                    },
                                },
                            },
                        }
                    ],
                    "stream": False,
                }
                r_tok_ok = client.post(ROUTE_TOKENIZE, headers=base_hdrs, json=legit_payload)
                self.assertEqual(r_tok_ok.status_code, 200, r_tok_ok.text)

                r_chat_ok = client.post(ROUTE_CHAT_COMPLETIONS, headers=base_hdrs, json=legit_payload)
                self.assertEqual(r_chat_ok.status_code, 200, r_chat_ok.text)

    def test_forbidden_headers_nonfinite_deadline_and_strict_task_role_validation(self) -> None:
        # Unit check on _is_strict_number for finite vs non-finite values
        self.assertTrue(_is_strict_number(0))
        self.assertTrue(_is_strict_number(12.5))
        self.assertFalse(_is_strict_number(True))
        self.assertFalse(_is_strict_number(float("nan")))
        self.assertFalse(_is_strict_number(float("inf")))
        self.assertFalse(_is_strict_number(float("-inf")))

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mock_vllm = MockVLLMBackend(run_dir).start()
            self.addCleanup(mock_vllm.stop)

            gw_app = create_gateway_app(vllm_base_url=mock_vllm.base_url, run_dir=run_dir)
            gw_srv = UvicornThreadServer(gw_app).start("/gateway/health")
            self.addCleanup(gw_srv.stop)

            with httpx.Client(base_url=gw_srv.base_url, trust_env=False, timeout=10.0) as client:
                # 1. Forbidden headers (X-Case-Id, X-Solo-Agent-S, etc.) rejected with HTTP 400 on ALL endpoints
                for bad_hdr in (
                    {"X-Case-Id": "django__django-11049"},
                    {"X-Solo-Agent-S": "15.2"},
                    {"x_case_id": "58"},
                    {"X-Secret-Solo-Agent-S-Val": "1"},
                ):
                    r_s = client.post(
                        ROUTE_TASK_START,
                        headers=bad_hdr,
                        json={"run_task_id": "seq_h1", "priority": "urgent", "submitted_ns": 100},
                    )
                    self.assertEqual(r_s.status_code, 400)
                    self.assertIn("Information boundary violation", r_s.json().get("error", ""))

                    r_e = client.post(
                        ROUTE_TASK_END,
                        headers=bad_hdr,
                        json={"run_task_id": "seq_h1", "finished_ns": 200, "status": "completed"},
                    )
                    self.assertEqual(r_e.status_code, 400)
                    self.assertIn("Information boundary violation", r_e.json().get("error", ""))

                    r_c = client.post(
                        ROUTE_CHAT_COMPLETIONS,
                        headers={HDR_TASK_ID: "seq_h1", HDR_TASK_PRIORITY: "urgent", **bad_hdr},
                        json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(r_c.status_code, 400)
                    self.assertIn("Information boundary violation", r_c.json().get("error", ""))

                    r_t = client.post(
                        ROUTE_TOKENIZE,
                        headers={HDR_TASK_ID: "seq_h1", **bad_hdr},
                        json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(r_t.status_code, 400)
                    self.assertIn("Information boundary violation", r_t.json().get("error", ""))

                # 2. Non-finite deadline_s (NaN, Infinity, -Infinity) rejected with HTTP 400
                for nonfinite in (float("nan"), float("inf"), float("-inf")):
                    raw_nan_json = json.dumps(
                        {
                            "run_task_id": "seq_nan",
                            "priority": "urgent",
                            "submitted_ns": 100,
                            "deadline_s": nonfinite,
                        },
                        allow_nan=True,
                    ).encode("utf-8")
                    r_nan = client.post(
                        ROUTE_TASK_START,
                        content=raw_nan_json,
                        headers={"Content-Type": "application/json"},
                    )
                    self.assertEqual(r_nan.status_code, 400, f"Non-finite {nonfinite!r} not rejected: {r_nan.text}")

                # 3. Invalid X-Task-Role rejected with HTTP 400 on /v1/chat/completions and /tokenize
                for bad_role in ("hacker", "system", "AGENT", ""):
                    r_role_chat = client.post(
                        ROUTE_CHAT_COMPLETIONS,
                        headers={
                            HDR_TASK_ID: "seq_role",
                            HDR_TASK_PRIORITY: "normal",
                            HDR_TASK_ROLE: bad_role,
                        },
                        json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(r_role_chat.status_code, 400, f"Bad role {bad_role!r} accepted on chat")

                    r_role_tok = client.post(
                        ROUTE_TOKENIZE,
                        headers={
                            HDR_TASK_ID: "seq_role",
                            HDR_TASK_ROLE: bad_role,
                        },
                        json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(r_role_tok.status_code, 400, f"Bad role {bad_role!r} accepted on tokenize")

                # Omitted X-Task-Role defaults cleanly to "agent" -> HTTP 200
                r_default_role = client.post(
                    ROUTE_CHAT_COMPLETIONS,
                    headers={HDR_TASK_ID: "seq_default_role", HDR_TASK_PRIORITY: "normal"},
                    json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "hi"}], "stream": False},
                )
                self.assertEqual(r_default_role.status_code, 200)
                gw_reqs = [
                    json.loads(line)
                    for line in (run_dir / FILE_GATEWAY_REQUESTS_JSONL).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(len(gw_reqs), 1)
                self.assertEqual(gw_reqs[0]["role"], "agent")


if __name__ == "__main__":
    unittest.main()
