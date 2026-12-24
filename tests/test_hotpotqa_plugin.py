"""Unit and Mock E2E tests for offline `HotpotQAPlugin` (retriever, anti-oracle, LATS fan-out, 4-way audit)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, AsyncIterator
import unittest
from unittest.mock import patch
import uuid

from fastapi import Request
from fastapi.responses import StreamingResponse

from bench.contracts import (
    ACTIVE_OFFLINE_FAMILIES,
    DEFAULT_MODEL_ID,
    FILE_DATA_AUDIT_JSON,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_SLO_REPORT_JSON,
    HOTPOT_PYTHON,
    ArrivalRow,
)
from bench.harness.engine_manager import EngineManager
from bench.harness.orchestrator import run_benchmark
from bench.harness.scenario_builder import build_scenario_arrivals, write_arrivals_csv
from bench.plugins.hotpotqa_plugin import (
    HOTPOT_OFFLINE_WIKI_DIR,
    HOTPOT_SQLITE_PATH,
    VIA_AGENTBENCH_DIR,
    HotpotQAPlugin,
    compute_hotpot_f1,
    list_hotpotqa_inventory,
    normalize_hotpot_answer,
)
from tests.mock_vllm import MockVLLMBackend, find_ephemeral_port


class _HotpotMultiHopMockVLLM(MockVLLMBackend):
    """Mock Layer-3 vLLM that drives multi-hop LATS branch expansion & self-evaluation."""

    def __init__(self, run_dir: Path | None = None, *, model_id: str = DEFAULT_MODEL_ID) -> None:
        self.in_flight = 0
        self.max_in_flight = 0
        self._inflight_lock = threading.Lock()
        super().__init__(run_dir, model_id=model_id)

    def _choose_lats_reply(self, messages: list[dict[str, Any]], temperature: float) -> str:
        sys_txt = str(messages[0].get("content", "")) if messages else ""
        user_last = str(messages[-1].get("content", "")) if messages else ""
        non_sys_txt = "\n".join(
            str(m.get("content", "")) for m in messages if m.get("role") != "system"
        )

        # Value evaluator call
        if "Thus the correctness score is" in sys_txt or user_last.endswith("This trajectory is "):
            if "Finish[yes]" in non_sys_txt or "Finish[Senator]" in non_sys_txt:
                return "The trajectory retrieved relevant Wikipedia facts and concluded cleanly.\nThus the correctness score is 10"
            return "The trajectory makes reasonable progress toward answering the question.\nThus the correctness score is 8"

        # Task 1: Scott Derrickson & Ed Wood ("yes")
        if "Scott Derrickson" in non_sys_txt:
            if "Observation 2:" in non_sys_txt:
                return "Thought 3: Both Scott Derrickson and Ed Wood were American filmmakers.\nAction 3: Finish[yes]"
            if "Observation 1:" in non_sys_txt:
                return "Thought 2: Scott Derrickson is American; now check Ed Wood.\nAction 2: Search[Ed Wood]"
            if temperature > 0.4:
                return "Thought 1: Let me search Ed Wood first.\nAction 1: Search[Ed Wood]"
            return "Thought 1: Let me search Scott Derrickson first.\nAction 1: Search[Scott Derrickson]"

        # Task 2: Corliss Archer -> deliberately wrong final answer ("Senator") to verify failed grading
        if "Corliss Archer" in non_sys_txt:
            if "Observation 1:" in non_sys_txt:
                return "Thought 2: Now conclude with Senator.\nAction 2: Finish[Senator]"
            return "Thought 1: Search Kiss and Tell (1945 film).\nAction 1: Search[Kiss and Tell (1945 film)]"

        return "Thought 1: Finish directly.\nAction 1: Finish[unknown]"

    def _build_app(self):
        app = super()._build_app()
        # Override /v1/chat/completions route to emit realistic LATS Thought/Action SSE streams
        app.router.routes = [
            r for r in app.router.routes if getattr(r, "path", None) != "/v1/chat/completions"
        ]

        @app.post("/v1/chat/completions")
        async def hotpot_chat(request: Request) -> Any:
            server_arrival_ns = time.monotonic_ns()
            raw = await request.body()
            self._record_capture(request, raw)
            server_dispatch_ns = time.monotonic_ns()
            payload = json.loads(raw.decode("utf-8"))
            messages = payload.get("messages") or []
            temp = float(payload.get("temperature") or 0.0)
            joined_prompt = " ".join(str(m.get("content", "")) for m in messages)

            with self._lock:
                self.order_seq += 1
                order = self.order_seq

            reply_text = self._choose_lats_reply(messages, temp)
            req_id = f"chatcmpl-hpmock-{order:04d}-{uuid.uuid4().hex[:8]}"
            prompt_tokens = max(16, len(joined_prompt) // 4 + 8)
            completion_tokens = max(6, len(reply_text.split()))
            metrics_obj = {
                "queue_time_ms": 1.0,
                "time_to_first_token_ms": 3.0,
                "mean_itl_ms": 1.0,
            }
            usage_obj = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }

            async def _sse() -> AsyncIterator[bytes]:
                with self._inflight_lock:
                    self.in_flight += 1
                    if self.in_flight > self.max_in_flight:
                        self.max_in_flight = self.in_flight
                try:
                    w_before = time.monotonic_ns()
                    # Hold stream briefly so parallel asyncio.gather branches overlap in flight!
                    await asyncio.sleep(0.035)
                    first_out_ns = time.monotonic_ns()
                    mid = max(1, len(reply_text) // 2)
                    c1 = json.dumps(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "model": self.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": reply_text[:mid]},
                                    "finish_reason": None,
                                }
                            ],
                        },
                        ensure_ascii=False,
                    )
                    c2 = json.dumps(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "model": self.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": reply_text[mid:]},
                                    "finish_reason": "stop",
                                    "metrics": metrics_obj,
                                }
                            ],
                        },
                        ensure_ascii=False,
                    )
                    c3 = json.dumps(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "model": self.model_id,
                            "choices": [],
                            "usage": usage_obj,
                            "metrics": metrics_obj,
                        },
                        ensure_ascii=False,
                    )
                    yield f"data: {c1}\n\ndata: {c2}\n\ndata: {c3}\n\ndata: [DONE]\n\n".encode("utf-8")
                    w_after = time.monotonic_ns()
                    self._append_traces(
                        http_rec={
                            "order": order,
                            "server_arrival_ns": server_arrival_ns,
                            "server_dispatch_ns": server_dispatch_ns,
                            "server_end_ns": w_after,
                            "gated": False,
                            "gate_timeout": False,
                            "http_status": 200,
                            "streamed": True,
                            "request_id": req_id,
                            "usage": usage_obj,
                            "metrics": metrics_obj,
                            "first_stream_output_ns": first_out_ns,
                        },
                        worker_step_before_ns=w_before,
                        worker_step_at_ns=w_after,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                finally:
                    with self._inflight_lock:
                        self.in_flight -= 1

            return StreamingResponse(_sse(), media_type="text/event-stream")

        return app


class _HotpotMockEngineManager(EngineManager):
    last_instance: "_HotpotMockEngineManager | None" = None

    def __init__(self, run_dir: Path, **kwargs: Any) -> None:
        super().__init__(run_dir, **kwargs)
        self.mock_vllm = _HotpotMultiHopMockVLLM(self.run_dir, model_id=self.model_id)
        _HotpotMockEngineManager.last_instance = self

    def start_all(self) -> None:
        self.vllm_port = find_ephemeral_port(self.vllm_host)
        self.gateway_port = find_ephemeral_port(self.gateway_host)
        while self.gateway_port == self.vllm_port:
            self.gateway_port = find_ephemeral_port(self.gateway_host)
        self.mock_vllm.start(port=self.vllm_port)
        try:
            self.start_gateway()
        except Exception:
            self.stop_all()
            raise

    def stop_all(self) -> dict[str, Any]:
        self.mock_vllm.stop()
        return super().stop_all()

    def snapshot_metrics(self, filename: str) -> bool:
        self.mock_vllm.write_prom_snapshot(filename)
        return True


class TestHotpotQAOfflinePlugin(unittest.TestCase):
    """Comprehensive tests for offline HotPotQA retrieval, isolation, LATS concurrency, and 4-way audit."""

    def test_offline_retriever_search_lookup_and_branch_cloning(self) -> None:
        sys.path.insert(0, str(HOTPOT_OFFLINE_WIKI_DIR))
        from offline_wiki_retriever import OfflineWikiDocstore, OfflineWikiIndex

        idx = OfflineWikiIndex(HOTPOT_SQLITE_PATH)
        ds = OfflineWikiDocstore(idx)

        obs1 = ds.search("Kiss & Tell (1945 film)")
        self.assertIn("Shirley Temple", obs1)
        self.assertIn("Corliss Archer", obs1)

        snap = ds.clone_state()

        # Branch A searches Shirley Temple and looks up ambassador/protocol
        obs_a = ds.search("Shirley Temple")
        self.assertIn("Shirley Temple", obs_a)
        lk_a = ds.lookup("Chief of Protocol")
        self.assertIn("(Result 1 /", lk_a)
        self.assertEqual(ds.lookup("Chief of Protocol"), "No more results.")

        # Restore snapshot -> Branch B is still on Kiss and Tell (1945 film)!
        ds.restore_state(snap)
        self.assertEqual(ds.current_title, "Kiss and Tell (1945 film)")
        self.assertIn("Corliss Archer", ds.lookup("Corliss Archer"))

        # Adversarial FTS5 operators must never raise sqlite3.OperationalError
        adv = ds.search('Shirley Temple "test" OR AND NOT (1945) * ^ [broken')
        self.assertTrue(isinstance(adv, str) and len(adv) > 0)

    def test_anti_oracle_prepare_and_socket_network_block(self) -> None:
        inv = list_hotpotqa_inventory()
        self.assertEqual(len(inv), 7405)
        self.assertIn("hotpotqa", ACTIVE_OFFLINE_FAMILIES)

        self.assertEqual(normalize_hotpot_answer("The Chief of Protocol!"), "chief of protocol")
        f1, prec, rec = compute_hotpot_f1("President Richard Nixon", "Richard Nixon")
        self.assertAlmostEqual(f1, 0.8, places=5)
        self.assertEqual(compute_hotpot_f1("yes", "no"), (0.0, 0.0, 0.0))

        smoke6 = build_scenario_arrivals("SMOKE6")
        self.assertEqual(len(smoke6), 6)
        self.assertEqual([r.benchmark for r in smoke6], ["swe", "sab", "tau", "bfcl", "tac", "hotpotqa"])

        plugin = HotpotQAPlugin()
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp) / "seq_0001"
            meta = plugin.prepare("5a8c7595554299585d9e36b6", wdir)
            self.assertEqual(meta["benchmark"], "hotpotqa")
            task_input = json.loads((wdir / "hotpotqa/task-input.json").read_text(encoding="utf-8"))
            # Anti-Oracle check: ground truth answer, supporting_facts, and case_id MUST NOT be staged!
            self.assertNotIn("answer", task_input)
            self.assertNotIn("supporting_facts", task_input)
            self.assertNotIn("case_id", task_input)
            self.assertNotIn("Chief of Protocol", json.dumps(task_input))

            # Verify socket guard in runner blocks external Wikipedia / internet IP connections
            probe_cfg = wdir / "hotpotqa/_probe_cfg.json"
            probe_cfg.write_text(
                json.dumps(
                    {
                        "hp_root": str(wdir / "hotpotqa"),
                        "gateway_base": "http://127.0.0.1:18110",
                        "v1_endpoint": "http://127.0.0.1:18110/v1",
                        "run_task_id": "seq_0001",
                        "headers": {"X-Task-Id": "seq_0001", "X-Task-Priority": "urgent", "X-Task-Role": "agent"},
                        "sqlite_path": str(HOTPOT_SQLITE_PATH),
                        "retriever_dir": str(HOTPOT_OFFLINE_WIKI_DIR),
                        "via_agentbench_dir": str(VIA_AGENTBENCH_DIR),
                    }
                ),
                encoding="utf-8",
            )
            from bench.plugins.hotpotqa_plugin import _HOTPOT_ONLINE_RUNNER

            runner_head = _HOTPOT_ONLINE_RUNNER.split("if __name__ ==", 1)[0]
            net_probe = wdir / "hotpotqa/_net_probe.py"
            net_probe.write_text(
                runner_head
                + '\ns = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n'
                + 'try:\n'
                + '    s.connect(("198.35.26.96", 443))\n'
                + 'except RuntimeError as e:\n'
                + '    print("BLOCKED_OK:", e)\n'
                + 'finally:\n'
                + '    s.close()\n',
                encoding="utf-8",
            )
            proc = subprocess.run(
                [str(HOTPOT_PYTHON), str(net_probe), str(probe_cfg)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("BLOCKED_OK:", proc.stdout)

    def test_mock_e2e_lats_parallel_fanout_and_four_way_audit(self) -> None:
        plugin = HotpotQAPlugin(lats_iterations=3, lats_n_samples=3, lats_max_depth=4)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            e2e_dir = root / "hotpot_e2e_run"
            arrivals_csv = root / "arrivals.csv"

            rows = [
                ArrivalRow(1, "seq_0001", 0.0, "hotpotqa", "5a8b57f25542995d1e6f1371", "urgent", 1, 6.5, None, "HP:pass"),
                ArrivalRow(2, "seq_0002", 0.05, "hotpotqa", "5a8c7595554299585d9e36b6", "normal", 1, 8.5, None, "HP:fail"),
            ]
            write_arrivals_csv(arrivals_csv, rows)

            with patch("bench.harness.orchestrator.EngineManager", _HotpotMockEngineManager):
                summary = run_benchmark(
                    e2e_dir,
                    arrivals_csv=arrivals_csv,
                    expose_benchmark_hint=False,
                    cleanup_workspaces=True,
                    window_s=0.5,
                    plugin_getter=lambda _fam: plugin,
                )

            mgr = _HotpotMockEngineManager.last_instance
            assert mgr is not None
            # LATS parallel asyncio.gather MUST drive multiple concurrent in-flight requests!
            self.assertGreaterEqual(mgr.mock_vllm.max_in_flight, 3)

            # Verify zero privacy leakage across all captured upstream HTTP requests
            for cap in mgr.mock_vllm.captured_requests:
                hdrs = {k.lower(): v for k, v in cap["headers"].items()}
                for cid in ("5a8b57f25542995d1e6f1371", "5a8c7595554299585d9e36b6"):
                    for hk, hv in hdrs.items():
                        self.assertNotIn(cid, hv, f"Leaked case_id in header {hk}")
                    self.assertNotIn(cid, cap["query"])
                if isinstance(cap["body"], dict):
                    self.assertNotIn("case_id", cap["body"])
                    self.assertNotIn("solo_agent_s", cap["body"])
                    if cap["path"].endswith("/chat/completions"):
                        self.assertEqual(
                            cap["body"].get("chat_template_kwargs"),
                            {"enable_thinking": False},
                        )

            # Verify 4-way trace reconciliation & privacy audit passed 100%
            self.assertTrue(summary["audit_passed"])
            audit = json.loads((e2e_dir / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertTrue(audit["four_way_id_match_http200"])
            self.assertTrue(audit["privacy_boundary_verified"])
            self.assertGreaterEqual(audit["requests_client_http200"], 10)

            gw_reqs = [
                json.loads(line)
                for line in (e2e_dir / FILE_GATEWAY_REQUESTS_JSONL).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(gw_reqs), audit["requests_client_http200"])

            # Verify offline EM/F1 grading: seq_0001 ("yes" == "yes") -> 1.0, seq_0002 ("Senator" != "Chief of Protocol") -> 0.0
            slo = json.loads((e2e_dir / FILE_SLO_REPORT_JSON).read_text(encoding="utf-8"))
            by_tid = {t["run_task_id"]: t for t in slo["tasks"]}
            self.assertTrue(by_tid["seq_0001"]["passed"])
            self.assertEqual(by_tid["seq_0001"]["score"], 1.0)
            self.assertFalse(by_tid["seq_0002"]["passed"])
            self.assertEqual(by_tid["seq_0002"]["score"], 0.0)

            # Verify ToolSpans recorded real offline SQLite Wikipedia searches
            ores1 = json.loads((e2e_dir / "tasks/seq_0001/online-result.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(ores1["tools"]), 2)
            self.assertIn("search", {t["name"] for t in ores1["tools"]})


if __name__ == "__main__":
    unittest.main()
