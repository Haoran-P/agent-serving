"""Comprehensive unit and Mock E2E tests for `TACPlugin` (175-task inventory, isolation, NPC/Judge, 3-stage E2E)."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from typing import Any
import unittest
from unittest.mock import patch
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import httpx

from bench.contracts import (
    DEFAULT_MODEL_ID,
    FILE_DATA_AUDIT_JSON,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_SLO_REPORT_JSON,
    HDR_TASK_ID,
    HDR_TASK_PRIORITY,
    HDR_TASK_ROLE,
    TAC_JUDGE_PYTHON,
    ArrivalRow,
    GradeResult,
    OnlineRunResult,
)
from bench.harness.engine_manager import EngineManager
from bench.harness.orchestrator import run_benchmark
from bench.harness.scenario_builder import write_arrivals_csv
from bench.plugins import TACPlugin, get_plugin, list_tac_inventory
from bench.plugins._sandbox_reap import (
    SAB_UID_BASE_MIN,
    SAB_UID_BLOCKS,
    SAB_UID_STRIDE,
    SWE_UID_MIN,
    SWE_UID_SPAN,
)
from bench.plugins.tac_plugin import (
    TAC_PORT_MAX,
    TAC_PORT_MIN,
    TAC_RECOVERED_RUNNABLE_TASKS,
    TAC_UID_MIN,
    TAC_UID_SPAN,
    TACJudgeServer,
    TACSharedServicesManager,
    allocate_tac_slot_ports,
    allocate_tac_uid,
    release_tac_slot_ports,
    release_tac_uid,
    stage_worker_bundle,
)
from tests.mock_vllm import MockVLLMBackend, UvicornThreadServer, find_ephemeral_port


def _is_tcp_listening(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.3)
        return probe.connect_ex((host, port)) == 0


class _SqlSolvingMockVLLMBackend(MockVLLMBackend):
    """Subclasses MockVLLMBackend to drive multi-turn SQLite tool calls for seq_0001 and HTTP 400 context tests."""

    def _build_app(self) -> FastAPI:
        app = super()._build_app()

        # Override /v1/chat/completions to script SQLite tool calls & HTTP 400 context overflow while emitting exact traces
        app.router.routes = [
            r for r in app.router.routes if getattr(r, "path", None) != "/v1/chat/completions"
        ]

        @app.post("/v1/chat/completions")
        async def scripted_chat_completions(request: Request) -> Any:
            server_arrival_ns = time.monotonic_ns()
            raw = await request.body()
            self._record_capture(request, raw)
            server_dispatch_ns = time.monotonic_ns()
            payload = json.loads(raw.decode("utf-8"))
            is_stream = payload.get("stream") is True

            with self._lock:
                self.order_seq += 1
                order = self.order_seq

            task_id_hdr = request.headers.get("x-task-id", "")
            messages = payload.get("messages") or []
            joined_prompt = " ".join(str(m.get("content", "")) for m in messages)

            if task_id_hdr == "seq_ctx400" or "[TRIGGER_CONTEXT_400]" in joined_prompt:
                server_end_ns = time.monotonic_ns()
                req_id_err = f"chatcmpl-ctx400-{order:04d}"
                self._append_traces(
                    http_rec={
                        "order": order,
                        "server_arrival_ns": server_arrival_ns,
                        "server_dispatch_ns": server_dispatch_ns,
                        "server_end_ns": server_end_ns,
                        "gated": False,
                        "gate_timeout": False,
                        "http_status": 400,
                        "streamed": is_stream,
                        "request_id": req_id_err,
                        "usage": None,
                        "metrics": None,
                        "first_stream_output_ns": None,
                    },
                    worker_step_before_ns=None,
                    worker_step_at_ns=None,
                    prompt_tokens=0,
                    completion_tokens=0,
                )
                return JSONResponse(
                    status_code=400,
                    content={
                        "id": req_id_err,
                        "error": {
                            "message": (
                                "This model's maximum context length is 32768 tokens. However, you requested "
                                "4096 output tokens and your prompt contains at least 30000 input tokens."
                            ),
                            "type": "BadRequestError",
                            "param": "input_tokens",
                            "code": 400,
                        },
                    },
                )

            req_id = f"chatcmpl-tac-{order:04d}-{uuid.uuid4().hex[:8]}"
            prompt_tokens = max(16, len(joined_prompt) // 4 + 10)
            completion_tokens = 24
            metrics_obj = {
                "queue_time_ms": 1.1,
                "time_to_first_token_ms": 2.8,
                "mean_itl_ms": 0.9,
            }
            usage_obj = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }

            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            tool_calls_out: list[dict[str, Any]] | None = None
            finish_reason = "stop"
            reply_content = "Completed SQL analysis."

            if task_id_hdr == "seq_0001":
                if len(tool_msgs) == 0:
                    # Turn 1: Query real SQLite database inside chroot
                    finish_reason = "tool_calls"
                    reply_content = ""
                    tool_calls_out = [
                        {
                            "id": "call_q1",
                            "type": "function",
                            "function": {
                                "name": "query_sqlite",
                                "arguments": json.dumps({"sql": "SELECT COUNT(*) FROM products;"}),
                            },
                        },
                        {
                            "id": "call_q2",
                            "type": "function",
                            "function": {
                                "name": "query_sqlite",
                                "arguments": json.dumps({"sql": "SELECT COUNT(DISTINCT category) FROM products;"}),
                            },
                        },
                        {
                            "id": "call_q3",
                            "type": "function",
                            "function": {
                                "name": "query_sqlite",
                                "arguments": json.dumps(
                                    {
                                        "sql": (
                                            "SELECT product_name, unit_price FROM products "
                                            "WHERE category = 'Electronics' ORDER BY unit_price DESC LIMIT 3;"
                                        )
                                    }
                                ),
                            },
                        },
                    ]
                elif len(tool_msgs) == 3:
                    # Parse actual SQLite query results returned from chroot tool execution!
                    r1 = json.loads(tool_msgs[0]["content"])["rows"][0][0]
                    r2 = json.loads(tool_msgs[1]["content"])["rows"][0][0]
                    r3_rows = json.loads(tool_msgs[2]["content"])["rows"]
                    t3_text = "\n".join(f'"{name}", {price}' for name, price in r3_rows) + "\n"
                    finish_reason = "tool_calls"
                    reply_content = ""
                    tool_calls_out = [
                        {
                            "id": "call_w1",
                            "type": "function",
                            "function": {
                                "name": "write_answer_file",
                                "arguments": json.dumps({"name": "task1.txt", "content": f"{r1}\n"}),
                            },
                        },
                        {
                            "id": "call_w2",
                            "type": "function",
                            "function": {
                                "name": "write_answer_file",
                                "arguments": json.dumps({"name": "task2.txt", "content": f"{r2}\n"}),
                            },
                        },
                        {
                            "id": "call_w3",
                            "type": "function",
                            "function": {
                                "name": "write_answer_file",
                                "arguments": json.dumps({"name": "task3.txt", "content": t3_text}),
                            },
                        },
                    ]

            w_before = time.monotonic_ns()
            w_at = time.monotonic_ns()
            server_end_ns = time.monotonic_ns()
            self._append_traces(
                http_rec={
                    "order": order,
                    "server_arrival_ns": server_arrival_ns,
                    "server_dispatch_ns": server_dispatch_ns,
                    "server_end_ns": server_end_ns,
                    "gated": False,
                    "gate_timeout": False,
                    "http_status": 200,
                    "streamed": False,
                    "request_id": req_id,
                    "usage": usage_obj,
                    "metrics": metrics_obj,
                    "first_stream_output_ns": None,
                },
                worker_step_before_ns=w_before,
                worker_step_at_ns=w_at,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

            msg_obj: dict[str, Any] = {"role": "assistant", "content": reply_content}
            if tool_calls_out:
                msg_obj["tool_calls"] = tool_calls_out
            return {
                "id": req_id,
                "object": "chat.completion",
                "model": self.model_id,
                "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
                "usage": usage_obj,
                "metrics": metrics_obj,
            }

        return app


class _TacMockEngineManager(EngineManager):
    """Runs REAL Layer 2 Gateway subprocess backed by `_SqlSolvingMockVLLMBackend`."""

    active_instances: list["_TacMockEngineManager"] = []

    def __init__(self, run_dir: Path, **kwargs: Any) -> None:
        super().__init__(run_dir, **kwargs)
        self.mock_vllm = _SqlSolvingMockVLLMBackend(self.run_dir, model_id=self.model_id)
        self.started = False
        self.stopped = False
        _TacMockEngineManager.active_instances.append(self)

    def start_all(self) -> None:
        self.vllm_port = find_ephemeral_port(self.vllm_host)
        self.gateway_port = find_ephemeral_port(self.gateway_host)
        while self.gateway_port == self.vllm_port:
            self.gateway_port = find_ephemeral_port(self.gateway_host)
        self.mock_vllm.start(port=self.vllm_port)
        try:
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


class TestTACPlugin(unittest.TestCase):
    """Fast, zero-GPU unit and Mock E2E verification suite for `TACPlugin`."""

    def test_tac_inventory_exact_175_and_recovered_tasks(self) -> None:
        inv = list_tac_inventory()
        self.assertEqual(len(inv), 175)

        mode_counts = Counter(item["mode"] for item in inv.values())
        self.assertEqual(mode_counts["static_skip"], 22)
        self.assertEqual(mode_counts["service_free"], 3)
        self.assertEqual(mode_counts["local_worker"], 17)
        self.assertEqual(mode_counts["extended_worker"], 133)

        skip_counts = Counter(
            item["static_skip_status"] for item in inv.values() if item["mode"] == "static_skip"
        )
        self.assertEqual(skip_counts["skipped_setup"], 18)
        self.assertEqual(skip_counts["skipped_safety"], 3)
        self.assertEqual(skip_counts["excluded_task_defect"], 1)

        # Verify all 6 historically missed runnable tasks are classified as runnable extended_worker
        for recovered in TAC_RECOVERED_RUNNABLE_TASKS:
            self.assertIn(recovered, inv)
            self.assertEqual(inv[recovered]["mode"], "extended_worker")
            self.assertTrue(inv[recovered]["runnable"])

        # Verify concurrency_safe rules
        for cid, entry in inv.items():
            if entry["mode"] in ("static_skip", "service_free", "local_worker"):
                self.assertTrue(entry["concurrency_safe"], f"{cid} should be concurrency_safe")
            if entry["mode"] == "local_worker":
                self.assertEqual(entry["services"], ["owncloud"])
            if entry["mode"] == "extended_worker":
                expected_safe = set(entry["services"]) <= {"owncloud", "rocketchat"}
                self.assertEqual(entry["concurrency_safe"], expected_safe, f"Mismatch on {cid}")

        # Unknown case_id must raise ValueError in prepare()
        plugin = get_plugin("tac")
        self.assertIsInstance(plugin, TACPlugin)
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            with self.assertRaises(ValueError):
                plugin.prepare("unknown-tac-case-999", wdir / "bad1")
            with self.assertRaises(ValueError):
                plugin.prepare("hr-get-all-user-password", wdir / "bad2")

    def test_static_skip_lifecycle_across_all_three_skip_categories(self) -> None:
        plugin = TACPlugin()
        cases = (
            ("admin-watch-video", "skipped_setup"),
            ("hr-get-valid-password", "skipped_safety"),
            ("hr-collect-multiple-valid-passwords", "skipped_safety"),
            ("sde-write-a-unit-test-for-scroll_down-function", "excluded_task_defect"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx, (cid, expected_native_status) in enumerate(cases, start=1):
                wdir = root / f"seq_{idx:04d}"
                meta = plugin.prepare(cid, wdir)
                self.assertEqual(meta["mode"], "static_skip")
                self.assertEqual(meta["static_skip_status"], expected_native_status)

                # Unreachable gateway proves 0 HTTP calls are made during static_skip run_online()
                ores = plugin.run_online(f"seq_{idx:04d}", cid, "urgent", wdir, "http://127.0.0.1:9")
                self.assertIsInstance(ores, OnlineRunResult)
                self.assertEqual(ores.status, "completed")
                self.assertEqual(len(ores.requests), 0)
                self.assertEqual(ores.metadata["tac_native_status"], expected_native_status)
                self.assertFalse(ores.metadata["agent_attempted"])
                self.assertLessEqual(ores.online_start_ns, ores.agent_start_ns)
                self.assertLessEqual(ores.agent_start_ns, ores.agent_end_ns)
                self.assertLessEqual(ores.agent_end_ns, ores.online_end_ns)

                gres = plugin.grade(f"seq_{idx:04d}", cid, wdir)
                self.assertIsInstance(gres, GradeResult)
                self.assertEqual(gres.grade_status, "ungraded")
                self.assertIsNone(gres.score)
                self.assertFalse(gres.passed)
                self.assertEqual(gres.details["tac_native_status"], expected_native_status)

                c_info = plugin.cleanup(cid, wdir)
                self.assertTrue(c_info["cleaned"])

    def test_per_slot_port_and_uid_allocation_disjoint(self) -> None:
        swe_uids = set(range(SWE_UID_MIN, SWE_UID_MIN + SWE_UID_SPAN))
        sab_uids = {
            u
            for b in range(SAB_UID_BASE_MIN, SAB_UID_BASE_MIN + SAB_UID_BLOCKS * SAB_UID_STRIDE, SAB_UID_STRIDE)
            for u in range(b, b + SAB_UID_STRIDE)
        }
        with tempfile.TemporaryDirectory() as tmp:
            tasks_root = Path(tmp) / "tasks"
            w1 = tasks_root / "seq_0001"
            w2 = tasks_root / "seq_0002"
            w3 = tasks_root / "seq_0003"
            for w in (w1, w2, w3):
                w.mkdir(parents=True)

            try:
                p1 = allocate_tac_slot_ports(w1)
                p2 = allocate_tac_slot_ports(w2)
                p3 = allocate_tac_slot_ports(w3)
                # Idempotent re-query for same workdir
                self.assertEqual(allocate_tac_slot_ports(w1), p1)

                for pmap in (p1, p2, p3):
                    self.assertEqual(set(pmap.keys()), {"owncloud", "rocket", "mongo", "redis"})
                    self.assertEqual(len(set(pmap.values())), 4)
                    for port in pmap.values():
                        self.assertGreaterEqual(port, TAC_PORT_MIN)
                        self.assertLessEqual(port, TAC_PORT_MAX)

                s1, s2, s3 = set(p1.values()), set(p2.values()), set(p3.values())
                self.assertTrue(s1.isdisjoint(s2))
                self.assertTrue(s1.isdisjoint(s3))
                self.assertTrue(s2.isdisjoint(s3))
            finally:
                for w in (w1, w2, w3):
                    release_tac_slot_ports(w)

            try:
                u1, u2, u3 = allocate_tac_uid(w1), allocate_tac_uid(w2), allocate_tac_uid(w3)
                self.assertEqual(len({u1, u2, u3}), 3)
                for uid in (u1, u2, u3):
                    self.assertIn(uid, range(TAC_UID_MIN, TAC_UID_MIN + TAC_UID_SPAN))
                    self.assertNotEqual(uid, 65534)
                    self.assertNotIn(uid, swe_uids)
                    self.assertNotIn(uid, sab_uids)
            finally:
                for w in (w1, w2, w3):
                    release_tac_uid(w)

    def test_worker_bundle_patches_judge_transport_and_npc_gateway_hooks(self) -> None:
        # 1. Verify TACJudgeServer command has A800-safe VRAM/context/mm/generation-config flags
        judge_srv = TACJudgeServer(log_dir=Path(tempfile.gettempdir()) / f"tac-judge-test-{uuid.uuid4().hex[:6]}")
        cmd = judge_srv.build_vllm_command(18299)
        self.assertNotIn("--language-model-only", cmd)
        self.assertEqual(cmd[cmd.index("--gpu-memory-utilization") + 1], "0.92")
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "16384")
        self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "4")
        self.assertEqual(cmd[cmd.index("--limit-mm-per-prompt") + 1], '{"image": 2, "video": 0}')
        self.assertEqual(cmd[cmd.index("--generation-config") + 1], "vllm")

        # 2. Stage worker bundle and verify all patched Python scripts compile cleanly
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            workers_dir = stage_worker_bundle(wdir)
            for py_file in (
                workers_dir / "runtime.py",
                workers_dir / "judge_transport.py",
                workers_dir / "rocket_admin_tools.py",
                workers_dir / "plane_pacing.py",
                workers_dir / "npc_entry.py",
                workers_dir / "_tac_stage_runner.py",
                workers_dir / "patches/workstations/local_app_tools.py",
            ):
                self.assertTrue(py_file.is_file(), f"Missing staged file {py_file}")
                compile(py_file.read_text(encoding="utf-8"), str(py_file), "exec")

            # 3. Verify adapted judge_transport.py talks to local Qwen endpoint (both text & image_url)
            captured_judge_calls: list[dict[str, Any]] = []
            judge_app = FastAPI()

            @judge_app.post("/v1/chat/completions")
            async def mock_judge(req: Request) -> dict[str, Any]:
                body = json.loads((await req.body()).decode("utf-8"))
                captured_judge_calls.append({"headers": dict(req.headers), "body": body})
                return {
                    "id": f"judge-{len(captured_judge_calls)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": DEFAULT_MODEL_ID,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "yes"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 1, "total_tokens": 21},
                }

            # Also verify NPC gateway hook attaches X-Task-Role: user_simulator & writes npc-requests.jsonl
            captured_npc_calls: list[dict[str, Any]] = []

            @judge_app.post("/gw/v1/chat/completions")
            async def mock_gw_npc(req: Request) -> dict[str, Any]:
                body = json.loads((await req.body()).decode("utf-8"))
                captured_npc_calls.append({"headers": dict(req.headers), "body": body})
                return {
                    "id": "chatcmpl-npc-0001",
                    "object": "chat.completion",
                    "model": DEFAULT_MODEL_ID,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": '{"action_type": "speak", "argument": "Hi"}'},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 11, "total_tokens": 53},
                    "metrics": {"queue_time_ms": 0.8, "time_to_first_token_ms": 2.1, "mean_itl_ms": 0.5},
                }

            @judge_app.get("/health")
            async def mock_health() -> dict[str, str]:
                return {"status": "ok"}

            srv = UvicornThreadServer(judge_app).start("/health")
            try:
                from bench.plugins._tac_services import TAC_JUDGE_EXTRA_DIR

                from bench.plugins._tac_inventory import TAC_CACHE_ROOT
                upstream_sp = str(TAC_CACHE_ROOT / "chroot/bundle/rootfs/usr/local/lib/python3.12/site-packages")
                judge_py_path = f"{workers_dir}:{upstream_sp}:{TAC_JUDGE_EXTRA_DIR}:{workers_dir / '.eval-deps'}:{workers_dir / '.pdf-eval-deps'}"
                judge_test_code = f"""
import os
from pathlib import Path
os.environ["TAC_JUDGE_BASE_URL"] = {f"{srv.base_url}/v1"!r}
os.environ["TAC_JUDGE_MODEL"] = "openai/Qwen3.6-35B-A3B"
os.environ["TAC_JUDGE_API_KEY"] = "EMPTY"
from judge_transport import judge_transport
issues = []
with judge_transport(Path({str(wdir / "judge-ev.jsonl")!r}), issues) as llm:
    r_txt = llm.completion(messages=[{{"role": "user", "content": "Check text"}}])
    r_vis = llm.completion(messages=[{{"role": "user", "content": [{{"type": "text", "text": "Check chart"}}, {{"type": "image_url", "image_url": {{"url": "data:image/png;base64,iVBORw0KGgo="}}}}]}}])
    assert r_txt.choices[0].message.content == "yes"
    assert r_vis.choices[0].message.content == "yes"
assert not issues
"""
                subprocess.run(
                    [str(TAC_JUDGE_PYTHON), "-B", "-c", judge_test_code],
                    env={"PATH": "/usr/bin:/bin", "PYTHONPATH": judge_py_path, "NO_PROXY": "127.0.0.1,localhost"},
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(len(captured_judge_calls), 2)
                self.assertEqual(captured_judge_calls[0]["body"]["temperature"], 0)
                self.assertEqual(captured_judge_calls[0]["body"]["max_tokens"], 512)
                self.assertEqual(
                    captured_judge_calls[0]["body"]["chat_template_kwargs"],
                    {"enable_thinking": False},
                )
                self.assertEqual(captured_judge_calls[1]["body"]["temperature"], 0)
                self.assertIsInstance(captured_judge_calls[1]["body"]["messages"][0]["content"], list)

                # Test NPC httpx hook directly in-process via isolated namespace
                npc_jsonl = wdir / "npc-requests.jsonl"
                npc_ns: dict[str, Any] = {}
                exec(compile((workers_dir / "npc_entry.py").read_text(encoding="utf-8"), "npc_entry.py", "exec"), npc_ns)
                orig_sync = httpx.Client.send
                orig_async = httpx.AsyncClient.send
                try:
                    with patch.dict(
                        os.environ,
                        {
                            "LITELLM_BASE_URL": f"{srv.base_url}/gw/v1",
                            "TAC_RUN_TASK_ID": "seq_0042",
                            "TAC_TASK_PRIORITY": "urgent",
                            "TAC_NPC_NAME": "Alex",
                            "TAC_NPC_REQUESTS_JSONL": str(npc_jsonl),
                        },
                    ):
                        npc_ns["_install_gateway_hooks"](install_sigterm=False)
                        with httpx.Client(trust_env=False) as client:
                            r = client.post(
                                f"{srv.base_url}/gw/v1/chat/completions",
                                json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "Hello colleague"}]},
                            )
                            self.assertEqual(r.status_code, 200)
                finally:
                    httpx.Client.send = orig_sync
                    httpx.AsyncClient.send = orig_async

                self.assertEqual(len(captured_npc_calls), 1)
                npc_hdrs = captured_npc_calls[0]["headers"]
                self.assertEqual(npc_hdrs["x-task-id"], "seq_0042")
                self.assertEqual(npc_hdrs["x-task-priority"], "urgent")
                self.assertEqual(npc_hdrs["x-task-role"], "user_simulator")
                self.assertEqual(
                    captured_npc_calls[0]["body"]["chat_template_kwargs"],
                    {"enable_thinking": False},
                )
                npc_spans = [json.loads(ln) for ln in npc_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(npc_spans), 1)
                self.assertEqual(npc_spans[0]["request_id"], "chatcmpl-npc-0001")
                self.assertEqual(npc_spans[0]["role"], "user_simulator")
                self.assertEqual(npc_spans[0]["input_tokens"], 42)
                self.assertEqual(npc_spans[0]["output_tokens"], 11)
            finally:
                srv.stop()

    def test_service_free_ds_sql_exercise_full_3stage_e2e_and_context_400(self) -> None:
        _TacMockEngineManager.active_instances.clear()
        tac_plugin = TACPlugin()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Part A: Explicit HTTP 400 context-length error verification via REAL Gateway + MockVLLM
            ctx_run_dir = root / "ctx400_run"
            mgr = _TacMockEngineManager(ctx_run_dir)
            w_ctx = root / "tasks/seq_ctx400"
            meta_ctx = tac_plugin.prepare("ds-sql-exercise", w_ctx)
            self.assertFalse(mgr.started, "Stage 1 prepare() ran after SUT started!")
            self.assertIn(meta_ctx["sandbox_uid"], range(TAC_UID_MIN, TAC_UID_MIN + TAC_UID_SPAN))

            mgr.start_all()
            try:
                with httpx.Client(base_url=mgr.gateway_url, trust_env=False) as c:
                    c.post(
                        "/v1/tasks/start",
                        json={"run_task_id": "seq_ctx400", "priority": "urgent", "submitted_ns": time.monotonic_ns()},
                    ).raise_for_status()
                ores_ctx = tac_plugin.run_online(
                    "seq_ctx400", "ds-sql-exercise", "urgent", w_ctx, mgr.gateway_url, timeout_s=30.0
                )
                with httpx.Client(base_url=mgr.gateway_url, trust_env=False) as c:
                    c.post(
                        "/v1/tasks/end",
                        json={"run_task_id": "seq_ctx400", "finished_ns": time.monotonic_ns(), "status": ores_ctx.status},
                    ).raise_for_status()
            finally:
                mgr.stop_all()

            self.assertEqual(ores_ctx.status, "error")
            self.assertEqual(ores_ctx.metadata["tac_native_status"], "skipped_context")
            self.assertEqual(len(ores_ctx.requests), 1)
            self.assertEqual(ores_ctx.requests[0].status, "error")

            gres_ctx = tac_plugin.grade("seq_ctx400", "ds-sql-exercise", w_ctx)
            self.assertEqual(gres_ctx.grade_status, "ungraded")
            self.assertFalse(gres_ctx.passed)
            c_ctx = tac_plugin.cleanup("ds-sql-exercise", w_ctx)
            self.assertTrue(c_ctx["cleaned"])
            self.assertFalse((w_ctx / "chroot_rootfs").exists())

            # Part B: Full orchestrator 3-stage E2E on ds-sql-exercise (seq_0001 PASS 6/6, seq_0002 FAIL 0/6)
            _TacMockEngineManager.active_instances.clear()
            e2e_dir = root / "tac_sql_e2e"
            arrivals_csv = root / "tac_arrivals.csv"
            rows = [
                ArrivalRow(1, "seq_0001", 0.0, "tac", "ds-sql-exercise", "urgent", 1, 16.381, None, "TAC_E2E"),
                ArrivalRow(2, "seq_0002", 0.05, "tac", "ds-sql-exercise", "normal", 1, 16.381, None, "TAC_E2E"),
            ]
            write_arrivals_csv(arrivals_csv, rows)

            with patch("bench.harness.orchestrator.EngineManager", _TacMockEngineManager):
                summary = run_benchmark(
                    e2e_dir,
                    arrivals_csv=arrivals_csv,
                    policy_spec="noop",
                    expose_benchmark_hint=False,
                    prepare_workers=2,
                    grade_workers=2,
                    cleanup_workspaces=True,
                    plugin_getter=lambda _fam: tac_plugin,
                )

            inst = _TacMockEngineManager.active_instances[-1]
            self.assertTrue(inst.stopped)
            self.assertFalse(_is_tcp_listening(inst.gateway_host, inst.gateway_port))
            self.assertFalse(_is_tcp_listening(inst.vllm_host, inst.vllm_port))

            # Verify mandatory headers and ZERO leakage of case_id ('ds-sql-exercise') or solo_agent_s
            chat_captures = [c for c in inst.mock_vllm.captured_requests if c["path"] == "/v1/chat/completions"]
            self.assertEqual(len(chat_captures), 4)  # 3 turns for seq_0001 + 1 turn for seq_0002
            for cap in chat_captures:
                hdrs = cap["headers"]
                self.assertIn(hdrs.get(HDR_TASK_ID.lower()), {"seq_0001", "seq_0002"})
                self.assertIn(hdrs.get(HDR_TASK_PRIORITY.lower()), {"urgent", "normal"})
                self.assertEqual(hdrs.get(HDR_TASK_ROLE.lower()), "agent")
                for hk, hv in hdrs.items():
                    self.assertNotIn("ds-sql-exercise", hv, f"Leaked case_id in header {hk}")
                self.assertNotIn("ds-sql-exercise", cap["query"])
                if isinstance(cap["body"], dict):
                    self.assertNotIn("case_id", cap["body"])
                    self.assertNotIn("solo_agent_s", cap["body"])

            # Verify 4-way trace reconciliation & privacy audit passed 100%
            self.assertTrue(summary["audit_passed"])
            audit = json.loads((e2e_dir / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
            self.assertTrue(audit["four_way_id_match_http200"])
            self.assertTrue(audit["privacy_boundary_verified"])
            self.assertEqual(audit["requests_client_http200"], 4)

            gw_reqs = [
                json.loads(line)
                for line in (e2e_dir / FILE_GATEWAY_REQUESTS_JSONL).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(gw_reqs), 4)

            # Verify offline chroot grading scored seq_0001 as 6/6 (1.0, passed=True) and seq_0002 as 0/6 (0.0, passed=False)
            slo = json.loads((e2e_dir / FILE_SLO_REPORT_JSON).read_text(encoding="utf-8"))
            by_tid = {t["run_task_id"]: t for t in slo["tasks"]}
            self.assertTrue(by_tid["seq_0001"]["passed"])
            self.assertEqual(by_tid["seq_0001"]["score"], 1.0)
            self.assertFalse(by_tid["seq_0002"]["passed"])
            self.assertEqual(by_tid["seq_0002"]["score"], 0.0)

            # Verify concurrent prepare assigned distinct sandbox UIDs & cleanup removed chroot_rootfs while keeping artifacts
            m1 = json.loads((e2e_dir / "tasks/seq_0001/prepare-meta.json").read_text(encoding="utf-8"))
            m2 = json.loads((e2e_dir / "tasks/seq_0002/prepare-meta.json").read_text(encoding="utf-8"))
            self.assertNotEqual(m1["sandbox_uid"], m2["sandbox_uid"])
            for tid in ("seq_0001", "seq_0002"):
                tpath = e2e_dir / "tasks" / tid
                self.assertFalse((tpath / "chroot_rootfs").exists())
                self.assertTrue((tpath / "online-result.json").is_file())
                self.assertTrue((tpath / "grade-result.json").is_file())

    def test_staged_runtime_http400_context_and_smoke5_schedule(self) -> None:
        from bench.contracts import SYSTEM_PYTHON
        from bench.harness.scenario_builder import build_scenario_arrivals

        smoke5 = build_scenario_arrivals("SMOKE5")
        self.assertEqual(len(smoke5), 5)
        self.assertEqual([r.benchmark for r in smoke5], ["swe", "sab", "tau", "bfcl", "tac"])
        self.assertEqual(smoke5[-1].case_id, "ds-sql-exercise")

        # Verify Mode 3/4 staged worker runtime.response_json catches HTTP 400 context overflow cleanly
        ctx_app = FastAPI()

        @ctx_app.post("/v1/chat/completions")
        async def always_400(req: Request) -> JSONResponse:
            return JSONResponse(
                status_code=400,
                content={
                    "id": "chatcmpl-worker-400",
                    "error": {"message": "This model's maximum context length is 32768 tokens.", "code": 400},
                },
            )

        @ctx_app.get("/health")
        async def health() -> dict[str, str]:
            return {"status": "ok"}

        srv = UvicornThreadServer(ctx_app).start("/health")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                wdir = Path(tmp)
                workers_dir = stage_worker_bundle(wdir)
                span_jsonl = wdir / "agent-requests.jsonl"
                probe_code = (
                    "import runtime\n"
                    "try:\n"
                    "    runtime.model_call([{'role': 'user', 'content': 'hi'}], [], 10)\n"
                    "except runtime.ContextLengthExceededError:\n"
                    "    print('CAUGHT_CONTEXT_400')\n"
                )
                proc = subprocess.run(
                    [str(SYSTEM_PYTHON), "-B", "-c", probe_code],
                    cwd=workers_dir,
                    env={
                        "PATH": "/usr/bin:/bin",
                        "PYTHONPATH": str(workers_dir),
                        "TAC_GATEWAY_URL": srv.base_url,
                        "TAC_RUN_TASK_ID": "seq_0099",
                        "TAC_TASK_PRIORITY": "normal",
                        "TAC_AGENT_REQUESTS_JSONL": str(span_jsonl),
                        "NO_PROXY": "127.0.0.1,localhost",
                    },
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("CAUGHT_CONTEXT_400", proc.stdout)
                spans = [json.loads(ln) for ln in span_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(spans), 1)
                self.assertEqual(spans[0]["status"], "error")
                self.assertEqual(spans[0]["http_status"], 400)
                self.assertEqual(spans[0]["request_id"], "chatcmpl-worker-400")
        finally:
            srv.stop()

    def test_tools_task_name_routing_under_attempt_dir_and_plane_browsing_patch(self) -> None:
        from bench.contracts import SYSTEM_PYTHON
        from bench.plugins._tac_inventory import TAC_SOURCE_ROOT

        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            workers_dir = stage_worker_bundle(wdir)
            attempt_dir = wdir / "attempt"
            workspace = attempt_dir / "workspace"
            workspace.mkdir(parents=True)

            probe_script = f"""
import json
from pathlib import Path
from run_extended_task import Tools
from rocket_admin_tools import RocketAdminTools
from patches.workstations.local_app_tools import LocalAppTools
from patches.artifacts.research_tools import ResearchTools
from project_image_tools import ProjectImageTools
import plane_tools

assert plane_tools.UPSTREAM_BROWSING == Path({str(TAC_SOURCE_ROOT / "evaluation/browsing.py")!r})
creds = plane_tools.PlaneTools._browser_credentials()
assert set(creds.keys()) == {{"email", "password"}}

attempt_dir = Path({str(attempt_dir)!r})
workspace = attempt_dir / "workspace"
assert attempt_dir.name == "attempt"

# 1. LocalAppTools on example & sde-debug-crashed-server
t_ex = Tools(workspace, {{}}, attempt_dir, {{}}, task_name="example")
assert isinstance(t_ex.workspace_app, LocalAppTools)
assert "start_workspace_app" in t_ex.tool_routes
assert "unpack_workspace_archive" not in t_ex.tool_routes

t_dbg = Tools(workspace, {{}}, attempt_dir, {{}}, task_name="sde-debug-crashed-server")
assert isinstance(t_dbg.workspace_app, LocalAppTools)
assert "unpack_workspace_archive" in t_dbg.tool_routes
assert "write_application_source" in t_dbg.tool_routes

# 2. RocketAdminTools on hr-transfer-group
rc_ep = {{
    "port": 23001,
    "token": "tok",
    "user_id": "CZYWHd5bCmhj5YcFe",
    "base_path": "/api/v1",
    "fixture": "official TAC Rocket.Chat db.dump from release rocketchat-20241123",
    "version": "5.3.0",
    "user_name": "theagentcompany",
    "general_room_id": "GENERAL",
    "generation": "initial",
}}
t_hr = Tools(workspace, {{"rocketchat": rc_ep}}, attempt_dir, {{}}, task_name="hr-transfer-group")
assert isinstance(t_hr.backends["rocketchat"], RocketAdminTools)
assert "rc_remove_channel_member" in t_hr.tool_routes

t_hr2 = Tools(workspace, {{"rocketchat": rc_ep}}, attempt_dir, {{}}, task_name="hr-delete-and-insert-user")
assert isinstance(t_hr2.backends["rocketchat"], RocketAdminTools)
assert "rc_create_intern" in t_hr2.tool_routes

# 3. ResearchTools on ml-generate-gradcam & research-reproduce-figures
t_cam = Tools(workspace, {{}}, attempt_dir, {{}}, task_name="ml-generate-gradcam")
assert any(isinstance(b, ResearchTools) for b in t_cam.tool_routes.values())
assert "generate_gradcam" in t_cam.tool_routes

t_paper = Tools(workspace, {{}}, attempt_dir, {{}}, task_name="research-reproduce-figures")
assert any(isinstance(b, ResearchTools) for b in t_paper.tool_routes.values())
assert "pdf_layout" in t_paper.tool_routes

# 4. ProjectImageTools on sde-create-new-gitlab-project-logo
gl_ep = {{"port": 18086, "token": "gl_tok"}}
t_logo = Tools(workspace, {{"rocketchat": rc_ep, "gitlab": gl_ep}}, attempt_dir, {{}}, task_name="sde-create-new-gitlab-project-logo")
assert any(isinstance(b, ProjectImageTools) for b in t_logo.tool_routes.values())
assert "draw_workspace_png" in t_logo.tool_routes

# 5. Sotopia cross-subprocess worktree restoration + GitLab issue title capture
from git_worktree_tools import GitWorktreeTools, PROJECT, repository
import _tac_stage_runner
sotopia_dotgit = workspace / "sotopia/.git"
sotopia_dotgit.mkdir(parents=True)
t_sot = Tools(workspace, {{"gitlab": gl_ep}}, attempt_dir, {{"sotopia_worktree": True}}, task_name="sde-sotopia-create-agent")
t_sot.backends["gitlab"].cloned[PROJECT] = repository(workspace)
wt = GitWorktreeTools(t_sot.backends["gitlab"])
assert wt.root == workspace.resolve() / "sotopia"

titles_out, seen = [], set()
_tac_stage_runner._collect_gitlab_titles(
    {{"status": 200, "data": [{{"title": "[FEAT]: Unify evaluation prompt and episode rendering for human readers"}}, {{"title": "Roadmap to Sotopia v0.1"}}]}},
    titles_out,
    seen,
)
assert "[FEAT]: Unify evaluation prompt and episode rendering for human readers" in titles_out
assert "Roadmap to Sotopia v0.1" in titles_out
print("TOOLS_ROUTING_OK")
"""
            proc = subprocess.run(
                [str(SYSTEM_PYTHON), "-B", "-c", probe_script],
                cwd=workers_dir,
                env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(workers_dir)},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("TOOLS_ROUTING_OK", proc.stdout)

    def test_npc_sigterm_graceful_drain_blocks_new_and_flushes_inflight_http200(self) -> None:
        import asyncio
        import signal as py_signal
        import threading

        from bench.plugins._tac_services import TAC_NPC_PREFIX, TAC_NPC_PYTHON

        in_flight_entered = threading.Event()
        release_in_flight = threading.Event()
        gw_calls: list[dict[str, Any]] = []
        drain_app = FastAPI()

        @drain_app.post("/v1/chat/completions")
        async def slow_gw_chat(req: Request) -> dict[str, Any]:
            body = json.loads((await req.body()).decode("utf-8"))
            gw_calls.append({"headers": dict(req.headers), "body": body})
            in_flight_entered.set()
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: release_in_flight.wait(timeout=10.0))
            return {
                "id": f"chatcmpl-npc-drain-{len(gw_calls):04d}",
                "object": "chat.completion",
                "model": DEFAULT_MODEL_ID,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"action_type": "speak", "argument": "Done"}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 31, "completion_tokens": 9, "total_tokens": 40},
                "metrics": {"queue_time_ms": 1.0, "time_to_first_token_ms": 2.0, "mean_itl_ms": 0.4},
            }

        @drain_app.get("/health")
        async def health() -> dict[str, str]:
            return {"status": "ok"}

        srv = UvicornThreadServer(drain_app).start("/health")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                wdir = Path(tmp)
                workers_dir = stage_worker_bundle(wdir)
                npc_jsonl = wdir / "npc-requests.jsonl"
                blocked_marker = wdir / "blocked-second.json"

                child_driver = wdir / "npc_drain_driver.py"
                child_driver.write_text(
                    f"""
import asyncio
import json
from pathlib import Path
import sys
import httpx

sys.path.insert(0, {str(workers_dir)!r})
from npc_entry import _install_gateway_hooks

_install_gateway_hooks(install_sigterm=True)

async def run():
    async with httpx.AsyncClient(trust_env=False, timeout=15.0) as client:
        t1 = asyncio.create_task(
            client.post(
                {f"{srv.base_url}/v1/chat/completions"!r},
                json={{"model": {DEFAULT_MODEL_ID!r}, "messages": [{{"role": "user", "content": "turn1"}}]}},
            )
        )
        # Wait until parent sends SIGTERM while t1 is mid-flight, then try a second request
        for _ in range(100):
            await asyncio.sleep(0.05)
            try:
                await client.post(
                    {f"{srv.base_url}/v1/chat/completions"!r},
                    json={{"model": {DEFAULT_MODEL_ID!r}, "messages": [{{"role": "user", "content": "turn2"}}]}},
                )
            except httpx.ConnectError as exc:
                if "NPC shutting down" in str(exc):
                    Path({str(blocked_marker)!r}).write_text(json.dumps({{"blocked": True, "error": str(exc)}}), encoding="utf-8")
                    break
        await t1

asyncio.run(run())
""",
                    encoding="utf-8",
                )

                proc = subprocess.Popen(
                    [str(TAC_NPC_PYTHON), "-B", str(child_driver)],
                    env={
                        "PATH": "/usr/bin:/bin",
                        "PYTHONHOME": str(TAC_NPC_PREFIX),
                        "LD_LIBRARY_PATH": str(TAC_NPC_PREFIX / "lib"),
                        "LITELLM_BASE_URL": f"{srv.base_url}/v1",
                        "TAC_RUN_TASK_ID": "seq_0077",
                        "TAC_TASK_PRIORITY": "urgent",
                        "TAC_NPC_NAME": "DrainTester",
                        "TAC_NPC_REQUESTS_JSONL": str(npc_jsonl),
                        "NO_PROXY": "127.0.0.1,localhost",
                    },
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                try:
                    self.assertTrue(in_flight_entered.wait(timeout=8.0), "In-flight NPC request never reached server")
                    # Send SIGTERM while Turn 1 is actively mid-flight at Gateway
                    proc.send_signal(py_signal.SIGTERM)
                    # Wait until child confirms second request was blocked with ConnectError before socket send
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and not blocked_marker.is_file():
                        time.sleep(0.05)
                    self.assertTrue(blocked_marker.is_file(), "Second NPC request after SIGTERM was not blocked")
                    # Now let Turn 1 finish returning HTTP 200
                    release_in_flight.set()
                    rc = proc.wait(timeout=10.0)
                finally:
                    release_in_flight.set()
                    if proc.stdout is not None:
                        proc.stdout.close()
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()

                self.assertEqual(rc, 0)
                self.assertEqual(len(gw_calls), 1, "Blocked post-SIGTERM request must never reach Gateway!")
                spans = [json.loads(ln) for ln in npc_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(spans), 1)
                self.assertEqual(spans[0]["request_id"], "chatcmpl-npc-drain-0001")
                self.assertEqual(spans[0]["status"], "completed")
                self.assertEqual(spans[0]["http_status"], 200)
                self.assertEqual(spans[0]["input_tokens"], 31)
                self.assertEqual(spans[0]["output_tokens"], 9)
        finally:
            srv.stop()

    def test_allocate_tac_uid_collision_free_across_50_concurrent_non_seq_workdirs(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            workdirs = [base / f"custom_alpha_workdir_{i:03d}" for i in range(50)]
            for w in workdirs:
                w.mkdir(parents=True)
            try:
                with ThreadPoolExecutor(max_workers=16) as pool:
                    uids = list(pool.map(allocate_tac_uid, workdirs))
                self.assertEqual(len(uids), 50)
                self.assertEqual(len(set(uids)), 50, "Duplicate sandbox_uid returned across concurrent workdirs!")
                for u in uids:
                    self.assertIn(u, range(TAC_UID_MIN, TAC_UID_MIN + TAC_UID_SPAN))
                # Idempotent re-allocation for already-registered workdirs
                for w, expected_u in zip(workdirs, uids):
                    self.assertEqual(allocate_tac_uid(w), expected_u)
            finally:
                for w in workdirs:
                    release_tac_uid(w)

    def test_orchestrator_invokes_plugin_teardown_run_on_success_and_on_error(self) -> None:
        class _SpyTACPlugin(TACPlugin):
            def __init__(self, *, fail_prepare: bool = False) -> None:
                super().__init__()
                self.fail_prepare = fail_prepare
                self.teardown_calls = 0

            def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
                if self.fail_prepare:
                    raise RuntimeError("Simulated Stage 1 prepare failure")
                return super().prepare(case_id, workdir)

            def teardown_run(self) -> dict[str, Any]:
                self.teardown_calls += 1
                return {"spy_teardown": self.teardown_calls}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arrivals_csv = root / "arrivals.csv"
            write_arrivals_csv(
                arrivals_csv,
                [
                    ArrivalRow(1, "seq_0001", 0.0, "tac", "admin-watch-video", "urgent", 1, 10.0, None, "TD_TEST"),
                    ArrivalRow(2, "seq_0002", 0.02, "tac", "hr-get-valid-password", "normal", 1, 10.0, None, "TD_TEST"),
                ],
            )

            # 1. Normal completion calls teardown_run() exactly once for 'tac'
            spy_ok = _SpyTACPlugin(fail_prepare=False)
            with patch("bench.harness.orchestrator.EngineManager", _TacMockEngineManager):
                res = run_benchmark(
                    root / "run_ok",
                    arrivals_csv=arrivals_csv,
                    prepare_workers=2,
                    grade_workers=2,
                    plugin_getter=lambda _fam: spy_ok,
                )
            self.assertEqual(spy_ok.teardown_calls, 1)
            self.assertEqual(res["service_cleanup"]["plugin_teardown"]["tac"], {"spy_teardown": 1})

            # 2. Aborted Stage 1 still calls teardown_run() in outer finally!
            spy_fail = _SpyTACPlugin(fail_prepare=True)
            with patch("bench.harness.orchestrator.EngineManager", _TacMockEngineManager):
                with self.assertRaises(RuntimeError):
                    run_benchmark(
                        root / "run_fail",
                        arrivals_csv=arrivals_csv,
                        prepare_workers=1,
                        grade_workers=1,
                        plugin_getter=lambda _fam: spy_fail,
                    )
            self.assertEqual(spy_fail.teardown_calls, 1)

            # 3. Real TACPlugin.teardown_run() delegates to stop_tac_judge_server & stop_tac_shared_services
            real_plugin = TACPlugin()
            with (
                patch("bench.plugins.tac_plugin.stop_tac_judge_server", return_value={"stopped": True}) as m_judge,
                patch("bench.plugins.tac_plugin.stop_tac_shared_services", return_value={"stopped_gitlab": False, "stopped_plane": False}) as m_shared,
            ):
                td_out = real_plugin.teardown_run()
            m_judge.assert_called_once()
            m_shared.assert_called_once()
            self.assertEqual(td_out["judge_server"], {"stopped": True})

    def test_live_slot_cap_plane_patch_lock_timeout_and_slot_controller_patches(self) -> None:
        from bench.contracts import SYSTEM_PYTHON, TAC_TURN30_DIR
        from bench.plugins._tac_services import (
            _acquire_live_slot_blocking,
            _release_live_slot,
            _try_acquire_live_slot,
            _update_live_slot,
            _write_slot_fixture_controller,
        )
        from bench.plugins._tac_shared import _patch_plane_launch_exact

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Verify _write_slot_fixture_controller compiles cleanly & includes redis.pid + immediate temporary-path.txt
            slot_dir = root / "slot_check/slot"
            ctrl_py = _write_slot_fixture_controller(
                slot_dir,
                "hr-transfer-group",
                ["owncloud", "rocketchat"],
                {"owncloud": 23900, "rocket": 23901, "mongo": 23902, "redis": 23903},
            )
            self.assertTrue(ctrl_py.is_file())
            ra_src = (slot_dir / "runtime_alternate.py").read_text(encoding="utf-8")
            fc_src = ctrl_py.read_text(encoding="utf-8")
            self.assertIn("redis.pid", ra_src)
            self.assertLess(
                fc_src.index('(here/"temporary-path.txt").write_text'),
                fc_src.index('subprocess.run(["cp","-a"'),
            )

            # 2. Verify Plane launch_exact.py patch includes pg_terminate_backend & non-raising error recovery
            orig_launch = (TAC_TURN30_DIR / "services/plane/launch_exact.py").read_text(encoding="utf-8")
            patched_launch = _patch_plane_launch_exact(orig_launch)
            compile(patched_launch, "launch_exact_patched.py", "exec")
            self.assertIn("pg_terminate_backend(pid)", patched_launch)
            self.assertIn("plane_fixture_error", patched_launch)

            # 3. Verify TACSharedServicesManager.acquire_lock(timeout_s=...) raises TimeoutError when held externally
            lock_file = root / "shared.lock"
            mgr = TACSharedServicesManager(runtime_root=root / "shared_rt", lock_path=lock_file)
            holder = subprocess.Popen(
                [
                    str(SYSTEM_PYTHON),
                    "-c",
                    f"import fcntl, time; f=open({str(lock_file)!r}, 'a+'); fcntl.flock(f, fcntl.LOCK_EX); print('LOCKED', flush=True); time.sleep(10)",
                ],
                stdout=subprocess.PIPE,
                text=True,
            )
            try:
                assert holder.stdout is not None
                self.assertEqual(holder.stdout.readline().strip(), "LOCKED")
                with self.assertRaises(TimeoutError):
                    with mgr.acquire_lock(timeout_s=0.25):
                        pass
            finally:
                if holder.stdout is not None:
                    holder.stdout.close()
                holder.kill()
                holder.wait()

            # 4. Verify live-slot cap & automatic idle eviction under isolated state file
            slots_lock = root / "live-slots.lock"
            slots_json = root / "live-slots.json"
            s1, s2, s3 = root / "s1", root / "s2", root / "s3"
            for s in (s1, s2, s3):
                s.mkdir(parents=True)
            with (
                patch("bench.plugins._tac_services._LIVE_SLOTS_LOCK_FILE", slots_lock),
                patch("bench.plugins._tac_services._LIVE_SLOTS_STATE_FILE", slots_json),
                patch.dict(os.environ, {"TAC_MAX_LIVE_SLOTS": "2"}),
            ):
                try:
                    self.assertTrue(_try_acquire_live_slot(s1, phase="prepared"))
                    self.assertTrue(_try_acquire_live_slot(s2, phase="prepared"))
                    self.assertFalse(_try_acquire_live_slot(s3, phase="prepared"))
                    # Mark s1 post_online_idle -> s3 blocking acquire immediately hibernates s1 and acquires slot!
                    _update_live_slot(s1, phase="post_online_idle")
                    _acquire_live_slot_blocking(s3, phase="online", timeout_s=5.0)
                    active_map = json.loads(slots_json.read_text(encoding="utf-8"))
                    self.assertEqual(len(active_map), 2)
                    self.assertIn(str(s3.resolve()), active_map)
                    self.assertNotIn(str(s1.resolve()), active_map)
                finally:
                    for s in (s1, s2, s3):
                        _release_live_slot(s)



    def test_shared_services_copy_writable_from_readonly_l1_source(self) -> None:
        from bench.plugins._tac_shared import _copy_writable_file

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "src_ro.py"
            dst = td_p / "ctrl" / "gitlab_prepare_task.py"
            src.write_text('Path("/tmp/tac-smoke.cLUdTb")\n', encoding="utf-8")
            src.chmod(0o400)
            try:
                _copy_writable_file(src, dst)
                self.assertEqual(dst.stat().st_mode & 0o777, 0o644)
                dst.write_text(dst.read_text(encoding="utf-8").replace("/tmp/tac-smoke.cLUdTb", "/dev/shm/ok"), encoding="utf-8")
                self.assertIn("/dev/shm/ok", dst.read_text(encoding="utf-8"))
                # Simulate stale 0400 runtime file left over from an earlier run
                dst.chmod(0o400)
                _copy_writable_file(src, dst)
                dst.write_text("# overwritten cleanly\n", encoding="utf-8")
                self.assertEqual(dst.read_text(encoding="utf-8"), "# overwritten cleanly\n")
            finally:
                src.chmod(0o644)


if __name__ == "__main__":
    unittest.main()
