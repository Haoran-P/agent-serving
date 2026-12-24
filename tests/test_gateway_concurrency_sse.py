"""Checklist #2: Gateway high concurrency, fragmented SSE, passthrough, SlowPolicy, and fault recovery."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import time
from typing import Any, AsyncIterator
import unittest

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import httpx

from bench.contracts import (
    DEFAULT_MODEL_ID,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_GATEWAY_TASKS_JSONL,
     FILE_VLLM_HTTP_JSONL,
    HDR_TASK_ID,
    HDR_TASK_PRIORITY,
    HDR_TASK_ROLE,
    ROUTE_CHAT_COMPLETIONS,
    ROUTE_HEALTH,
    ROUTE_MODELS,
    ROUTE_TASK_END,
    ROUTE_TASK_START,
    ROUTE_TOKENIZE,
)
from bench.gateway.policy import NoOpPolicy, load_policy
from bench.gateway.server import create_gateway_app
from tests.mock_vllm import (
    MockVLLMBackend,
    RaisingPolicy,
    SlowPolicy,
    UvicornThreadServer,
    find_ephemeral_port,
)


def _parse_sse_events(raw_bytes: bytes) -> tuple[list[dict[str, Any]], bool]:
    chunks: list[dict[str, Any]] = []
    saw_done = False
    for raw_line in raw_bytes.splitlines():
        line = raw_line.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            saw_done = True
        elif payload:
            chunks.append(json.loads(payload.decode("utf-8")))
    return chunks, saw_done


class TestGatewayConcurrencySSEAndFaults(unittest.TestCase):
    """High-concurrency mixed workload, cross-line SSE chunking, slow policy clock chain, and fault tests."""

    def test_policy_loader_valid_and_invalid_specs(self) -> None:
        self.assertIsInstance(load_policy("noop"), NoOpPolicy)
        self.assertIsInstance(load_policy("  NOOP "), NoOpPolicy)
        self.assertIsInstance(load_policy(""), NoOpPolicy)
        SlowPolicy.instances.clear()
        loaded = load_policy("tests.mock_vllm:SlowPolicy")
        self.assertIsInstance(loaded, SlowPolicy)
        for bad_spec in ("invalid_no_colon", "tests.mock_vllm:", ":SlowPolicy", "tests.mock_vllm:MissingCls"):
            with self.assertRaises(ValueError):
                load_policy(bad_spec)
        with self.assertRaises(TypeError):
            load_policy("json:dumps")

    def test_high_concurrency_mixed_fragmented_sse_nonstream_and_passthrough(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mock_vllm = MockVLLMBackend(run_dir).start()
            self.addCleanup(mock_vllm.stop)

            gw_app = create_gateway_app(vllm_base_url=mock_vllm.base_url, run_dir=run_dir)
            gw_srv = UvicornThreadServer(gw_app).start("/gateway/health")
            self.addCleanup(gw_srv.stop)

            async def _run_burst() -> None:
                async with httpx.AsyncClient(
                    base_url=gw_srv.base_url, trust_env=False, timeout=20.0
                ) as client:
                    # Register 8 tasks (4 urgent, 4 normal) concurrently
                    num_tasks = 8
                    await asyncio.gather(
                        *(
                            client.post(
                                ROUTE_TASK_START,
                                json={
                                    "run_task_id": f"seq_{i:04d}",
                                    "priority": "urgent" if i % 2 == 1 else "normal",
                                    "submitted_ns": time.monotonic_ns(),
                                },
                            )
                            for i in range(1, num_tasks + 1)
                        )
                    )

                    async def _worker_call(idx: int) -> dict[str, Any]:
                        tid = f"seq_{(idx % num_tasks) + 1:04d}"
                        prio = "urgent" if ((idx % num_tasks) + 1) % 2 == 1 else "normal"
                        role = "user_simulator" if idx % 3 == 0 else "agent"
                        is_stream = idx % 2 == 0
                        extra_hdrs = {
                            HDR_TASK_ID: tid,
                            HDR_TASK_PRIORITY: prio,
                            HDR_TASK_ROLE: role,
                        }
                        if is_stream and idx % 4 == 0:
                            # Test SSE stream whose final `data: [DONE]` has NO trailing newline
                            extra_hdrs["X-Mock-Fault"] = "no_trailing_nl"

                        if idx % 5 == 0:
                            # Interleave passthrough /tokenize with query params, /v1/models, /health
                            h_resp, m_resp, t_resp = await asyncio.gather(
                                client.get(ROUTE_HEALTH),
                                client.get(ROUTE_MODELS),
                                client.post(
                                    f"{ROUTE_TOKENIZE}?echo_tag=task_{idx}",
                                    headers=extra_hdrs,
                                    json={
                                        "model": DEFAULT_MODEL_ID,
                                        "messages": [{"role": "user", "content": f"tokenize {idx}"}],
                                    },
                                ),
                            )
                            self.assertEqual(h_resp.status_code, 200)
                            self.assertEqual(m_resp.status_code, 200)
                            self.assertEqual(m_resp.json()["data"][0]["id"], DEFAULT_MODEL_ID)
                            self.assertEqual(t_resp.status_code, 200)
                            self.assertEqual(t_resp.json()["query_echo"], f"echo_tag=task_{idx}")
                            self.assertGreater(t_resp.json()["count"], 0)

                        payload = {
                            "model": DEFAULT_MODEL_ID,
                            "messages": [{"role": "user", "content": f"Concurrent turn {idx}"}],
                            "stream": is_stream,
                        }
                        if is_stream:
                            async with client.stream(
                                "POST", ROUTE_CHAT_COMPLETIONS, headers=extra_hdrs, json=payload
                            ) as resp:
                                self.assertEqual(resp.status_code, 200)
                                self.assertIn("text/event-stream", resp.headers.get("content-type", ""))
                                raw_chunks = [chunk async for chunk in resp.aiter_bytes() if chunk]
                            raw_sse = b"".join(raw_chunks)
                            sse_objs, saw_done = _parse_sse_events(raw_sse)
                            self.assertTrue(saw_done)
                            self.assertGreaterEqual(len(sse_objs), 3)
                            text = "".join(
                                (c.get("choices") or [{}])[0].get("delta", {}).get("content", "")
                                for c in sse_objs
                                if c.get("choices")
                            )
                            self.assertEqual(text, "Hello world!")
                            usage_chunks = [c["usage"] for c in sse_objs if c.get("usage")]
                            self.assertEqual(len(usage_chunks), 1)
                            metrics_chunks = [c["metrics"] for c in sse_objs if c.get("metrics")]
                            self.assertTrue(len(metrics_chunks) >= 1)
                            return {
                                "id": sse_objs[0]["id"],
                                "streamed": True,
                                "usage": usage_chunks[0],
                            }
                        else:
                            resp = await client.post(ROUTE_CHAT_COMPLETIONS, headers=extra_hdrs, json=payload)
                            self.assertEqual(resp.status_code, 200)
                            body = resp.json()
                            self.assertIn("id", body)
                            self.assertIn("usage", body)
                            self.assertIn("metrics", body)
                            return {
                                "id": body["id"],
                                "streamed": False,
                                "usage": body["usage"],
                            }

                    # Fire 24 concurrent LLM requests across the 8 active tasks
                    results = await asyncio.gather(*(_worker_call(i) for i in range(24)))
                    self.assertEqual(len(results), 24)

                    # End all 8 tasks
                    await asyncio.gather(
                        *(
                            client.post(
                                ROUTE_TASK_END,
                                json={
                                    "run_task_id": f"seq_{i:04d}",
                                    "finished_ns": time.monotonic_ns(),
                                    "status": "completed",
                                },
                            )
                            for i in range(1, num_tasks + 1)
                        )
                    )
                    gw_health = await client.get("/gateway/health")
                    self.assertEqual(gw_health.status_code, 200)
                    self.assertEqual(gw_health.json()["active_tasks"], 0)

            asyncio.run(_run_burst())

            # Verify zero in-flight leaks and 100% JSONL record integrity
            for tid, ctx in gw_app.state.tasks.items():
                self.assertEqual(ctx.in_flight_requests, 0, f"Task {tid} leaked in_flight_requests")
                self.assertEqual(ctx.state, "FINISHED")

            gw_reqs = [
                json.loads(line)
                for line in (run_dir / FILE_GATEWAY_REQUESTS_JSONL).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(gw_reqs), 24)
            for rec in gw_reqs:
                self.assertEqual(rec["http_status"], 200)
                self.assertIsNotNone(rec["request_id"])
                self.assertIsNotNone(rec["prompt_tokens"])
                self.assertEqual(rec["completion_tokens"], 9)
                self.assertIsNotNone(rec["gateway_first_byte_ns"])
                self.assertLessEqual(rec["gateway_arrival_ns"], rec["gateway_forward_ns"])
                self.assertLessEqual(rec["gateway_forward_ns"], rec["gateway_first_byte_ns"])
                self.assertLessEqual(rec["gateway_first_byte_ns"], rec["gateway_end_ns"])

    def test_slow_scheduler_policy_hold_ms_and_strict_monotonic_clock_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mock_vllm = MockVLLMBackend(run_dir).start()
            self.addCleanup(mock_vllm.stop)

            slow_policy = SlowPolicy(hold_s=0.05)
            gw_app = create_gateway_app(
                vllm_base_url=mock_vllm.base_url,
                run_dir=run_dir,
                policy=slow_policy,
            )
            gw_srv = UvicornThreadServer(gw_app).start("/gateway/health")
            self.addCleanup(gw_srv.stop)

            client_spans: dict[str, tuple[int, int]] = {}
            origin_ns = time.monotonic_ns()
            planned_ns = origin_ns + 1_000_000
            time.sleep(0.002)
            submitted_ns = time.monotonic_ns()

            with httpx.Client(base_url=gw_srv.base_url, trust_env=False, timeout=15.0) as client:
                r_start = client.post(
                    ROUTE_TASK_START,
                    json={
                        "run_task_id": "seq_0001",
                        "priority": "urgent",
                        "submitted_ns": submitted_ns,
                    },
                )
                self.assertEqual(r_start.status_code, 200)

                task_online_start_ns = time.monotonic_ns()
                agent_start_ns = time.monotonic_ns()

                # Turn 1: non-streaming
                c1_start = time.monotonic_ns()
                resp1 = client.post(
                    ROUTE_CHAT_COMPLETIONS,
                    headers={
                        HDR_TASK_ID: "seq_0001",
                        HDR_TASK_PRIORITY: "urgent",
                        HDR_TASK_ROLE: "agent",
                    },
                    json={
                        "model": DEFAULT_MODEL_ID,
                        "messages": [{"role": "user", "content": "Slow policy non-streaming turn"}],
                        "stream": False,
                    },
                )
                c1_end = time.monotonic_ns()
                self.assertEqual(resp1.status_code, 200)
                rid1 = resp1.json()["id"]
                client_spans[rid1] = (c1_start, c1_end)

                # Turn 2: streaming SSE
                c2_start = time.monotonic_ns()
                with client.stream(
                    "POST",
                    ROUTE_CHAT_COMPLETIONS,
                    headers={
                        HDR_TASK_ID: "seq_0001",
                        HDR_TASK_PRIORITY: "urgent",
                        HDR_TASK_ROLE: "agent",
                    },
                    json={
                        "model": DEFAULT_MODEL_ID,
                        "messages": [{"role": "user", "content": "Slow policy SSE turn"}],
                        "stream": True,
                    },
                ) as resp2:
                    self.assertEqual(resp2.status_code, 200)
                    raw_sse = b"".join(resp2.iter_bytes())
                c2_end = time.monotonic_ns()
                sse_objs, saw_done = _parse_sse_events(raw_sse)
                self.assertTrue(saw_done)
                rid2 = sse_objs[0]["id"]
                client_spans[rid2] = (c2_start, c2_end)

                agent_end_ns = time.monotonic_ns()
                task_online_end_ns = time.monotonic_ns()

                r_end = client.post(
                    ROUTE_TASK_END,
                    json={
                        "run_task_id": "seq_0001",
                        "finished_ns": time.monotonic_ns(),
                        "status": "completed",
                    },
                )
                self.assertEqual(r_end.status_code, 200)

            # Verify arrival dispatch monotonic chain (SPEC.md Section 2)
            self.assertLessEqual(origin_ns, planned_ns)
            self.assertLessEqual(planned_ns, submitted_ns)
            self.assertLessEqual(submitted_ns, task_online_start_ns)
            self.assertLessEqual(task_online_start_ns, agent_start_ns)
            self.assertLessEqual(agent_start_ns, agent_end_ns)
            self.assertLessEqual(agent_end_ns, task_online_end_ns)

            # Verify policy injected custom header reached Layer 3 vLLM
            chat_captures = [c for c in mock_vllm.captured_requests if c["path"] == ROUTE_CHAT_COMPLETIONS]
            self.assertEqual(len(chat_captures), 2)
            for cap in chat_captures:
                self.assertEqual(cap["headers"].get("x-scheduler-tag"), "held-urgent")

            # Verify per-request monotonic clock chain & gateway_hold_ms >= 45ms across BOTH turns!
            gw_by_rid = {
                r["request_id"]: r
                for r in (
                    json.loads(line)
                    for line in (run_dir / FILE_GATEWAY_REQUESTS_JSONL).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
            }
            vllm_by_rid = {
                r["request_id"]: r
                for r in (
                    json.loads(line)
                    for line in (run_dir / FILE_VLLM_HTTP_JSONL).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
            }

            for rid in (rid1, rid2):
                c_start, c_end = client_spans[rid]
                gw_rec = gw_by_rid[rid]
                srv_rec = vllm_by_rid[rid]

                self.assertGreaterEqual(
                    gw_rec["gateway_hold_ms"],
                    45.0,
                    f"Expected gateway_hold_ms >= 45.0ms for {rid}, got {gw_rec['gateway_hold_ms']}",
                )
                self.assertGreaterEqual(
                    gw_rec["gateway_forward_ns"] - gw_rec["gateway_arrival_ns"],
                    45_000_000,
                )

                # Full SPEC.md Section 2 per-request chain:
                # task_online_start_ns <= client_start_ns <= gateway_arrival_ns <= gateway_forward_ns
                # <= server_arrival_ns <= server_end_ns <= gateway_end_ns <= client_end_ns <= task_online_end_ns
                chain = [
                    ("task_online_start_ns", task_online_start_ns),
                    ("client_start_ns", c_start),
                    ("gateway_arrival_ns", gw_rec["gateway_arrival_ns"]),
                    ("gateway_forward_ns", gw_rec["gateway_forward_ns"]),
                    ("server_arrival_ns", srv_rec["server_arrival_ns"]),
                    ("server_end_ns", srv_rec["server_end_ns"]),
                    ("gateway_end_ns", gw_rec["gateway_end_ns"]),
                    ("client_end_ns", c_end),
                    ("task_online_end_ns", task_online_end_ns),
                ]
                for (name_a, val_a), (name_b, val_b) in zip(chain, chain[1:]):
                    self.assertLessEqual(
                        val_a,
                        val_b,
                        f"Monotonic violation on {rid}: {name_a} ({val_a}) > {name_b} ({val_b})",
                    )

            hooks_order = [e["hook"] for e in slow_policy.events]
            self.assertEqual(
                hooks_order,
                [
                    "on_task_start",
                    "before_llm_request",
                    "after_llm_response",
                    "before_llm_request",
                    "after_llm_response",
                    "on_task_end",
                ],
            )

    def test_fault_injection_http500_midstream_drop_client_abort_and_no_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mock_vllm = MockVLLMBackend(run_dir).start()
            self.addCleanup(mock_vllm.stop)

            gw_app = create_gateway_app(
                vllm_base_url=mock_vllm.base_url,
                run_dir=run_dir,
                policy=RaisingPolicy(),
            )
            gw_srv = UvicornThreadServer(gw_app).start("/gateway/health")
            self.addCleanup(gw_srv.stop)

            async def _exercise_faults() -> None:
                async with httpx.AsyncClient(
                    base_url=gw_srv.base_url, trust_env=False, timeout=10.0
                ) as client:
                    await client.post(
                        ROUTE_TASK_START,
                        json={
                            "run_task_id": "seq_fault",
                            "priority": "urgent",
                            "submitted_ns": time.monotonic_ns(),
                        },
                    )
                    base_hdrs = {
                        HDR_TASK_ID: "seq_fault",
                        HDR_TASK_PRIORITY: "urgent",
                        HDR_TASK_ROLE: "agent",
                    }

                    # 1. Backend HTTP 500 on non-streaming
                    r500_json = await client.post(
                        ROUTE_CHAT_COMPLETIONS,
                        headers={**base_hdrs, "X-Mock-Fault": "http500"},
                        json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "err"}], "stream": False},
                    )
                    self.assertEqual(r500_json.status_code, 500)

                    # 2. Backend HTTP 500 on streaming
                    r500_sse = await client.post(
                        ROUTE_CHAT_COMPLETIONS,
                        headers={**base_hdrs, "X-Mock-Fault": "http500"},
                        json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "err"}], "stream": True},
                    )
                    self.assertEqual(r500_sse.status_code, 500)

                    # 3. Upstream mid-stream crash after yielding first chunk
                    try:
                        async with client.stream(
                            "POST",
                            ROUTE_CHAT_COMPLETIONS,
                            headers={**base_hdrs, "X-Mock-Fault": "midstream_drop"},
                            json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "drop"}], "stream": True},
                        ) as r_drop:
                            async for _ in r_drop.aiter_bytes():
                                pass
                    except httpx.HTTPError:
                        pass

                    # 4. Client disconnects mid-SSE-stream after first chunk while upstream is slow-streaming
                    async with client.stream(
                        "POST",
                        ROUTE_CHAT_COMPLETIONS,
                        headers={**base_hdrs, "X-Mock-Fault": "slow_stream"},
                        json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "abort"}], "stream": True},
                    ) as r_abort:
                        aiter = r_abort.aiter_bytes()
                        first_chunk = await anext(aiter)
                        self.assertTrue(len(first_chunk) > 0)
                        # Exiting `async with` immediately closes client stream mid-flight!

                    # 5. Custom policy raises inside before_llm_request
                    try:
                        await client.post(
                            ROUTE_CHAT_COMPLETIONS,
                            headers={**base_hdrs, "X-Trigger-Policy-Error": "1"},
                            json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "pol"}], "stream": False},
                        )
                    except httpx.HTTPError:
                        pass

                    # Give background ASGI stream cleanup a brief moment to complete
                    await asyncio.sleep(0.15)

                    # Verify Gateway locks are NOT deadlocked and subsequent healthy turn succeeds!
                    r_ok = await client.post(
                        ROUTE_CHAT_COMPLETIONS,
                        headers=base_hdrs,
                        json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "recover"}], "stream": False},
                    )
                    self.assertEqual(r_ok.status_code, 200)

                    await client.post(
                        ROUTE_TASK_END,
                        json={
                            "run_task_id": "seq_fault",
                            "finished_ns": time.monotonic_ns(),
                            "status": "completed",
                        },
                    )

            asyncio.run(_exercise_faults())

            ctx = gw_app.state.tasks["seq_fault"]
            self.assertEqual(ctx.in_flight_requests, 0, f"Leaked in_flight_requests: {ctx.in_flight_requests}")
            self.assertEqual(ctx.state, "FINISHED")

            # Verify JSONL files are non-corrupted and unlocked
            gw_reqs = [
                json.loads(line)
                for line in (run_dir / FILE_GATEWAY_REQUESTS_JSONL).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreaterEqual(len(gw_reqs), 4)
            self.assertEqual(gw_reqs[-1]["http_status"], 200)

            # Also verify unreachable upstream returns clean HTTP 502 without leaking in_flight_requests
            dead_port = find_ephemeral_port()
            dead_gw_dir = run_dir / "dead_upstream"
            dead_app = create_gateway_app(
                vllm_base_url=f"http://127.0.0.1:{dead_port}",
                run_dir=dead_gw_dir,
            )
            dead_srv = UvicornThreadServer(dead_app).start("/gateway/health")
            self.addCleanup(dead_srv.stop)
            with httpx.Client(base_url=dead_srv.base_url, trust_env=False, timeout=5.0) as c_dead:
                for stream_flag in (False, True):
                    r502 = c_dead.post(
                        ROUTE_CHAT_COMPLETIONS,
                        headers={HDR_TASK_ID: "seq_dead", HDR_TASK_PRIORITY: "normal"},
                        json={"model": DEFAULT_MODEL_ID, "messages": [], "stream": stream_flag},
                    )
                    self.assertEqual(r502.status_code, 502)
                self.assertEqual(c_dead.get(ROUTE_HEALTH).status_code, 502)
            self.assertEqual(dead_app.state.tasks["seq_dead"].in_flight_requests, 0)

    def test_out_of_order_and_concurrent_task_lifecycle_races(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mock_vllm = MockVLLMBackend(run_dir).start()
            self.addCleanup(mock_vllm.stop)

            gw_app = create_gateway_app(vllm_base_url=mock_vllm.base_url, run_dir=run_dir)
            gw_srv = UvicornThreadServer(gw_app).start("/gateway/health")
            self.addCleanup(gw_srv.stop)

            async def _run_races() -> None:
                async with httpx.AsyncClient(
                    base_url=gw_srv.base_url, trust_env=False, timeout=15.0
                ) as client:
                    # Race 1: /v1/chat/completions arrives BEFORE /v1/tasks/start
                    r_early = await client.post(
                        ROUTE_CHAT_COMPLETIONS,
                        headers={HDR_TASK_ID: "seq_early", HDR_TASK_PRIORITY: "urgent"},
                        json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "early"}]},
                    )
                    self.assertEqual(r_early.status_code, 200)
                    self.assertEqual(gw_app.state.tasks["seq_early"].priority, "urgent")
                    self.assertEqual(gw_app.state.tasks["seq_early"].in_flight_requests, 0)

                    # Race 2: Duplicate /v1/tasks/start and /v1/tasks/end WHILE slow SSE stream is in-flight!
                    async def _slow_llm() -> None:
                        async with client.stream(
                            "POST",
                            ROUTE_CHAT_COMPLETIONS,
                            headers={
                                HDR_TASK_ID: "seq_race",
                                HDR_TASK_PRIORITY: "urgent",
                                "X-Mock-Fault": "slow_stream",
                            },
                            json={
                                "model": DEFAULT_MODEL_ID,
                                "messages": [{"role": "user", "content": "in-flight"}],
                                "stream": True,
                            },
                        ) as resp:
                            self.assertEqual(resp.status_code, 200)
                            async for _ in resp.aiter_bytes():
                                pass

                    llm_task = asyncio.create_task(_slow_llm())
                    await asyncio.sleep(0.05)
                    # While SSE is actively streaming, in_flight_requests == 1 and state == IN_LLM
                    self.assertEqual(gw_app.state.tasks["seq_race"].in_flight_requests, 1)
                    self.assertEqual(gw_app.state.tasks["seq_race"].state, "IN_LLM")

                    # Duplicate /v1/tasks/start must NOT overwrite state='IN_LLM' to 'ARRIVED' while in-flight
                    await client.post(
                        ROUTE_TASK_START,
                        json={
                            "run_task_id": "seq_race",
                            "priority": "urgent",
                            "submitted_ns": time.monotonic_ns(),
                        },
                    )
                    self.assertEqual(gw_app.state.tasks["seq_race"].state, "IN_LLM")

                    # /v1/tasks/end arriving slightly before SSE stream closes must keep state == FINISHED
                    await client.post(
                        ROUTE_TASK_END,
                        json={
                            "run_task_id": "seq_race",
                            "finished_ns": time.monotonic_ns(),
                            "status": "completed",
                        },
                    )
                    await llm_task
                    self.assertEqual(gw_app.state.tasks["seq_race"].in_flight_requests, 0)
                    self.assertEqual(gw_app.state.tasks["seq_race"].state, "FINISHED")

                    # Race 3: /v1/tasks/end for unknown task never started
                    r_orphan_end = await client.post(
                        ROUTE_TASK_END,
                        json={
                            "run_task_id": "seq_never_started",
                            "finished_ns": time.monotonic_ns(),
                            "status": "error",
                        },
                    )
                    self.assertEqual(r_orphan_end.status_code, 200)
                    self.assertEqual(gw_app.state.tasks["seq_never_started"].state, "FINISHED")

            asyncio.run(_run_races())

    def test_nonstreaming_cancelled_error_cleanup_and_subsequent_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            upstream_app = FastAPI()

            @upstream_app.get("/health")
            async def _health() -> dict[str, str]:
                return {"status": "ok"}

            @upstream_app.post(ROUTE_CHAT_COMPLETIONS)
            async def _slow_or_fast_chat(request: Request) -> Any:
                mode = request.headers.get("x-test-mode", "fast")
                if mode == "slow_headers":
                    await asyncio.sleep(0.5)
                elif mode == "slow_body":
                    async def _chunked_json() -> AsyncIterator[bytes]:
                        yield b'{"id":"chatcmpl-partial",'
                        await asyncio.sleep(0.5)
                        yield b'"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5}}'

                    return StreamingResponse(_chunked_json(), media_type="application/json")

                return JSONResponse(
                    status_code=200,
                    content={
                        "id": "chatcmpl-recovered-1",
                        "object": "chat.completion",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
                    },
                )

            upstream_srv = UvicornThreadServer(upstream_app).start("/health")
            self.addCleanup(upstream_srv.stop)

            policy = SlowPolicy(hold_s=0.0)
            gw_app = create_gateway_app(
                vllm_base_url=upstream_srv.base_url,
                run_dir=run_dir,
                policy=policy,
            )

            async def _run_cancel_test() -> None:
                async with gw_app.router.lifespan_context(gw_app):
                    vllm_client = gw_app.state.client
                    self.assertIsNotNone(vllm_client)
                    self.assertEqual(
                        vllm_client.timeout,
                        httpx.Timeout(connect=30.0, read=3600.0, write=300.0, pool=3600.0),
                    )

                    transport = httpx.ASGITransport(app=gw_app)
                    async with httpx.AsyncClient(
                        transport=transport, base_url="http://gateway", trust_env=False
                    ) as client:
                        r_start = await client.post(
                            ROUTE_TASK_START,
                            json={
                                "run_task_id": "seq_cancel",
                                "priority": "urgent",
                                "submitted_ns": time.monotonic_ns(),
                            },
                        )
                        self.assertEqual(r_start.status_code, 200)

                        # 1. Cancel non-streaming request mid-flight while waiting on upstream headers
                        t1 = asyncio.create_task(
                            client.post(
                                ROUTE_CHAT_COMPLETIONS,
                                headers={
                                    HDR_TASK_ID: "seq_cancel",
                                    HDR_TASK_PRIORITY: "urgent",
                                    HDR_TASK_ROLE: "agent",
                                    "X-Test-Mode": "slow_headers",
                                },
                                json={
                                    "model": DEFAULT_MODEL_ID,
                                    "messages": [{"role": "user", "content": "slow 1"}],
                                    "stream": False,
                                },
                            )
                        )
                        while gw_app.state.tasks["seq_cancel"].in_flight_requests == 0:
                            await asyncio.sleep(0.005)
                        await asyncio.sleep(0.03)
                        self.assertEqual(gw_app.state.tasks["seq_cancel"].in_flight_requests, 1)

                        t1.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await t1

                        # Wait for background cleanup task to complete
                        if gw_app.state.cleanup_tasks:
                            await asyncio.gather(*list(gw_app.state.cleanup_tasks))

                        ctx = gw_app.state.tasks["seq_cancel"]
                        self.assertEqual(ctx.in_flight_requests, 0)
                        self.assertEqual(ctx.state, "TOOL_WAITING")

                        after_events = [e for e in policy.events if e["hook"] == "after_llm_response"]
                        self.assertEqual(len(after_events), 1)

                        # 2. Cancel non-streaming request mid-flight while reading chunked JSON body (`resp` already open)
                        t2 = asyncio.create_task(
                            client.post(
                                ROUTE_CHAT_COMPLETIONS,
                                headers={
                                    HDR_TASK_ID: "seq_cancel",
                                    HDR_TASK_PRIORITY: "urgent",
                                    HDR_TASK_ROLE: "agent",
                                    "X-Test-Mode": "slow_body",
                                },
                                json={
                                    "model": DEFAULT_MODEL_ID,
                                    "messages": [{"role": "user", "content": "slow body"}],
                                    "stream": False,
                                },
                            )
                        )
                        await asyncio.sleep(0.05)
                        self.assertEqual(ctx.in_flight_requests, 1)
                        t2.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await t2

                        if gw_app.state.cleanup_tasks:
                            await asyncio.gather(*list(gw_app.state.cleanup_tasks))

                        self.assertEqual(ctx.in_flight_requests, 0)
                        after_events = [e for e in policy.events if e["hook"] == "after_llm_response"]
                        self.assertEqual(len(after_events), 2)

                        # 3. Subsequent healthy turn succeeds cleanly
                        r_ok = await client.post(
                            ROUTE_CHAT_COMPLETIONS,
                            headers={
                                HDR_TASK_ID: "seq_cancel",
                                HDR_TASK_PRIORITY: "urgent",
                                HDR_TASK_ROLE: "agent",
                            },
                            json={
                                "model": DEFAULT_MODEL_ID,
                                "messages": [{"role": "user", "content": "healthy"}],
                                "stream": False,
                            },
                        )
                        self.assertEqual(r_ok.status_code, 200)
                        self.assertEqual(r_ok.json()["id"], "chatcmpl-recovered-1")
                        self.assertEqual(ctx.in_flight_requests, 0)

                        await client.post(
                            ROUTE_TASK_END,
                            json={
                                "run_task_id": "seq_cancel",
                                "finished_ns": time.monotonic_ns(),
                                "status": "completed",
                            },
                        )

            asyncio.run(_run_cancel_test())

            gw_reqs = [
                json.loads(line)
                for line in (run_dir / FILE_GATEWAY_REQUESTS_JSONL).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(gw_reqs), 3)
            self.assertEqual(gw_reqs[0]["turn_index"], 1)
            self.assertIsNotNone(gw_reqs[0]["error"])
            self.assertEqual(gw_reqs[0]["error"], "client_cancelled_or_aborted")
            self.assertNotEqual(gw_reqs[0]["http_status"], 200)

            self.assertEqual(gw_reqs[1]["turn_index"], 2)
            self.assertEqual(gw_reqs[1]["error"], "client_cancelled_or_aborted")
            self.assertNotEqual(gw_reqs[1]["http_status"], 200)

            self.assertEqual(gw_reqs[2]["turn_index"], 3)
            self.assertEqual(gw_reqs[2]["http_status"], 200)
            self.assertIsNone(gw_reqs[2]["error"])
            self.assertEqual(gw_reqs[2]["request_id"], "chatcmpl-recovered-1")

    def test_sse_client_closes_immediately_on_done_before_upstream_eof(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            upstream_app = FastAPI()

            @upstream_app.get("/health")
            async def _health() -> dict[str, str]:
                return {"status": "ok"}

            @upstream_app.post(ROUTE_CHAT_COMPLETIONS)
            async def _sse_hold_after_done(request: Request) -> StreamingResponse:
                no_nl = request.headers.get("x-no-nl") == "1"
                rid = "chatcmpl-done-no-nl" if no_nl else "chatcmpl-done-nl"

                async def _gen() -> AsyncIterator[bytes]:
                    c1 = json.dumps(
                        {
                            "id": rid,
                            "object": "chat.completion.chunk",
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Done!"}, "finish_reason": "stop"}],
                        }
                    )
                    c2 = json.dumps(
                        {
                            "id": rid,
                            "object": "chat.completion.chunk",
                            "choices": [],
                            "usage": {"prompt_tokens": 14, "completion_tokens": 3, "total_tokens": 17},
                        }
                    )
                    yield f"data: {c1}\n\ndata: {c2}\n\n".encode("utf-8")
                    if no_nl:
                        yield b"data: [DONE]"
                    else:
                        yield b"data: [DONE]\n\n"
                    # Hold upstream socket open for 150ms AFTER [DONE] before EOF!
                    await asyncio.sleep(0.15)

                return StreamingResponse(_gen(), media_type="text/event-stream")

            upstream_srv = UvicornThreadServer(upstream_app).start("/health")
            self.addCleanup(upstream_srv.stop)

            gw_app = create_gateway_app(vllm_base_url=upstream_srv.base_url, run_dir=run_dir)
            gw_srv = UvicornThreadServer(gw_app).start("/gateway/health")
            self.addCleanup(gw_srv.stop)

            async def _exercise_early_done_close() -> None:
                async with httpx.AsyncClient(
                    base_url=gw_srv.base_url, trust_env=False, timeout=10.0
                ) as client:
                    await client.post(
                        ROUTE_TASK_START,
                        json={
                            "run_task_id": "seq_swe_done",
                            "priority": "urgent",
                            "submitted_ns": time.monotonic_ns(),
                        },
                    )
                    for no_nl_val in ("0", "1"):
                        buf = bytearray()
                        async with client.stream(
                            "POST",
                            ROUTE_CHAT_COMPLETIONS,
                            headers={
                                HDR_TASK_ID: "seq_swe_done",
                                HDR_TASK_PRIORITY: "urgent",
                                HDR_TASK_ROLE: "agent",
                                "X-No-Nl": no_nl_val,
                            },
                            json={
                                "model": DEFAULT_MODEL_ID,
                                "messages": [{"role": "user", "content": "patch file"}],
                                "stream": True,
                            },
                        ) as resp:
                            self.assertEqual(resp.status_code, 200)
                            async for chunk in resp.aiter_bytes():
                                buf.extend(chunk)
                                if b"[DONE]" in buf:
                                    # Close client socket IMMEDIATELY upon seeing [DONE], before upstream EOF!
                                    break

                    # Allow Gateway's shielded background cleanup to flush JSONL
                    await asyncio.sleep(0.1)

            asyncio.run(_exercise_early_done_close())

            self.assertEqual(gw_app.state.tasks["seq_swe_done"].in_flight_requests, 0)
            gw_reqs = [
                json.loads(line)
                for line in (run_dir / FILE_GATEWAY_REQUESTS_JSONL).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(gw_reqs), 2)
            for expected_rid, rec in zip(("chatcmpl-done-nl", "chatcmpl-done-no-nl"), gw_reqs):
                self.assertEqual(rec["http_status"], 200)
                self.assertIsNone(rec["error"], f"Unexpected stream error on {expected_rid}: {rec}")
                self.assertEqual(rec["request_id"], expected_rid)
                self.assertEqual(rec["prompt_tokens"], 14)
                self.assertEqual(rec["completion_tokens"], 3)

    def test_before_llm_request_exception_rolls_back_turn_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mock_vllm = MockVLLMBackend(run_dir).start()
            self.addCleanup(mock_vllm.stop)

            gw_app = create_gateway_app(
                vllm_base_url=mock_vllm.base_url,
                run_dir=run_dir,
                policy=RaisingPolicy(),
            )
            gw_srv = UvicornThreadServer(gw_app).start("/gateway/health")
            self.addCleanup(gw_srv.stop)

            with httpx.Client(base_url=gw_srv.base_url, trust_env=False, timeout=10.0) as client:
                client.post(
                    ROUTE_TASK_START,
                    json={
                        "run_task_id": "seq_turn_rb",
                        "priority": "urgent",
                        "submitted_ns": time.monotonic_ns(),
                    },
                )
                base_hdrs = {
                    HDR_TASK_ID: "seq_turn_rb",
                    HDR_TASK_PRIORITY: "urgent",
                    HDR_TASK_ROLE: "agent",
                }

                # First attempt raises inside before_llm_request -> turn_count must stay 0 and state ARRIVED
                try:
                    r_err = client.post(
                        ROUTE_CHAT_COMPLETIONS,
                        headers={**base_hdrs, "X-Trigger-Policy-Error": "1"},
                        json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "fail1"}], "stream": False},
                    )
                    self.assertGreaterEqual(r_err.status_code, 500)
                except httpx.HTTPError:
                    pass

                ctx = gw_app.state.tasks["seq_turn_rb"]
                self.assertEqual(ctx.in_flight_requests, 0)
                self.assertEqual(ctx.turn_count, 0)
                self.assertEqual(ctx.state, "ARRIVED")

                # Next successful turn must get turn_index == 1
                r_ok1 = client.post(
                    ROUTE_CHAT_COMPLETIONS,
                    headers=base_hdrs,
                    json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "ok1"}], "stream": False},
                )
                self.assertEqual(r_ok1.status_code, 200)
                self.assertEqual(ctx.turn_count, 1)
                self.assertEqual(ctx.state, "TOOL_WAITING")

                # Second failing before_llm_request -> turn_count stays 1 and state restores to TOOL_WAITING
                try:
                    r_err2 = client.post(
                        ROUTE_CHAT_COMPLETIONS,
                        headers={**base_hdrs, "X-Trigger-Policy-Error": "1"},
                        json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "fail2"}], "stream": False},
                    )
                    self.assertGreaterEqual(r_err2.status_code, 500)
                except httpx.HTTPError:
                    pass

                self.assertEqual(ctx.in_flight_requests, 0)
                self.assertEqual(ctx.turn_count, 1)
                self.assertEqual(ctx.state, "TOOL_WAITING")

                # Next successful turn gets turn_index == 2
                r_ok2 = client.post(
                    ROUTE_CHAT_COMPLETIONS,
                    headers=base_hdrs,
                    json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "ok2"}], "stream": False},
                )
                self.assertEqual(r_ok2.status_code, 200)
                self.assertEqual(ctx.turn_count, 2)

            gw_reqs = [
                json.loads(line)
                for line in (run_dir / FILE_GATEWAY_REQUESTS_JSONL).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([r["turn_index"] for r in gw_reqs], [1, 2])

    def test_streaming_disconnect_before_generator_starts_and_mid_yield_single_finalize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            upstream_app = FastAPI()

            @upstream_app.get("/health")
            async def _health() -> dict[str, str]:
                return {"status": "ok"}

            @upstream_app.post(ROUTE_CHAT_COMPLETIONS)
            async def _six_chunk_sse(request: Request) -> StreamingResponse:
                tag = request.headers.get(HDR_TASK_ID, "unknown")

                async def _gen() -> AsyncIterator[bytes]:
                    first = json.dumps(
                        {
                            "id": f"chatcmpl-{tag}",
                            "object": "chat.completion.chunk",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": "chunk-0"},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                    yield f"data: {first}\n\n".encode("utf-8")
                    # Keep 5 more chunks pending after first body chunk
                    for idx in range(1, 6):
                        await asyncio.sleep(0.04)
                        nxt = json.dumps(
                            {
                                "id": f"chatcmpl-{tag}",
                                "object": "chat.completion.chunk",
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": f" chunk-{idx}"},
                                        "finish_reason": "stop" if idx == 5 else None,
                                    }
                                ],
                            }
                        )
                        yield f"data: {nxt}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"

                return StreamingResponse(_gen(), media_type="text/event-stream")

            upstream_srv = UvicornThreadServer(upstream_app).start("/health")
            self.addCleanup(upstream_srv.stop)

            policy = SlowPolicy(hold_s=0.0)
            gw_app = create_gateway_app(
                vllm_base_url=upstream_srv.base_url,
                run_dir=run_dir,
                policy=policy,
            )

            def _make_scope_and_body(task_id: str, spec_version: str) -> tuple[dict[str, Any], bytes]:
                raw_body = json.dumps(
                    {
                        "model": DEFAULT_MODEL_ID,
                        "messages": [{"role": "user", "content": f"hello {task_id}"}],
                        "stream": True,
                    }
                ).encode("utf-8")
                scope: dict[str, Any] = {
                    "type": "http",
                    "asgi": {"version": "3.0", "spec_version": spec_version},
                    "http_version": "1.1",
                    "method": "POST",
                    "scheme": "http",
                    "path": ROUTE_CHAT_COMPLETIONS,
                    "raw_path": ROUTE_CHAT_COMPLETIONS.encode("ascii"),
                    "query_string": b"",
                    "root_path": "",
                    "headers": [
                        (b"host", b"gateway"),
                        (b"content-type", b"application/json"),
                        (HDR_TASK_ID.lower().encode("ascii"), task_id.encode("ascii")),
                        (HDR_TASK_PRIORITY.lower().encode("ascii"), b"urgent"),
                        (HDR_TASK_ROLE.lower().encode("ascii"), b"agent"),
                    ],
                    "client": ("127.0.0.1", 54321),
                    "server": ("127.0.0.1", 18110),
                }
                return scope, raw_body

            async def _exercise_asgi_disconnects() -> None:
                async with gw_app.router.lifespan_context(gw_app):
                    # ----------------------------------------------------------
                    # Case A: Pre-__anext__ disconnect (receive returns body on
                    # 1st call, then immediately http.disconnect on 2nd call)
                    # ----------------------------------------------------------
                    scope_a, body_a = _make_scope_and_body("seq_pre_anext", spec_version="2.3")
                    recv_count_a = 0

                    async def receive_a() -> dict[str, Any]:
                        nonlocal recv_count_a
                        recv_count_a += 1
                        if recv_count_a == 1:
                            return {"type": "http.request", "body": body_a, "more_body": False}
                        return {"type": "http.disconnect"}

                    sent_a: list[dict[str, Any]] = []

                    async def send_a(msg: dict[str, Any]) -> None:
                        sent_a.append(msg)

                    await gw_app(scope_a, receive_a, send_a)
                    await asyncio.gather(*list(gw_app.state.cleanup_tasks))
                    await asyncio.sleep(0.02)
                    await asyncio.gather(*list(gw_app.state.cleanup_tasks))

                    ctx_a = gw_app.state.tasks["seq_pre_anext"]
                    self.assertEqual(ctx_a.in_flight_requests, 0)
                    after_a = [
                        e
                        for e in policy.events
                        if e["hook"] == "after_llm_response" and e["run_task_id"] == "seq_pre_anext"
                    ]
                    self.assertEqual(len(after_a), 1, f"Expected 1 after_llm_response in Case A, got {after_a}")

                    reqs_after_a = [
                        json.loads(line)
                        for line in (run_dir / FILE_GATEWAY_REQUESTS_JSONL).read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                    turn_a = [r for r in reqs_after_a if r["run_task_id"] == "seq_pre_anext"]
                    self.assertEqual(len(turn_a), 1)
                    self.assertIsNotNone(turn_a[0]["error"])

                    # ----------------------------------------------------------
                    # Case B: Mid-yield send() failure/disconnect (send raises
                    # OSError("client closed") on the first http.response.body
                    # chunk while upstream has 5 more chunks pending)
                    # Tested across both ASGI 2.4 (no task_group) and 2.3!
                    # ----------------------------------------------------------
                    for spec_ver, task_id in (("2.4", "seq_mid_yield_24"), ("2.3", "seq_mid_yield_23")):
                        scope_b, body_b = _make_scope_and_body(task_id, spec_version=spec_ver)
                        recv_count_b = 0
                        hold_disconnect = asyncio.Event()

                        async def receive_b() -> dict[str, Any]:
                            nonlocal recv_count_b
                            recv_count_b += 1
                            if recv_count_b == 1:
                                return {"type": "http.request", "body": body_b, "more_body": False}
                            await hold_disconnect.wait()
                            return {"type": "http.disconnect"}

                        body_chunks_seen = 0

                        async def send_b(msg: dict[str, Any]) -> None:
                            nonlocal body_chunks_seen
                            if msg["type"] == "http.response.body":
                                body_chunks_seen += 1
                                if body_chunks_seen == 1:
                                    raise OSError("client closed")

                        try:
                            await gw_app(scope_b, receive_b, send_b)
                        except Exception:
                            pass
                        finally:
                            hold_disconnect.set()

                        await asyncio.gather(*list(gw_app.state.cleanup_tasks))
                        await asyncio.sleep(0.02)
                        await asyncio.gather(*list(gw_app.state.cleanup_tasks))

                        self.assertEqual(body_chunks_seen, 1)
                        ctx_b = gw_app.state.tasks[task_id]
                        self.assertEqual(ctx_b.in_flight_requests, 0)
                        after_b = [
                            e
                            for e in policy.events
                            if e["hook"] == "after_llm_response" and e["run_task_id"] == task_id
                        ]
                        self.assertEqual(
                            len(after_b),
                            1,
                            f"Expected 1 after_llm_response for {task_id} (ASGI {spec_ver}), got {after_b}",
                        )

                        all_reqs = [
                            json.loads(line)
                            for line in (run_dir / FILE_GATEWAY_REQUESTS_JSONL)
                            .read_text(encoding="utf-8")
                            .splitlines()
                            if line.strip()
                        ]
                        turn_b = [r for r in all_reqs if r["run_task_id"] == task_id]
                        self.assertEqual(len(turn_b), 1)
                        self.assertIsNotNone(turn_b[0]["error"])
                        self.assertEqual(turn_b[0]["request_id"], f"chatcmpl-{task_id}")

            asyncio.run(_exercise_asgi_disconnects())


if __name__ == "__main__":
    unittest.main()
