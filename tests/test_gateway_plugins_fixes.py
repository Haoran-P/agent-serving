"""Regression tests for Worker C gateway, router, lock_guard, storage_layout, plugins, and script fixes."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from typing import Any, AsyncIterator
from unittest import mock

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.contracts import (
    DEFAULT_MODEL_ID,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_GATEWAY_TASKS_JSONL,
    FILE_VLLM_HTTP_JSONL,
    GradeResult,
    HDR_TASK_ID,
    HDR_TASK_PRIORITY,
    HDR_TASK_ROLE,
    OnlineRunResult,
    ROUTE_CHAT_COMPLETIONS,
    ROUTE_TASK_START,
    ROUTE_TOKENIZE,
    VALID_ROLES,
)
from bench.gateway.policy import NoOpPolicy
from bench.gateway.qwen3_normalizer import Qwen3StreamNormalizer
from bench.gateway.server import create_gateway_app
from bench.harness.lock_guard import (
    EXCLUDED_SVC_HOSTS,
    SVC_TO_ALIAS,
    resolve_nscc_node_alias,
    verify_cluster_execution_lock,
)
from bench.plugins.swe_plugin import _SWE_STAGE_SCRIPT, _compute_swe_token_budget
from bench.plugins.tau_plugin import TauPlugin
from bench.replay.gateway_router import (
    ROUTER_SCHEMA_VERSION,
    GatewayReplayRouter,
    canonicalize_messages_for_hash,
    compute_messages_sha256,
    compute_system_sha256,
)
from bench.replay.live_tool_plugin import LiveToolReplayPluginWrapper
from bench.replay.storage_layout import (
    audit_replays_tree,
    generate_replays_index,
    init_replay_experiment,
)
from tests.mock_vllm import UvicornThreadServer

TOOLS_SAMPLE = [
    {
        "type": "function",
        "function": {
            "name": "ping",
            "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
        },
    }
]


def _load_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestQwen3StreamNormalizerFixes(unittest.TestCase):
    def _run_chunks(self, pieces: list[tuple[str | None, str | None]], *, has_tools: bool = True, send_done: bool = False):
        req = {"model": "Qwen3.6-35B-A3B", "tools": TOOLS_SAMPLE if has_tools else []}
        sn = Qwen3StreamNormalizer(req, canonical_id="chatcmpl-t1", enable_parser_fallback=True)
        out: list[str] = []
        for idx, (content, fr) in enumerate(pieces):
            delta: dict[str, Any] = {}
            if content is not None:
                delta["content"] = content
            chunk = {
                "id": f"raw-{idx}",
                "object": "chat.completion.chunk",
                "created": 123,
                "model": "Qwen3.6-35B-A3B",
                "choices": [{"index": 0, "delta": delta, "finish_reason": fr}],
            }
            out.extend(sn.process_sse_data_line(json.dumps(chunk)))
        if send_done:
            out.extend(sn.process_sse_data_line("[DONE]"))
        texts: list[str] = []
        tcs: list[dict[str, Any]] = []
        finish_reasons: list[str] = []
        for item in out:
            if item == "[DONE]":
                continue
            obj = json.loads(item)
            ch = obj["choices"][0]
            d = ch.get("delta") or {}
            if d.get("content"):
                texts.append(d["content"])
            if d.get("tool_calls"):
                tcs.extend(d["tool_calls"])
            if ch.get("finish_reason") is not None:
                finish_reasons.append(ch["finish_reason"])
        return "".join(texts), tcs, finish_reasons, out

    def test_preserves_tool_output_tag_immediately(self) -> None:
        sn = Qwen3StreamNormalizer({"model": "m", "tools": TOOLS_SAMPLE}, canonical_id="c1")
        e1 = sn.process_sse_data_line(
            json.dumps({"id": "r", "choices": [{"index": 0, "delta": {"content": "<tool_"}, "finish_reason": None}]})
        )
        self.assertEqual(e1, [])
        e2 = sn.process_sse_data_line(
            json.dumps(
                {"id": "r", "choices": [{"index": 0, "delta": {"content": "output>ok</tool_output>"}, "finish_reason": None}]}
            )
        )
        self.assertEqual(len(e2), 1)
        self.assertEqual(json.loads(e2[0])["choices"][0]["delta"]["content"], "<tool_output>ok</tool_output>")

        text, tcs, frs, _ = self._run_chunks(
            [("<tool_output>hello world</tool_output>", None), (None, "stop")]
        )
        self.assertEqual(text, "<tool_output>hello world</tool_output>")
        self.assertEqual(tcs, [])
        self.assertEqual(frs, ["stop"])

    def test_preserves_mid_and_tail_around_tool_calls(self) -> None:
        body = (
            "HEAD "
            "<tool_call><function=ping><parameter=x>1</parameter></function></tool_call>"
            "MID"
            "<tool_call><function=ping><parameter=x>2</parameter></function></tool_call>"
            "TAIL"
        )
        # Single chunk + separate stop
        text, tcs, frs, _ = self._run_chunks([(body, None), (None, "stop")])
        self.assertIn("HEAD", text)
        self.assertIn("MID", text)
        self.assertIn("TAIL", text)
        self.assertEqual(len(tcs), 2)
        self.assertEqual(frs, ["tool_calls"])

        # Same chunk finish_reason="stop"
        text2, tcs2, frs2, _ = self._run_chunks([(body, "stop")])
        self.assertIn("HEAD", text2)
        self.assertIn("MID", text2)
        self.assertIn("TAIL", text2)
        self.assertEqual(len(tcs2), 2)
        self.assertEqual(frs2, ["tool_calls"])

    def test_flushes_unclosed_buffer_on_finish_and_done(self) -> None:
        text_fin, tcs_fin, frs_fin, _ = self._run_chunks([("<tool_call>partial", None), (None, "length")])
        self.assertEqual(text_fin, "<tool_call>partial")
        self.assertEqual(tcs_fin, [])
        self.assertEqual(frs_fin, ["length"])

        text_done, _, _, raw = self._run_chunks([("<tool_call>tail_done", None)], send_done=True)
        self.assertEqual(text_done, "<tool_call>tail_done")
        self.assertEqual(raw[-1], "[DONE]")

        text_part, _, _, raw_part = self._run_chunks([("<tool_", None)], send_done=True)
        self.assertEqual(text_part, "<tool_")
        self.assertEqual(raw_part[-1], "[DONE]")

    def test_no_escape_sequence_in_normalizer_docstrings(self) -> None:
        src = (REPO_ROOT / "bench/gateway/qwen3_normalizer.py").read_text(encoding="utf-8")
        self.assertNotIn("\to", src)
        self.assertNotIn("\r", src)

    def test_split_open_tag_prefix_all_boundaries_and_plain_lt(self) -> None:
        # <to + ol_call>, <tool + _call>, < + tool_call>, MID<to + ol_call>
        call_body = "<function=ping><parameter=x>7</parameter></function></tool_call>"
        for prefix_part, rest_part, exp_text in (
            ("<to", "ol_call>" + call_body, ""),
            ("<tool", "_call>" + call_body, ""),
            ("<", "tool_call>" + call_body, ""),
            ("MID<to", "ol_call>" + call_body, "MID"),
            ("<<to", "ol_call>" + call_body, "<"),
        ):
            txt, tcs, frs, _ = self._run_chunks([(prefix_part, None), (rest_part, None), (None, "stop")])
            self.assertEqual(txt, exp_text, f"pair=({prefix_part!r}, ...)")
            self.assertEqual(len(tcs), 1, f"pair=({prefix_part!r}, ...)")
            self.assertEqual(tcs[0]["function"]["name"], "ping")
            self.assertEqual(frs, ["tool_calls"])

        # Inter-tool MID<to + ol_call>
        txt_m, tcs_m, frs_m, _ = self._run_chunks([
            ("<tool_call><function=ping><parameter=x>1</parameter></function></tool_call>MID<to", None),
            ("ol_call><function=ping><parameter=x>2</parameter></function></tool_call>END", None),
            (None, "stop"),
        ])
        self.assertIn("MID", txt_m)
        self.assertIn("END", txt_m)
        self.assertEqual(len(tcs_m), 2)
        self.assertEqual(frs_m, ["tool_calls"])

        # Plain 'a < b' flushes immediately in a single chunk and across split 'a <' + ' b'
        sn = Qwen3StreamNormalizer({"model": "m", "tools": TOOLS_SAMPLE}, canonical_id="c1")
        e_single = sn.process_sse_data_line(
            json.dumps({"id": "r", "choices": [{"index": 0, "delta": {"content": "a < b"}, "finish_reason": None}]})
        )
        self.assertEqual(len(e_single), 1)
        self.assertEqual(json.loads(e_single[0])["choices"][0]["delta"]["content"], "a < b")

        e1 = sn.process_sse_data_line(
            json.dumps({"id": "r", "choices": [{"index": 0, "delta": {"content": "a <"}, "finish_reason": None}]})
        )
        self.assertEqual([json.loads(x)["choices"][0]["delta"]["content"] for x in e1], ["a "])
        e2 = sn.process_sse_data_line(
            json.dumps({"id": "r", "choices": [{"index": 0, "delta": {"content": " b"}, "finish_reason": None}]})
        )
        self.assertEqual([json.loads(x)["choices"][0]["delta"]["content"] for x in e2], ["< b"])

        # Trailing '<' flushes on finish_reason and on [DONE]
        txt_f, tcs_f, _, _ = self._run_chunks([("x <", None), (None, "stop")])
        self.assertEqual(txt_f, "x <")
        self.assertEqual(tcs_f, [])
        txt_d, tcs_d, _, raw_d = self._run_chunks([("x <to", None)], send_done=True)
        self.assertEqual(txt_d, "x <to")
        self.assertEqual(tcs_d, [])
        self.assertEqual(raw_d[-1], "[DONE]")


class TestGatewayRouterFixes(unittest.TestCase):
    def test_canonicalize_strips_null_reasoning_index_and_canonicalizes_args(self) -> None:
        m_a = [
            {
                "role": "assistant",
                "content": None,
                "reasoning": None,
                "reasoning_content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "index": 0,
                        "type": "function",
                        "extra_null": None,
                        "function": {"name": "fn", "arguments": '{ "b": 2, "a": 1 }', "desc": None},
                    }
                ],
            }
        ]
        m_b = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_999",
                        "index": 7,
                        "type": "function",
                        "function": {"name": "fn", "arguments": '{"a":1,"b":2}'},
                    }
                ],
            }
        ]
        ca = canonicalize_messages_for_hash(m_a)
        cb = canonicalize_messages_for_hash(m_b)
        self.assertEqual(ca, cb)
        self.assertEqual(compute_messages_sha256(m_a), compute_messages_sha256(m_b))
        self.assertNotIn("reasoning", ca)
        self.assertNotIn("index", ca)
        self.assertNotIn("extra_null", ca)
        # Non-mutating
        self.assertIsNone(m_a[0]["content"])
        self.assertEqual(m_a[0]["tool_calls"][0]["index"], 0)
        self.assertEqual(m_a[0]["tool_calls"][0]["function"]["arguments"], '{ "b": 2, "a": 1 }')

        # Non-null reasoning is preserved
        m_c = [{"role": "assistant", "content": "hi", "reasoning_content": "thought"}]
        self.assertIn("thought", canonicalize_messages_for_hash(m_c))

        # Invalid JSON arguments string does not crash
        m_bad = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{bad"}}],
            }
        ]
        self.assertIn("{bad", canonicalize_messages_for_hash(m_bad))

    def test_canonicalize_strips_none_and_empty_tool_calls(self) -> None:
        from bench.replay.gateway_router import compute_messages_sha256

        h_omit = compute_messages_sha256([{"role": "assistant", "content": "hi"}])
        h_none = compute_messages_sha256([{"role": "assistant", "content": "hi", "tool_calls": None}])
        h_empty = compute_messages_sha256([{"role": "assistant", "content": "hi", "tool_calls": []}])
        self.assertEqual(h_omit, h_none)
        self.assertEqual(h_omit, h_empty)

    def test_empty_requests_rates_are_none_and_unknown_task_tracked(self) -> None:
        m0 = [{"role": "user", "content": "hi"}]
        router = GatewayReplayRouter(
            {
                "schema_version": ROUTER_SCHEMA_VERSION,
                "tasks": {
                    "t1": {
                        "turns": [
                            {
                                "x_request_id": "t1__0",
                                "role": "agent",
                                "messages_sha256": compute_messages_sha256(m0),
                                "system_sha256": "",
                            }
                        ]
                    }
                },
            }
        )
        s0 = router.get_stats()
        self.assertIsNone(s0["exact_match_rate"])
        self.assertIsNone(s0["matched_rate"])
        self.assertEqual(s0["expected_consumption_rate"], 0.0)
        self.assertEqual(s0["total_tasks"], 1)

        # Unknown task should NOT pollute self._tasks, but must increment total_unmatched_extra_turns
        self.assertIsNone(router.resolve_turn("ghost", "agent", {"messages": m0}))
        self.assertIsNone(router.resolve_turn("ghost", "agent", {"messages": m0}))
        s1 = router.get_stats()
        self.assertEqual(s1["total_tasks"], 1)
        self.assertNotIn("ghost", s1["tasks"])
        self.assertEqual(s1["unknown_task_ids"], ["ghost"])
        self.assertEqual(s1["unknown_task_requests"], 2)
        self.assertEqual(s1["total_unmatched_extra_turns"], 2)
        self.assertEqual(s1["strategy_counts"]["unmatched_extra"], 2)
        self.assertEqual(s1["matched_rate"], 0.0)

        # Empty router: expected_consumption_rate is None
        empty_r = GatewayReplayRouter({"schema_version": ROUTER_SCHEMA_VERSION, "tasks": {}})
        se = empty_r.get_stats()
        self.assertIsNone(se["expected_consumption_rate"])
        self.assertIsNone(se["exact_match_rate"])
        self.assertIsNone(se["matched_rate"])

    def test_tier3_and_tier4_branch_isolation(self) -> None:
        sys_msg = {"role": "system", "content": "HotpotQA LATS"}
        m_b0 = [sys_msg, {"role": "user", "content": "branch 0 orig"}]
        m_b1 = [sys_msg, {"role": "user", "content": "branch 1 orig"}]
        router = GatewayReplayRouter(
            {
                "schema_version": ROUTER_SCHEMA_VERSION,
                "tasks": {
                    "hp_sys": {
                        "turns": [
                            {
                                "x_request_id": "hp__b0",
                                "role": "agent",
                                "x_branch_idx": "0",
                                "messages_sha256": compute_messages_sha256(m_b0),
                                "system_sha256": compute_system_sha256(m_b0),
                            },
                            {
                                "x_request_id": "hp__b1",
                                "role": "agent",
                                "x_branch_idx": "1",
                                "messages_sha256": compute_messages_sha256(m_b1),
                                "system_sha256": compute_system_sha256(m_b1),
                            },
                        ]
                    },
                    "hp_nosys": {
                        "turns": [
                            {
                                "x_request_id": "hn__b0",
                                "role": "agent",
                                "x_branch_idx": "0",
                                "messages_sha256": "deadbeef0",
                                "system_sha256": "",
                            },
                            {
                                "x_request_id": "hn__b1",
                                "role": "agent",
                                "x_branch_idx": "1",
                                "messages_sha256": "deadbeef1",
                                "system_sha256": "",
                            },
                        ]
                    },
                },
            }
        )
        # Tier 3: branch 1 arrives first with drifted prompt -> must match hp__b1, NOT hp__b0
        r1 = router.resolve_turn(
            "hp_sys", "agent", {"messages": [sys_msg, {"role": "user", "content": "drifted 1"}]}, branch_idx="1"
        )
        self.assertIsNotNone(r1)
        self.assertEqual(r1["x_request_id"], "hp__b1")
        self.assertEqual(r1["match_strategy"], "system_serial")
        # Extra drifted call on branch 1 must NOT steal branch 0!
        self.assertIsNone(
            router.resolve_turn(
                "hp_sys", "agent", {"messages": [sys_msg, {"role": "user", "content": "drifted 1b"}]}, branch_idx="1"
            )
        )
        # Tier 4: branch 1 arrives first with no system prompt -> must match hn__b1, NOT hn__b0
        rn1 = router.resolve_turn(
            "hp_nosys", "agent", {"messages": [{"role": "user", "content": "drifted"}]}, branch_idx="1"
        )
        self.assertIsNotNone(rn1)
        self.assertEqual(rn1["x_request_id"], "hn__b1")
        self.assertEqual(rn1["match_strategy"], "role_serial")
        self.assertIsNone(
            router.resolve_turn(
                "hp_nosys", "agent", {"messages": [{"role": "user", "content": "drifted again"}]}, branch_idx="1"
            )
        )


class TestGatewayServerFixes(unittest.TestCase):
    def _make_upstream(self) -> tuple[FastAPI, list[bytes]]:
        up = FastAPI()
        seen_bodies: list[bytes] = []

        @up.get("/health")
        async def health():
            return {"ok": True}

        @up.post("/tokenize")
        async def tokenize():
            return {"count": 4, "max_model_len": 65536, "tokens": [1, 2, 3, 4]}

        @up.post("/v1/chat/completions")
        async def chat(request: Request):
            raw = await request.body()
            seen_bodies.append(raw)
            body = json.loads(raw)
            mode = request.headers.get("x-test-mode", "nonstream")
            if mode == "slow_hang":
                await asyncio.sleep(5.0)
                return JSONResponse({"id": "late", "choices": []})
            if body.get("stream"):
                async def gen() -> AsyncIterator[bytes]:
                    if mode == "stream_tool_buffered":
                        c1 = {"id": "raw-s", "choices": [{"index": 0, "delta": {"content": "<tool_"}, "finish_reason": None}]}
                        yield f"data: {json.dumps(c1)}\n\n".encode("utf-8")
                        await asyncio.sleep(0.06)
                        c2 = {
                            "id": "raw-s",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "content": "call><function=ping><parameter=x>ok</parameter></function></tool_call>"
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                        }
                        yield f"data: {json.dumps(c2)}\n\n".encode("utf-8")
                        yield b"data: [DONE]\n\n"
                    else:
                        c1 = {
                            "id": "raw-1tok",
                            "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
                        }
                        yield f"data: {json.dumps(c1)}\n\n".encode("utf-8")
                        yield b"data: [DONE]\n\n"
                return StreamingResponse(gen(), media_type="text/event-stream")
            # Non-streaming without upstream metrics
            return JSONResponse(
                {
                    "id": "raw-ns",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                }
            )

        return up, seen_bodies

    def test_nonstream_metrics_none_admitted_ns_forbidden_nested_and_role_error(self) -> None:
        class _DelayStartPolicy(NoOpPolicy):
            async def on_task_start(self, ctx: Any) -> None:
                await asyncio.sleep(0.02)

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            up, _ = self._make_upstream()
            up_srv = UvicornThreadServer(up).start("/health")
            self.addCleanup(up_srv.stop)

            gw_app = create_gateway_app(
                vllm_base_url=up_srv.base_url,
                run_dir=run_dir,
                policy=_DelayStartPolicy(),
                engine_name="sglang",
                emit_engine_http_trace=True,
            )
            gw_srv = UvicornThreadServer(gw_app).start("/gateway/health")
            self.addCleanup(gw_srv.stop)

            hdrs = {HDR_TASK_ID: "t1", HDR_TASK_PRIORITY: "urgent", HDR_TASK_ROLE: "agent"}
            with httpx.Client(base_url=gw_srv.base_url, trust_env=False, timeout=10.0) as client:
                # 1. task_start records gateway_admitted_ns >= gateway_registered_ns + ~20ms
                rs = client.post(
                    ROUTE_TASK_START,
                    json={"run_task_id": "t1", "priority": "urgent", "submitted_ns": 100},
                )
                self.assertEqual(rs.status_code, 200)
                t_rec = json.loads((run_dir / FILE_GATEWAY_TASKS_JSONL).read_text(encoding="utf-8").splitlines()[0])
                self.assertIn("gateway_admitted_ns", t_rec)
                self.assertGreaterEqual(t_rec["gateway_admitted_ns"], t_rec["gateway_registered_ns"] + 10_000_000)

                # 2. Invalid X-Task-Role prints VALID_ROLES (not VALID_PRIORITIES)
                r_role = client.post(
                    ROUTE_CHAT_COMPLETIONS,
                    headers={HDR_TASK_ID: "t1", HDR_TASK_ROLE: "bogus"},
                    json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(r_role.status_code, 400)
                err_txt = r_role.json()["error"]
                self.assertIn(str(VALID_ROLES), err_txt)
                self.assertNotIn("urgent", err_txt)

                # 3. Nested forbidden key in extra_body / metadata rejected on both /chat/completions and /tokenize
                for bad_extra in (
                    {"extra_body": {"solo_agent_s": 12.3}},
                    {"metadata": {"deep": [{"case_id": "x"}]}},
                ):
                    rb1 = client.post(
                        ROUTE_CHAT_COMPLETIONS,
                        headers=hdrs,
                        json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "hi"}], **bad_extra},
                    )
                    self.assertEqual(rb1.status_code, 400)
                    rb2 = client.post(
                        ROUTE_TOKENIZE,
                        headers=hdrs,
                        json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "hi"}], **bad_extra},
                    )
                    self.assertEqual(rb2.status_code, 400)

                # 4. "answer" key allowed (not in SPEC.md forbidden keys), and messages/tools exempt
                r_ok = client.post(
                    ROUTE_CHAT_COMPLETIONS,
                    headers=hdrs,
                    json={
                        "model": DEFAULT_MODEL_ID,
                        "messages": [{"role": "user", "content": "solo_agent_s"}],
                        "tools": TOOLS_SAMPLE,
                        "answer": "42",
                        "extra_body": {"answer": "42"},
                        "stream": False,
                    },
                )
                self.assertEqual(r_ok.status_code, 200)

                # 5. Streaming 1-token -> metrics_source == gateway_sse, mean_itl_ms is None
                r_s1 = client.post(
                    ROUTE_CHAT_COMPLETIONS,
                    headers={**hdrs, "x-test-mode": "stream_1tok"},
                    json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "hi"}], "stream": True},
                )
                self.assertEqual(r_s1.status_code, 200)
                _ = r_s1.text

                # 6. Streaming buffered XML <tool_call> across 60ms gap -> first != last, ITL > 0
                r_st = client.post(
                    ROUTE_CHAT_COMPLETIONS,
                    headers={**hdrs, "x-test-mode": "stream_tool_buffered"},
                    json={
                        "model": DEFAULT_MODEL_ID,
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": TOOLS_SAMPLE,
                        "stream": True,
                    },
                )
                self.assertEqual(r_st.status_code, 200)
                _ = r_st.text

            # Allow async stream cleanup to flush
            deadline = time.monotonic() + 3.0
            http_recs: list[dict[str, Any]] = []
            while time.monotonic() < deadline:
                p = run_dir / FILE_VLLM_HTTP_JSONL
                if p.is_file():
                    http_recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
                    if len(http_recs) >= 3:
                        break
                time.sleep(0.05)
            self.assertEqual(len(http_recs), 3)
            # Non-streaming
            m_ns = http_recs[0]["metrics"]
            self.assertIsNone(m_ns["time_to_first_token_ms"])
            self.assertIsNone(m_ns["mean_itl_ms"])
            self.assertEqual(m_ns["metrics_source"], "gateway_wire_unavailable")
            # 1-token stream
            m_s1 = http_recs[1]["metrics"]
            self.assertIsNotNone(m_s1["time_to_first_token_ms"])
            self.assertIsNone(m_s1["mean_itl_ms"])
            self.assertEqual(m_s1["metrics_source"], "gateway_sse")
            # Buffered tool-call stream (5 tokens across ~60ms -> ITL > 5ms, NOT collapsed to None/0)
            m_st = http_recs[2]["metrics"]
            self.assertEqual(m_st["metrics_source"], "gateway_sse")
            self.assertIsNotNone(m_st["mean_itl_ms"])
            self.assertGreater(m_st["mean_itl_ms"], 5.0)

    def test_abort_cleanup_writes_wire_trace_and_raw_bytes_reused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            up, seen_bodies = self._make_upstream()
            up_srv = UvicornThreadServer(up).start("/health")
            self.addCleanup(up_srv.stop)

            gw_app = create_gateway_app(
                vllm_base_url=up_srv.base_url,
                run_dir=run_dir,
                engine_name="vllm",
                emit_engine_http_trace=True,
            )
            gw_srv = UvicornThreadServer(gw_app).start("/gateway/health")
            self.addCleanup(gw_srv.stop)

            # Raw bytes with unusual spacing should be preserved verbatim on vllm + NoOpPolicy
            raw_payload = b'{  "model":   "Qwen3.6-35B-A3B",  "messages": [{"role":"user","content":"hi"}] }'
            with httpx.Client(base_url=gw_srv.base_url, trust_env=False, timeout=10.0) as client:
                r = client.post(
                    ROUTE_CHAT_COMPLETIONS,
                    headers={HDR_TASK_ID: "t_raw", "content-type": "application/json"},
                    content=raw_payload,
                )
                self.assertEqual(r.status_code, 200)
            self.assertEqual(seen_bodies[0], raw_payload)

            # Aborted non-streaming ASGI request (CancelledError mid-upstream) must record status 499 in http-requests.jsonl
            async def _run_cancelled() -> None:
                run_dir_c = run_dir / "cancel_sub"
                app_c = create_gateway_app(
                    vllm_base_url=up_srv.base_url,
                    run_dir=run_dir_c,
                    engine_name="vllm",
                    emit_engine_http_trace=True,
                )
                async with app_c.router.lifespan_context(app_c):
                    transport = httpx.ASGITransport(app=app_c)
                    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                        task = asyncio.create_task(
                            ac.post(
                                ROUTE_CHAT_COMPLETIONS,
                                headers={HDR_TASK_ID: "t_abort", "x-test-mode": "slow_hang"},
                                json={"model": DEFAULT_MODEL_ID, "messages": [{"role": "user", "content": "hang"}]},
                            )
                        )
                        await asyncio.sleep(0.1)
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass
                    await asyncio.gather(*list(app_c.state.cleanup_tasks), return_exceptions=False)

            asyncio.run(_run_cancelled())
            run_dir = run_dir / "cancel_sub"
            http_recs = [
                json.loads(l)
                for l in (run_dir / FILE_VLLM_HTTP_JSONL).read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            self.assertEqual(len(http_recs), 1)
            self.assertEqual(http_recs[0]["http_status"], 499)
            gw_recs = [
                json.loads(l)
                for l in (run_dir / FILE_GATEWAY_REQUESTS_JSONL).read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            self.assertEqual(len(gw_recs), 1)
            self.assertEqual(gw_recs[0]["http_status"], 499)


class TestLiveToolPluginAndStorageLayout(unittest.TestCase):
    def test_live_tool_plugin_fallback_grade_mode_and_warning(self) -> None:
        class _DummyPlugin:
            def prepare(self, case_id, workdir):
                return {}

            def run_online(self, run_task_id, case_id, priority, workdir, gateway_url, timeout_s=1800.0):
                return OnlineRunResult(
                    run_task_id=run_task_id,
                    benchmark="tac",
                    case_id=case_id,
                    priority=priority,
                    status="completed",
                    online_start_ns=1,
                    agent_start_ns=1,
                    agent_end_ns=2,
                    online_end_ns=2,
                )

            def grade(self, run_task_id, case_id, workdir):
                raise AssertionError("Should not live-grade fallback task")

            def cleanup(self, case_id, workdir):
                return {"cleaned": True}

        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "seq_1"
            wdir.mkdir()
            plan = {"seq_1": {"uses_shared_tac": True, "grade_result": {"passed": True, "score": 1.0}}}
            wrap = LiveToolReplayPluginWrapper(
                "tac",
                _DummyPlugin(),
                plan,
                live_grade=True,
                tac_shared_mode="simulated_fallback",
                simulated_fallback_plugin=_DummyPlugin(),
            )
            wrap.run_online("seq_1", "pm-shared", "normal", wdir, "http://127.0.0.1:18110")
            with self.assertLogs("bench.replay.live_tool_plugin", level="WARNING") as logs:
                gres = wrap.grade("seq_1", "pm-shared", wdir)
            self.assertEqual(gres.details["tool_exec_mode"], "simulated_fallback")
            self.assertEqual(gres.details["grade_mode"], "replayed_from_solo_due_to_fallback")
            self.assertTrue(any("simulated_fallback" in m for m in logs.output))

    def test_storage_layout_nested_aux_mixed_engine_and_backup_replays(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cold = Path(td) / "agent_serving"
            replays = cold / "replays"
            ws = cold / "workspaces"
            init_replay_experiment("qwen3.6", "stress", "exp1", engines=("vllm",), replays_root=replays)
            exp = replays / "qwen3.6/stress/exp1"
            # Nested aux wrapper (3 nested runs)
            for rid in ("R1", "R2", "R3"):
                d = exp / "vllm/_aux/archived/wrapper" / rid
                d.mkdir(parents=True)
                (d / "run-config.json").write_text("{}", encoding="utf-8")
            # Direct canary bundle with raw-engine subdir (must count as 1, no nested warning)
            canary = exp / "vllm/_aux/calib/canary_1"
            (canary / "raw-engine").mkdir(parents=True)
            (canary / "raw-engine/run-config.json").write_text("{}", encoding="utf-8")
            (canary / "command.json").write_text("{}", encoding="utf-8")

            # Mixed engine: add M0 alongside flat runs/
            (exp / "vllm/runs/flat_r1").mkdir()
            (exp / "vllm/runs/flat_r1/multi-engine-replay-summary.json").write_text(
                json.dumps({"audit_passed": True}), encoding="utf-8"
            )
            (exp / "vllm/M0/runs/sc_r1").mkdir(parents=True)
            (exp / "vllm/M0/runs/sc_r1/multi-engine-replay-summary.json").write_text(
                json.dumps({"audit_passed": True}), encoding="utf-8"
            )

            # Post-cutoff backup_replays in workspaces -> WARN, strict_ok still True
            br = ws / "bob/sub/backup_replays/old_run/multi-engine-replay-summary.json"
            br.parent.mkdir(parents=True)
            br.write_text("{}", encoding="utf-8")
            fresh_ts = max(time.time(), 1797500000.0)
            os.utime(br, (fresh_ts, fresh_ts))

            idx = generate_replays_index(replays_root=replays, write_files=False)
            self.assertEqual(idx["total_runs"], 2)  # both flat_r1 and sc_r1 indexed!
            self.assertEqual(idx["total_aux_runs"], 4)  # 3 nested + 1 canary
            self.assertEqual(idx["experiments"][0]["engines"]["vllm"]["layout_mode"], "mixed")

            rep = audit_replays_tree(replays_root=replays, cold_root=cold)
            self.assertTrue(rep["ok"])
            self.assertTrue(rep["strict_ok"])
            warn_codes = [v["code"] for v in rep["violations"] if v["severity"] == "warning"]
            self.assertIn("nested_aux_dir", warn_codes)
            self.assertEqual(warn_codes.count("nested_aux_dir"), 1)  # canary not flagged
            self.assertIn("mixed_engine_layout", warn_codes)
            self.assertIn("workspace_backup_replays", warn_codes)


class TestPluginsGateLockAndScripts(unittest.TestCase):
    def test_swe_budget_never_overflows_64k(self) -> None:
        for count in range(65470, 65537):
            b = _compute_swe_token_budget(count, 65536, live_tool_replay=True)
            if 65536 - count > 16:
                self.assertIsNotNone(b, f"count={count}")
                self.assertGreaterEqual(b, 1)
                self.assertLessEqual(count + b, 65536 - 16)
            else:
                self.assertIsNone(b, f"count={count}")
        self.assertIn("BENCH_SWE_HTTP_TIMEOUT_S", _SWE_STAGE_SCRIPT)

    def test_tau_build_env_strips_proxies(self) -> None:
        plugin = TauPlugin()
        with mock.patch.dict(
            os.environ,
            {
                "http_proxy": "http://proxy:1",
                "https_proxy": "http://proxy:2",
                "HTTP_PROXY": "http://proxy:3",
                "HTTPS_PROXY": "http://proxy:4",
                "all_proxy": "socks5://proxy:5",
                "ALL_PROXY": "socks5://proxy:6",
            },
            clear=False,
        ):
            env = plugin._build_env()
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            self.assertNotIn(k, env)

    def test_sab_candidate_log_tail_utf8_boundary_no_replacement_char(self) -> None:
        stubs = {}
        for mod_name, attrs in (
            ("catalog", {}),
            ("runtime", {}),
            ("evaluate_attempt", {"output_path": lambda *a, **k: None}),
            ("public_output_feedback", {"inspect_outputs": lambda *a, **k: {}}),
        ):
            m = types.ModuleType(mod_name)
            for ak, av in attrs.items():
                setattr(m, ak, av)
            stubs[mod_name] = m
        with mock.patch.dict(sys.modules, stubs):
            runner = _load_module("_test_sab_runner", "external_glue/sab/runner.py")

        sample = ("A" * 10 + "é中😀" * 8 + "END").encode("utf-8")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out.log"
            p.write_bytes(sample)
            for max_b in range(0, len(sample) + 3):
                res = runner.candidate_log_tail(p, max_b)
                self.assertNotIn("\ufffd", res["text"], f"replacement char at max_bytes={max_b}")
                self.assertEqual(res["truncated"], len(sample) > max_b)
            self.assertEqual(runner.candidate_log_tail(p, 3)["text"], "END")

    def test_bfcl_plugin_bare_shell_import_safe(self) -> None:
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "PYTHONPATH": str(REPO_ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
        }
        code = (
            "import bench.plugins\n"
            "import bench.plugins.bfcl_plugin\n"
            "import bench.plugins.tau_plugin\n"
            "import bench.plugins.swe_plugin\n"
            "import bench.plugins.tac_plugin\n"
            "print('OK')\n"
        )
        env_cmd = [
            "env",
            "-i",
            *(f"{k}={v}" for k, v in env.items()),
            sys.executable,
            "-c",
            code,
        ]
        proc = subprocess.run(
            env_cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("OK", proc.stdout)

    def test_gate_v2_k3_determinism_checks(self) -> None:
        mod = _load_module("_test_gate_v2_k3", "scripts/gate_v2_k3_determinism.py")
        with self.assertRaises(SystemExit) as cm:
            mod.parse_args(["--trajectory-dir", "/tmp/t", "--out-dir", "/tmp/o", "--k-runs", "0"])
        self.assertEqual(cm.exception.code, 2)

        args = mod.parse_args(["--trajectory-dir", "/tmp/t", "--out-dir", "/tmp/o"])
        self.assertEqual(args.shm_root, Path(f"/dev/shm/r_k3_gate_{os.getuid()}_{os.getpid()}"))

        captured: dict[str, Any] = {}

        class _Tok:
            def apply_chat_template(self, msgs, **kw):
                captured["tools"] = kw.get("tools")
                return [1, 2, 3]

        tools = [{"type": "function", "function": {"name": "f", "response": {"type": "object"}, "parameters": {}}}]
        cnt = mod.count_prompt_tokens(_Tok(), {"messages": [{"role": "user", "content": "hi"}], "tools": tools})
        self.assertEqual(cnt, 3)
        self.assertNotIn("response", captured["tools"][0]["function"])
        # Original caller list not mutated
        self.assertIn("response", tools[0]["function"])

        # Rejects status=None and invokes teardown_run in finally
        teardown_called: list[bool] = []

        class _NoneStatusPlugin:
            def prepare(self, case_id, wdir):
                wdir.mkdir(parents=True, exist_ok=True)

            def run_online(self, **kw):
                return types.SimpleNamespace(status=None)

            def cleanup(self, case_id, wdir):
                pass

            def teardown_run(self):
                teardown_called.append(True)

        with tempfile.TemporaryDirectory() as td:
            res_loop = None
            with mock.patch.object(mod, "get_plugin", return_value=_NoneStatusPlugin()), \
                 mock.patch.object(mod, "_get_tokenizer", return_value=_Tok()), \
                 mock.patch.object(mod, "zstd_decompress_bytes", return_value=json.dumps({
                     "dag": {"turns": [{"turn_idx": 1, "prompt_tokens": 3, "raw_body": json.dumps({"messages": [{"role": "user", "content": "hi"}]}), "output_token_ids": []}]}
                 }).encode("utf-8")), \
                 mock.patch.object(mod, "build_recorded_replay_plan", return_value=[{"turn_idx": 1, "recorded_prompt_tokens": 3, "recorded_prompt_ids_sha256": None, "completion_tokens": 1, "assistant_message": {"role": "assistant", "content": "ok"}}]):
                tf = Path(td) / "x.json.zst"
                tf.write_bytes(b"stub")
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("BENCH_LIVE_TOOL_REPLAY", None)
                    res_loop = mod._eval_single_task("bfcl", "c1", str(tf), "/tmp/m", "m", td, 1, 0, 45.0, 10.0)
                    self.assertIsNone(os.environ.get("BENCH_LIVE_TOOL_REPLAY"))
            self.assertFalse(res_loop["certified"])
            self.assertIn("online_status=None", res_loop["reason"])
            self.assertEqual(teardown_called, [True])

    def test_lock_guard_8_a800_and_pod_host_and_no_h100(self) -> None:
        expected = {
            "deeplearni-11121657": "nscc",
            "deeplearni-114342": "nscc2",
            "deeplearni-12122927": "nscc3",
            "deeplearni-11121824": "nscc5",
            "deeplearni-14144424": "nscc6",
            "deeplearni-14125335": "nscc7",
            "deeplearni-141255089v5": "nscc8",
            "deeplearni-1415152": "nscc9",
        }
        self.assertEqual(SVC_TO_ALIAS, expected)
        self.assertNotIn("deeplearni-2221349", SVC_TO_ALIAS)
        self.assertNotIn("deeplearni-210355", SVC_TO_ALIAS)
        self.assertNotIn("deeplearni-7162246", SVC_TO_ALIAS)
        self.assertIn("deeplearni-4125031", EXCLUDED_SVC_HOSTS)
        # H100 left untouched (returns None without extra_nodes registration)
        self.assertIsNone(resolve_nscc_node_alias("deeplearni-7162246-abcde", env={"BENCH_COLD_ROOT": "/nonexistent"}))
        with self.assertRaises(RuntimeError) as cm:
            resolve_nscc_node_alias("deeplearni-4125031-xyz", env={"BENCH_COLD_ROOT": "/nonexistent"})
        self.assertIn("active A800 nodes", str(cm.exception))

        # LOCK_POD_HOST validation
        with tempfile.TemporaryDirectory() as td:
            locks = Path(td) / "locks"
            nl = locks / "NODE_nscc2.lock"
            nl.mkdir(parents=True)
            (nl / "meta.env").write_text(
                'LOCK_USER="alice"\nLOCK_PID="10"\nLOCK_POD_HOST="deeplearni-114342-oldpod"\n',
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError) as cm2:
                verify_cluster_execution_lock(
                    locks_dir=locks,
                    hostname="deeplearni-114342-newpod",
                    pid=20,
                    ancestor_pids={10, 20},
                    env={"BENCH_USER": "alice"},
                )
            self.assertIn("LOCK_POD_HOST", str(cm2.exception))
            ok = verify_cluster_execution_lock(
                locks_dir=locks,
                hostname="deeplearni-114342-oldpod",
                pid=20,
                ancestor_pids={10, 20},
                env={"BENCH_USER": "alice"},
            )
            self.assertTrue(ok["enforced"])

    def test_shell_scripts_syntax_and_env_idempotency(self) -> None:
        proc = subprocess.run(
            ["bash", "-n", str(REPO_ROOT / "scripts/env_nscc.sh"), str(REPO_ROOT / "scripts/mount_tac_seeds.sh")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

        with tempfile.TemporaryDirectory() as td:
            rt = Path(td) / "rt"
            # Source twice with unset LD_LIBRARY_PATH and missing cu13 -> no trailing colon, idempotent, caches set
            cmd = (
                f"set -euo pipefail; unset LD_LIBRARY_PATH || true; "
                f"export BENCH_RUNTIME_ROOT='{rt}' BENCH_SKIP_SYNC_CHECK=1 BENCH_COLD_ROOT='{td}/cold' "
                f"BENCH_HOME='{rt}/hot_bench' PATH=/usr/bin:/bin; "
                f"source '{REPO_ROOT}/scripts/env_nscc.sh'; "
                f"P1=\"$PATH\"; L1=\"$LD_LIBRARY_PATH\"; "
                f"source '{REPO_ROOT}/scripts/env_nscc.sh'; "
                f"test \"$P1\" = \"$PATH\"; test \"$L1\" = \"$LD_LIBRARY_PATH\"; "
                f"case \"$L1\" in *:) echo TRAILING_COLON; exit 1;; esac; "
                f"echo \"PIP=$PIP_CACHE_DIR HF=$HF_HOME TORCH=$TORCH_HOME UV=$UV_CACHE_DIR MS=$MODELSCOPE_CACHE MPL=$MPLCONFIGDIR LD=$L1\""
            )
            clean_env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "USER": "tester"}
            p2 = subprocess.run(["bash", "-c", cmd], env=clean_env, capture_output=True, text=True, check=False)
            self.assertEqual(p2.returncode, 0, msg=p2.stdout + p2.stderr)
            self.assertIn(f"PIP={rt}/cache/pip", p2.stdout)
            self.assertIn(f"MPL={rt}/cache/matplotlib", p2.stdout)
            self.assertNotIn("/cuda/12.3/lib:", p2.stdout)
            self.assertNotIn("/cuda/12.3/lib\n", p2.stdout)


if __name__ == "__main__":
    unittest.main()
