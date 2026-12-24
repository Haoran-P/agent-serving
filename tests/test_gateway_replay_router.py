"""Unit and integration tests for GatewayReplayRouter, TAC Plane UUID oracle, and Gateway live-tool replay."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from typing import Any, AsyncIterator
from unittest import mock

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
import numpy as np

from bench.contracts import (
    DEFAULT_MODEL_ID,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_VLLM_HTTP_JSONL,
    HDR_TASK_ID,
    HDR_TASK_PRIORITY,
    HDR_TASK_ROLE,
    ROUTE_CHAT_COMPLETIONS,
    ROUTE_TASK_END,
    ROUTE_TASK_START,
)
from bench.gateway.server import create_gateway_app
from bench.replay.gateway_router import (
    ROUTER_SCHEMA_VERSION,
    ROUTER_STATS_SCHEMA_VERSION,
    TAC_PLANE_ORACLE_SCHEMA_VERSION,
    GatewayReplayRouter,
    canonicalize_messages_for_hash,
    compute_messages_sha256,
    compute_system_sha256,
    extract_plane_tool_oracle,
    normalize_temperature,
)
from bench.replay.trajectory_loader import (
    package_and_save_task_trajectory,
    unpack_trajectories_to_replay_bundle,
)
from tests.mock_vllm import UvicornThreadServer

QWEN36_FROZEN_TRAJ_ROOT = Path(
    "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/trajectories_v034_qwen36_64k"
)


def _make_turn_entry(
    idx: int,
    run_task_id: str,
    orig_xrid: str,
    role: str,
    messages: list[dict[str, Any]],
    temperature: float | None = 0.0,
    pred_indices: list[int] | None = None,
) -> dict[str, Any]:
    xrid = f"{run_task_id}__{orig_xrid}"
    return {
        "idx": idx,
        "turn_idx": idx + 1,
        "x_request_id": xrid,
        "canonical_rid": f"chatcmpl-{xrid}",
        "role": role,
        "pred_indices": list(pred_indices or []),
        "temperature": normalize_temperature(temperature),
        "messages_sha256": compute_messages_sha256(messages),
        "system_sha256": compute_system_sha256(messages),
        "num_messages": len(messages),
        "prompt_tokens": 100 + idx * 10,
        "completion_tokens": 20 + idx,
    }


def _find_forbidden_keys_recursive(obj: Any) -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("case_id", "solo_agent_s"):
                found.append(str(k))
            found.extend(_find_forbidden_keys_recursive(v))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_find_forbidden_keys_recursive(item))
    return found


class TestCanonicalHashingAndSystemDigest(unittest.TestCase):
    def test_canonicalize_strips_volatile_tool_ids_without_mutating(self) -> None:
        msgs_vllm = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Book a flight"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "chatcmpl-tool-96264c0c7ba0581e",
                        "type": "function",
                        "function": {"name": "search_flight", "arguments": '{"from":"SFO","to":"NYC"}'},
                    },
                    {
                        "id": "chatcmpl-tool-8d1caff2f7939075",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "chatcmpl-tool-96264c0c7ba0581e", "content": '{"flights":[]}'},
            {"role": "tool", "tool_call_id": "chatcmpl-tool-8d1caff2f7939075", "content": '{"temp":20}'},
        ]
        msgs_sglang_norm = [
            {"content": "You are a helpful assistant.", "role": "system"},
            {"content": "Book a flight", "role": "user"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_aaaaaaaaaaaaaaaa",
                        "function": {"arguments": '{"from":"SFO","to":"NYC"}', "name": "search_flight"},
                    },
                    {
                        "type": "function",
                        "id": "call_bbbbbbbbbbbbbbbb",
                        "function": {"arguments": '{"city":"NYC"}', "name": "get_weather"},
                    },
                ],
            },
            {"content": '{"flights":[]}', "role": "tool", "tool_call_id": "call_aaaaaaaaaaaaaaaa"},
            {"content": '{"temp":20}', "role": "tool", "tool_call_id": "call_bbbbbbbbbbbbbbbb"},
        ]

        canon_a = canonicalize_messages_for_hash(msgs_vllm)
        canon_b = canonicalize_messages_for_hash(msgs_sglang_norm)
        self.assertEqual(canon_a, canon_b)
        self.assertEqual(compute_messages_sha256(msgs_vllm), compute_messages_sha256(msgs_sglang_norm))
        self.assertNotIn("tool_call_id", canon_a)
        self.assertNotIn("chatcmpl-tool-", canon_a)
        self.assertNotIn("call_aaaa", canon_b)
        # Ensure inputs were not mutated
        self.assertEqual(msgs_vllm[2]["tool_calls"][0]["id"], "chatcmpl-tool-96264c0c7ba0581e")
        self.assertEqual(msgs_vllm[3]["tool_call_id"], "chatcmpl-tool-96264c0c7ba0581e")

    def test_compute_system_sha256_explicit_and_sotopia_and_empty(self) -> None:
        self.assertEqual(compute_system_sha256([]), "")
        self.assertEqual(compute_system_sha256([{"role": "user", "content": "plain prompt"}]), "")

        sys_a1 = compute_system_sha256(
            [{"role": "system", "content": "You are NPC Alice."}, {"role": "user", "content": "Turn 1"}]
        )
        sys_a2 = compute_system_sha256(
            [{"role": "system", "content": "You are NPC Alice."}, {"role": "user", "content": "Turn 2 drifted"}]
        )
        sys_b = compute_system_sha256(
            [{"role": "system", "content": "You are NPC Bob."}, {"role": "user", "content": "Turn 1"}]
        )
        self.assertTrue(sys_a1)
        self.assertEqual(sys_a1, sys_a2)
        self.assertNotEqual(sys_a1, sys_b)

        # Multiple system messages concatenated cleanly
        sys_multi = compute_system_sha256(
            [{"role": "system", "content": "Part 1"}, {"role": "system", "content": "Part 2"}]
        )
        self.assertNotEqual(sys_multi, compute_system_sha256([{"role": "system", "content": "Part 1"}]))

        # Real TAC Sotopia NPC format (single user message with persona preamble before Conversation Starts:)
        sotopia_huang_t1 = (
            "Imagine you are Huang Jie.\n"
            "Here is the context of this interaction:\n"
            "Participants: theagentcompany AI and Huang Jie\n"
            "Conversation Starts:\nTurn #0: hi"
        )
        sotopia_huang_t2 = (
            "Imagine you are Huang Jie.\n"
            "Here is the context of this interaction:\n"
            "Participants: theagentcompany AI and Huang Jie\n"
            "Conversation Starts:\nTurn #0: hi\nTurn #1: hello\nTurn #2: drifted text"
        )
        sotopia_mike_t1 = (
            "Imagine you are Mike Chen.\n"
            "Here is the context of this interaction:\n"
            "Participants: theagentcompany AI and Mike Chen\n"
            "Conversation Starts:\nTurn #0: hi"
        )
        h_huang_1 = compute_system_sha256([{"role": "user", "content": sotopia_huang_t1}])
        h_huang_2 = compute_system_sha256([{"role": "user", "content": sotopia_huang_t2}])
        h_mike_1 = compute_system_sha256([{"role": "user", "content": sotopia_mike_t1}])
        self.assertTrue(h_huang_1)
        self.assertEqual(h_huang_1, h_huang_2)
        self.assertNotEqual(h_huang_1, h_mike_1)


class TestGatewayReplayRouterMatching(unittest.TestCase):
    def test_bfcl_serial_and_tau_strict_role_isolation(self) -> None:
        # BFCL: 3 serial agent turns (volatile tool_call_id changes between record & replay)
        bfcl_m0 = [{"role": "system", "content": "BFCL sys"}, {"role": "user", "content": "cd /home"}]
        bfcl_m1 = bfcl_m0 + [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "rec_1", "type": "function", "function": {"name": "cd", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "rec_1", "content": "ok"},
        ]
        bfcl_m2 = bfcl_m1 + [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "rec_2", "type": "function", "function": {"name": "ls", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "rec_2", "content": "file.txt"},
        ]

        # Tau: interleaved user_simulator & agent turns
        tau_u0 = [{"role": "system", "content": "User sim guidelines"}, {"role": "user", "content": "start"}]
        tau_a0 = [{"role": "system", "content": "Agent policy"}, {"role": "user", "content": "I need refund"}]
        tau_u1 = tau_u0 + [{"role": "assistant", "content": "I need refund"}, {"role": "user", "content": "order id?"}]
        tau_a1 = tau_a0 + [{"role": "assistant", "content": "order id?"}, {"role": "user", "content": "#12345"}]

        router = GatewayReplayRouter(
            {
                "schema_version": ROUTER_SCHEMA_VERSION,
                "tasks": {
                    "bfcl_01": {
                        "turns": [
                            _make_turn_entry(0, "bfcl_01", "b0", "agent", bfcl_m0, temperature=0.0),
                            _make_turn_entry(1, "bfcl_01", "b1", "agent", bfcl_m1, temperature=0.0),
                            _make_turn_entry(2, "bfcl_01", "b2", "agent", bfcl_m2, temperature=0.0),
                        ]
                    },
                    "tau_01": {
                        "turns": [
                            _make_turn_entry(0, "tau_01", "u0", "user_simulator", tau_u0, temperature=0.0),
                            _make_turn_entry(1, "tau_01", "a0", "agent", tau_a0, temperature=0.0),
                            _make_turn_entry(2, "tau_01", "u1", "user_simulator", tau_u1, temperature=0.0),
                            _make_turn_entry(3, "tau_01", "a1", "agent", tau_a1, temperature=0.0),
                        ]
                    },
                },
            }
        )

        # Replay BFCL with regenerated call_* IDs -> must still exact_hash_temp match!
        live_m1 = bfcl_m0 + [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_live_xyz", "type": "function", "function": {"name": "cd", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_live_xyz", "content": "ok"},
        ]
        m0 = router.resolve_turn("bfcl_01", "agent", {"messages": bfcl_m0, "temperature": 0.0})
        m1 = router.resolve_turn("bfcl_01", "agent", {"messages": live_m1, "temperature": 0.0})
        m2 = router.resolve_turn("bfcl_01", "agent", {"messages": bfcl_m2, "temperature": 0.0})
        self.assertIsNotNone(m0)
        self.assertIsNotNone(m1)
        self.assertIsNotNone(m2)
        self.assertEqual(
            [m0["x_request_id"], m1["x_request_id"], m2["x_request_id"]],
            ["bfcl_01__b0", "bfcl_01__b1", "bfcl_01__b2"],
        )
        self.assertEqual(m1["match_strategy"], "exact_hash_temp")

        # Replay Tau: exhaust both agent turns FIRST while user_simulator turns are still unconsumed!
        ta0 = router.resolve_turn("tau_01", "agent", {"messages": tau_a0, "temperature": 0.0})
        ta1 = router.resolve_turn("tau_01", "agent", {"messages": tau_a1, "temperature": 0.0})
        self.assertEqual(ta0["x_request_id"], "tau_01__a0")
        self.assertEqual(ta1["x_request_id"], "tau_01__a1")

        # Extra agent turn must NOT steal unconsumed user_simulator turns!
        ta_extra = router.resolve_turn(
            "tau_01",
            "agent",
            {"messages": tau_a1 + [{"role": "user", "content": "extra"}], "temperature": 0.0},
        )
        self.assertIsNone(ta_extra)

        # Both user_simulator turns remain intact and match cleanly
        tu0 = router.resolve_turn("tau_01", "user_simulator", {"messages": tau_u0, "temperature": 0.0})
        tu1 = router.resolve_turn("tau_01", "user_simulator", {"messages": tau_u1, "temperature": 0.0})
        self.assertEqual(tu0["x_request_id"], "tau_01__u0")
        self.assertEqual(tu1["x_request_id"], "tau_01__u1")

        stats = router.get_stats()
        self.assertEqual(stats["tasks"]["tau_01"]["expected_turns"], 4)
        self.assertEqual(stats["tasks"]["tau_01"]["matched_turns"], 4)
        self.assertEqual(stats["tasks"]["tau_01"]["unmatched_extra_turns"], 1)

    def test_hotpotqa_lats_out_of_order_parallel_fanout_and_thread_safety(self) -> None:
        exp_msgs = [
            {"role": "system", "content": "Solve QA task with Thought, Action, Observation."},
            {"role": "user", "content": "Question: Who directed Inception?"},
        ]
        val_msgs_1 = [
            {"role": "system", "content": "You are a strict evaluator."},
            {"role": "user", "content": "Evaluate branch 1"},
        ]
        val_msgs_2 = [
            {"role": "system", "content": "You are a strict evaluator."},
            {"role": "user", "content": "Evaluate branch 2"},
        ]
        val_msgs_3 = [
            {"role": "system", "content": "You are a strict evaluator."},
            {"role": "user", "content": "Evaluate branch 3"},
        ]

        router = GatewayReplayRouter(
            {
                "schema_version": ROUTER_SCHEMA_VERSION,
                "tasks": {
                    "hp_01": {
                        "turns": [
                            _make_turn_entry(0, "hp_01", "exp_greedy", "agent", exp_msgs, temperature=0.15),
                            _make_turn_entry(1, "hp_01", "exp_samp_a", "agent", exp_msgs, temperature=0.7),
                            _make_turn_entry(2, "hp_01", "exp_samp_b", "agent", exp_msgs, temperature=0.7),
                            _make_turn_entry(
                                3, "hp_01", "val_1", "agent", val_msgs_1, temperature=0.0, pred_indices=[0, 1, 2]
                            ),
                            _make_turn_entry(
                                4, "hp_01", "val_2", "agent", val_msgs_2, temperature=0.0, pred_indices=[0, 1, 2]
                            ),
                            _make_turn_entry(
                                5, "hp_01", "val_3", "agent", val_msgs_3, temperature=0.0, pred_indices=[0, 1, 2]
                            ),
                        ]
                    }
                },
            }
        )

        # Out-of-order K=3 expansions: temp=0.7 arrives BEFORE temp=0.15!
        r_s1 = router.resolve_turn("hp_01", "agent", {"messages": exp_msgs, "temperature": 0.70001})
        r_s2 = router.resolve_turn("hp_01", "agent", {"messages": exp_msgs, "temperature": 0.7})
        r_g = router.resolve_turn("hp_01", "agent", {"messages": exp_msgs, "temperature": 0.15})
        self.assertEqual(r_s1["x_request_id"], "hp_01__exp_samp_a")
        self.assertEqual(r_s2["x_request_id"], "hp_01__exp_samp_b")
        self.assertEqual(r_g["x_request_id"], "hp_01__exp_greedy")
        self.assertEqual(r_g["match_strategy"], "exact_hash_temp")

        # Parallel M=3 value-evals arriving concurrently in reversed order via threads
        val_requests = [
            ({"messages": val_msgs_3, "temperature": 0.0}, "hp_01__val_3"),
            ({"messages": val_msgs_1, "temperature": 0.0}, "hp_01__val_1"),
            ({"messages": val_msgs_2, "temperature": 0.0}, "hp_01__val_2"),
        ]
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(router.resolve_turn, "hp_01", "agent", req) for req, _ in val_requests]
            results = [f.result() for f in futs]

        for res, (_, expected_xrid) in zip(results, val_requests):
            self.assertIsNotNone(res)
            self.assertEqual(res["x_request_id"], expected_xrid)
            self.assertEqual(res["match_strategy"], "exact_hash_temp")

        stats = router.get_stats()
        self.assertEqual(stats["strategy_counts"]["exact_hash_temp"], 6)
        self.assertEqual(stats["total_unconsumed_turns"], 0)
        self.assertEqual(stats["exact_match_rate"], 1.0)

    def test_drifted_prompt_fallbacks_swe_sab_and_exact_hash_temp_omitted(self) -> None:
        swe_sys = "You are a SWE software engineer."
        m0 = [{"role": "system", "content": swe_sys}, {"role": "user", "content": "pid=1001 ts=1700000001"}]
        m1 = m0 + [{"role": "assistant", "content": "ls"}, {"role": "user", "content": "ts=1700000002"}]
        no_sys_m0 = [{"role": "user", "content": "no system prompt prompt_v1"}]

        router = GatewayReplayRouter(
            {
                "schema_version": ROUTER_SCHEMA_VERSION,
                "tasks": {
                    "swe_01": {
                        "turns": [
                            _make_turn_entry(0, "swe_01", "s0", "agent", m0, temperature=1.0),
                            _make_turn_entry(1, "swe_01", "s1", "agent", m1, temperature=1.0),
                        ]
                    },
                    "sab_01": {
                        "turns": [
                            _make_turn_entry(0, "sab_01", "k0", "agent", no_sys_m0, temperature=None),
                            _make_turn_entry(1, "sab_01", "k1", "agent", no_sys_m0, temperature=0.2),
                        ]
                    },
                },
            }
        )

        # Drifted SWE prompts (different timestamps/ASLR) -> system_serial matches in FIFO order
        d0 = router.resolve_turn(
            "swe_01",
            "agent",
            {
                "messages": [{"role": "system", "content": swe_sys}, {"role": "user", "content": "pid=9999 ts=1999999999"}],
                "temperature": 1.0,
            },
        )
        d1 = router.resolve_turn(
            "swe_01",
            "agent",
            {
                "messages": [{"role": "system", "content": swe_sys}, {"role": "user", "content": "drifted turn 2"}],
                "temperature": 1.0,
            },
        )
        self.assertEqual(d0["x_request_id"], "swe_01__s0")
        self.assertEqual(d0["match_strategy"], "system_serial")
        self.assertEqual(d1["x_request_id"], "swe_01__s1")
        self.assertEqual(d1["match_strategy"], "system_serial")

        # Exact hash when temperature omitted -> exact_hash
        k0 = router.resolve_turn("sab_01", "agent", {"messages": no_sys_m0})
        self.assertEqual(k0["x_request_id"], "sab_01__k0")
        self.assertEqual(k0["match_strategy"], "exact_hash")

        # Drifted prompt with no system prompt -> role_serial
        k1 = router.resolve_turn(
            "sab_01", "agent", {"messages": [{"role": "user", "content": "drifted no sys"}], "temperature": 0.2}
        )
        self.assertEqual(k1["x_request_id"], "sab_01__k1")
        self.assertEqual(k1["match_strategy"], "role_serial")

    def test_multi_npc_tac_disambiguation_both_system_and_sotopia(self) -> None:
        # Case A: Two NPCs sharing role="user_simulator" with distinct role="system" prompts
        npc_a_t1 = [{"role": "system", "content": "You are colleague Alice (HR)."}, {"role": "user", "content": "Hi Alice"}]
        npc_b_t1 = [{"role": "system", "content": "You are colleague Bob (Finance)."}, {"role": "user", "content": "Hi Bob"}]
        npc_a_t2 = [{"role": "system", "content": "You are colleague Alice (HR)."}, {"role": "user", "content": "Thanks Alice"}]

        # Case B: Real Sotopia single-user-message NPCs (Huang Jie & Mike Chen)
        sot_huang_1 = [
            {
                "role": "user",
                "content": (
                    "Imagine you are Huang Jie.\n"
                    "Here is the context of this interaction:\n"
                    "Participants: AI and Huang Jie\n"
                    "Conversation Starts:\nTurn #0: Hi Huang"
                ),
            }
        ]
        sot_mike_1 = [
            {
                "role": "user",
                "content": (
                    "Imagine you are Mike Chen.\n"
                    "Here is the context of this interaction:\n"
                    "Participants: AI and Mike Chen\n"
                    "Conversation Starts:\nTurn #0: Hi Mike"
                ),
            }
        ]

        router = GatewayReplayRouter(
            {
                "schema_version": ROUTER_SCHEMA_VERSION,
                "tasks": {
                    "tac_sys": {
                        "turns": [
                            _make_turn_entry(0, "tac_sys", "a1", "user_simulator", npc_a_t1, temperature=0.7),
                            _make_turn_entry(1, "tac_sys", "b1", "user_simulator", npc_b_t1, temperature=0.7),
                            _make_turn_entry(2, "tac_sys", "a2", "user_simulator", npc_a_t2, temperature=0.7),
                        ]
                    },
                    "tac_sot": {
                        "turns": [
                            _make_turn_entry(0, "tac_sot", "h1", "user_simulator", sot_huang_1, temperature=0.7),
                            _make_turn_entry(1, "tac_sot", "m1", "user_simulator", sot_mike_1, temperature=0.7),
                        ]
                    },
                },
            }
        )

        # Bob arrives FIRST with a drifted user message -> must match b1 via system_serial, NOT a1!
        rb = router.resolve_turn(
            "tac_sys",
            "user_simulator",
            {
                "messages": [
                    {"role": "system", "content": "You are colleague Bob (Finance)."},
                    {"role": "user", "content": "Hi Bob (drifted ts)"},
                ],
                "temperature": 0.7,
            },
        )
        self.assertEqual(rb["x_request_id"], "tac_sys__b1")
        self.assertEqual(rb["match_strategy"], "system_serial")

        # Alice arrives with drifted messages -> gets a1 then a2 in FIFO order!
        ra1 = router.resolve_turn(
            "tac_sys",
            "user_simulator",
            {
                "messages": [
                    {"role": "system", "content": "You are colleague Alice (HR)."},
                    {"role": "user", "content": "Drifted 1"},
                ],
                "temperature": 0.7,
            },
        )
        ra2 = router.resolve_turn(
            "tac_sys",
            "user_simulator",
            {
                "messages": [
                    {"role": "system", "content": "You are colleague Alice (HR)."},
                    {"role": "user", "content": "Drifted 2"},
                ],
                "temperature": 0.7,
            },
        )
        self.assertEqual([ra1["x_request_id"], ra2["x_request_id"]], ["tac_sys__a1", "tac_sys__a2"])

        # Sotopia Mike arrives BEFORE Huang with drifted dialogue -> matches m1 via system_serial!
        rm = router.resolve_turn(
            "tac_sot",
            "user_simulator",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Imagine you are Mike Chen.\n"
                            "Here is the context of this interaction:\n"
                            "Participants: AI and Mike Chen\n"
                            "Conversation Starts:\nTurn #0: Slightly different wording"
                        ),
                    }
                ],
                "temperature": 0.7,
            },
        )
        self.assertEqual(rm["x_request_id"], "tac_sot__m1")
        self.assertEqual(rm["match_strategy"], "system_serial")

    def test_extra_overflow_and_unknown_task_and_dump_stats(self) -> None:
        m0 = [{"role": "user", "content": "hello"}]
        router = GatewayReplayRouter(
            {
                "schema_version": ROUTER_SCHEMA_VERSION,
                "tasks": {
                    "t1": {
                        "turns": [
                            _make_turn_entry(0, "t1", "x0", "agent", m0, temperature=0.0),
                        ]
                    }
                },
            }
        )
        self.assertIsNotNone(router.resolve_turn("t1", "agent", {"messages": m0, "temperature": 0.0}))
        # Overflow turn on known task
        self.assertIsNone(router.resolve_turn("t1", "agent", {"messages": m0, "temperature": 0.0}))
        # Unknown task
        self.assertIsNone(router.resolve_turn("unknown_task", "agent", {"messages": m0, "temperature": 0.0}))

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "stats.json"
            router.dump_stats(out_p)
            loaded = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema_version"], ROUTER_STATS_SCHEMA_VERSION)
            self.assertEqual(loaded["total_expected_turns"], 1)
            self.assertEqual(loaded["total_matched_turns"], 1)
            self.assertEqual(loaded["total_unmatched_extra_turns"], 2)
            self.assertEqual(loaded["strategy_counts"]["unmatched_extra"], 2)
            self.assertEqual(_find_forbidden_keys_recursive(loaded), [])


class TestPlaneToolOracleExtractor(unittest.TestCase):
    def test_extract_plane_tool_oracle_dedup_nested_errors_and_non_json(self) -> None:
        u_proj = "303ba1de-fedd-4500-b54f-359f80233a4b"
        u_user = "f410bed0-db9c-4b33-8545-7957197f3086"
        u_iss1 = "2a28cd74-9358-4840-a1ca-1e433c29ebf8"
        u_iss2 = "a25da488-d56a-4536-9aa1-6dbceb133e97"
        u_bad = "6bba8f73-3c9b-4a44-a4b7-0c8e3e3e3e3e"
        u_raw = "11111111-2222-3333-4444-555555555555"

        base_msgs = [
            {"role": "system", "content": "TAC agent"},
            {"role": "user", "content": "Manage plane issues"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "tc_proj",
                        "type": "function",
                        "function": {
                            "name": "plane_request",
                            "arguments": json.dumps(
                                {"method": "POST", "path": "projects/", "body": {"name": "Backend"}}
                            ),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "tc_proj",
                "content": json.dumps({"id": u_proj, "meta": {"created_by": u_user}, "members": [u_user]}),
            },
        ]

        turn2_msgs = base_msgs + [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    # Non-plane tool mixed in same assistant message
                    {
                        "id": "tc_bash",
                        "type": "function",
                        "function": {"name": "execute_bash", "arguments": '{"command":"ls"}'},
                    },
                    # Two parallel plane_request calls + one error + one non-JSON
                    {
                        "id": "tc_i1",
                        "type": "function",
                        "function": {
                            "name": "plane_request",
                            "arguments": json.dumps({"method": "POST", "path": f"projects/{u_proj}/issues/"}),
                        },
                    },
                    {
                        "id": "tc_i2",
                        "type": "function",
                        "function": {
                            "name": "plane_request",
                            "arguments": json.dumps({"method": "GET", "path": f"projects/{u_proj}/issues/"}),
                        },
                    },
                    {
                        "id": "tc_err",
                        "type": "function",
                        "function": {
                            "name": "plane_request",
                            "arguments": json.dumps({"method": "PATCH", "path": f"projects/{u_proj}/issues/{u_bad}"}),
                        },
                    },
                    {
                        "id": "tc_nonjson",
                        "type": "function",
                        "function": {
                            "name": "plane_request",
                            "arguments": json.dumps({"method": "DELETE", "path": f"projects/{u_proj}/issues/{u_raw}"}),
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "tc_bash", "content": "README.md"},
            {"role": "tool", "tool_call_id": "tc_i1", "content": json.dumps({"id": u_iss1, "project": u_proj})},
            {"role": "tool", "tool_call_id": "tc_i2", "content": json.dumps([{"id": u_iss1}, {"id": u_iss2}])},
            {"role": "tool", "tool_call_id": "tc_err", "content": json.dumps({"error": f"Invalid pk {u_bad}"})},
            {"role": "tool", "tool_call_id": "tc_nonjson", "content": f"HTTP 502 error ref={u_raw}"},
        ]

        turns = [
            {"turn_idx": 1, "raw_body": json.dumps({"messages": base_msgs})},
            {"turn_idx": 2, "raw_body": json.dumps({"messages": turn2_msgs})},
            {"turn_idx": 3, "raw_body": "not-valid-json"},
        ]
        oracle = extract_plane_tool_oracle(turns)
        # Call 0 (POST projects/) appears in both turn 1 and turn 2 -> deduplicated to 1!
        self.assertEqual(len(oracle), 5)
        self.assertEqual([c["call_index"] for c in oracle], [0, 1, 2, 3, 4])

        # Call 0: nested dict + list paths, dedup recorded_uuids
        c0 = oracle[0]
        self.assertEqual(c0["method"], "POST")
        self.assertEqual(c0["path"], "projects/")
        self.assertTrue(c0["response_is_json"])
        self.assertFalse(c0["response_is_error"])
        self.assertEqual(c0["recorded_uuids"], [u_proj, u_user])
        self.assertEqual(
            c0["uuid_paths"],
            [
                {"path": "id", "uuid": u_proj},
                {"path": "meta.created_by", "uuid": u_user},
                {"path": "members[0]", "uuid": u_user},
            ],
        )

        # Call 2: top-level list JSON response
        c2 = oracle[2]
        self.assertEqual(c2["method"], "GET")
        self.assertEqual(
            c2["uuid_paths"],
            [{"path": "[0].id", "uuid": u_iss1}, {"path": "[1].id", "uuid": u_iss2}],
        )
        self.assertEqual(c2["recorded_uuids"], [u_iss1, u_iss2])

        # Call 3: JSON error response
        c3 = oracle[3]
        self.assertTrue(c3["response_is_json"])
        self.assertTrue(c3["response_is_error"])
        self.assertEqual(c3["recorded_uuids"], [u_bad])

        # Call 4: non-JSON response handled gracefully
        c4 = oracle[4]
        self.assertFalse(c4["response_is_json"])
        self.assertTrue(c4["response_is_error"])
        self.assertEqual(c4["uuid_paths"], [{"path": "$raw", "uuid": u_raw}])
        self.assertEqual(c4["recorded_uuids"], [u_raw])


class TestGatewayServerLiveToolReplayIntegration(unittest.TestCase):
    def _build_spy_upstream(self, *, xml_tool_reply: bool = False) -> tuple[FastAPI, list[dict[str, Any]]]:
        captured: list[dict[str, Any]] = []
        up = FastAPI()

        @up.get("/health")
        async def health() -> dict[str, Any]:
            return {"ok": True}

        @up.post(ROUTE_CHAT_COMPLETIONS)
        async def chat(request: Request) -> Any:
            raw_xrid_headers = [
                v.decode("latin1")
                for k, v in request.scope.get("headers", [])
                if k.lower() == b"x-request-id"
            ]
            body = await request.json()
            captured.append(
                {
                    "x_request_id_headers": raw_xrid_headers,
                    "x_task_id": request.headers.get(HDR_TASK_ID),
                    "stream": body.get("stream") is True,
                }
            )
            xrid = raw_xrid_headers[0] if raw_xrid_headers else "upstream-default"
            upstream_id = f"cmpl-raw-{xrid}"

            if body.get("stream") is True:
                async def _gen() -> AsyncIterator[bytes]:
                    if xml_tool_reply:
                        pieces = [
                            "<think>plan</think>",
                            "<tool_call><function=get_weather><parameter=city>NYC</parameter></function></tool_call>",
                        ]
                    else:
                        pieces = ["Hello ", "replay!"]
                    for piece in pieces:
                        chunk = {
                            "id": upstream_id,
                            "object": "chat.completion.chunk",
                            "created": 1,
                            "model": DEFAULT_MODEL_ID,
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                    fin = {
                        "id": upstream_id,
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": DEFAULT_MODEL_ID,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
                    }
                    yield f"data: {json.dumps(fin)}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"

                return StreamingResponse(_gen(), media_type="text/event-stream")

            content_str = (
                "<think>thinking</think><tool_call><function=get_weather><parameter=city>NYC</parameter></function></tool_call>"
                if xml_tool_reply
                else "Hello replay!"
            )
            return JSONResponse(
                {
                    "id": upstream_id,
                    "object": "chat.completion",
                    "created": 1,
                    "model": DEFAULT_MODEL_ID,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content_str},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
                }
            )

        return up, captured

    def test_enable_parser_norm_flags_across_replay_modes_and_engines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            # 1) Simulated replay (BENCH_LIVE_TOOL_REPLAY unset) + MOE_PROBE_MODE=replay_moe on sglang -> DISABLED
            with mock.patch.dict(os.environ, {"MOE_PROBE_MODE": "replay_moe"}, clear=False):
                os.environ.pop("BENCH_LIVE_TOOL_REPLAY", None)
                os.environ.pop("BENCH_GATEWAY_REPLAY_MAP", None)
                app_sim = create_gateway_app(
                    vllm_base_url="http://127.0.0.1:59999",
                    run_dir=rdir / "sim",
                    engine_name="sglang",
                    emit_engine_http_trace=True,
                )
                self.assertFalse(app_sim.state.enable_parser_norm)

            # 2) Live-tool replay (BENCH_LIVE_TOOL_REPLAY=1) + MOE_PROBE_MODE=replay_moe on sglang -> ENABLED!
            with mock.patch.dict(
                os.environ,
                {"MOE_PROBE_MODE": "replay_moe", "BENCH_LIVE_TOOL_REPLAY": "1"},
                clear=False,
            ):
                os.environ.pop("BENCH_GATEWAY_REPLAY_MAP", None)
                app_live_sg = create_gateway_app(
                    vllm_base_url="http://127.0.0.1:59999",
                    run_dir=rdir / "live_sg",
                    engine_name="sglang",
                    emit_engine_http_trace=True,
                )
                self.assertTrue(app_live_sg.state.enable_parser_norm)

                # 3) On vllm, enable_parser_norm stays False (vLLM parses natively)
                app_live_vllm = create_gateway_app(
                    vllm_base_url="http://127.0.0.1:59999",
                    run_dir=rdir / "live_vllm",
                    engine_name="vllm",
                    emit_engine_http_trace=False,
                )
                self.assertFalse(app_live_vllm.state.enable_parser_norm)

    def test_gateway_rewrites_xrid_parses_xml_tools_and_dumps_stats_sglang_and_vllm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            m0 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Weather in NYC?"}]
            m1 = m0 + [{"role": "assistant", "content": "checking"}, {"role": "user", "content": "stream it"}]
            router_map_path = root / "gateway_replay_router.json"
            router_map_path.write_text(
                json.dumps(
                    {
                        "schema_version": ROUTER_SCHEMA_VERSION,
                        "tasks": {
                            "seq_0001": {
                                "turns": [
                                    _make_turn_entry(0, "seq_0001", "orig_t1", "agent", m0, temperature=0.0),
                                    _make_turn_entry(1, "seq_0001", "orig_t2", "agent", m1, temperature=0.0),
                                ]
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            # Part A: non-vLLM (sglang) with BENCH_LIVE_TOOL_REPLAY=1 & MOE_PROBE_MODE=replay_moe
            up_sg, cap_sg = self._build_spy_upstream(xml_tool_reply=True)
            up_sg_srv = UvicornThreadServer(up_sg).start("/health")
            self.addCleanup(up_sg_srv.stop)

            run_sg = root / "run_sglang"
            env_sg = {
                "MOE_PROBE_MODE": "replay_moe",
                "BENCH_LIVE_TOOL_REPLAY": "1",
                "BENCH_GATEWAY_REPLAY_MAP": str(router_map_path),
            }
            with mock.patch.dict(os.environ, env_sg, clear=False):
                os.environ.pop("BENCH_GATEWAY_REPLAY_STATS_OUT", None)
                gw_sg_app = create_gateway_app(
                    vllm_base_url=up_sg_srv.base_url,
                    run_dir=run_sg,
                    engine_name="sglang",
                    emit_engine_http_trace=True,
                )
            gw_sg_srv = UvicornThreadServer(gw_sg_app).start("/gateway/health")
            self.addCleanup(gw_sg_srv.stop)

            tools_schema = [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    },
                }
            ]
            with httpx.Client(base_url=gw_sg_srv.base_url, trust_env=False, timeout=20.0) as client:
                r_start = client.post(
                    ROUTE_TASK_START,
                    json={"run_task_id": "seq_0001", "priority": "urgent", "submitted_ns": 1000},
                )
                self.assertEqual(r_start.status_code, 200)

                # Turn 1 (non-stream): plugin sends its own X-Request-Id, must be replaced (not duplicated!)
                r1 = client.post(
                    ROUTE_CHAT_COMPLETIONS,
                    headers={
                        HDR_TASK_ID: "seq_0001",
                        HDR_TASK_PRIORITY: "urgent",
                        HDR_TASK_ROLE: "agent",
                        "X-Request-Id": "plugin-ephemeral-1",
                    },
                    json={"model": DEFAULT_MODEL_ID, "messages": m0, "temperature": 0.0, "tools": tools_schema},
                )
                self.assertEqual(r1.status_code, 200)
                j1 = r1.json()
                self.assertEqual(j1["id"], "chatcmpl-seq_0001__orig_t1")
                # XML <tool_call> MUST be parsed into OpenAI tool_calls because enable_parser_norm=True!
                msg1 = j1["choices"][0]["message"]
                self.assertEqual(j1["choices"][0]["finish_reason"], "tool_calls")
                self.assertEqual(len(msg1["tool_calls"]), 1)
                self.assertEqual(msg1["tool_calls"][0]["function"]["name"], "get_weather")
                self.assertEqual(json.loads(msg1["tool_calls"][0]["function"]["arguments"]), {"city": "NYC"})

                # Turn 2 (SSE stream): verify canonical ID rewritten on every SSE chunk + XML tool_call parsed
                r2 = client.post(
                    ROUTE_CHAT_COMPLETIONS,
                    headers={
                        HDR_TASK_ID: "seq_0001",
                        HDR_TASK_PRIORITY: "urgent",
                        HDR_TASK_ROLE: "agent",
                        "x-request-id": "plugin-ephemeral-2",
                    },
                    json={
                        "model": DEFAULT_MODEL_ID,
                        "messages": m1,
                        "temperature": 0.0,
                        "stream": True,
                        "tools": tools_schema,
                    },
                )
                self.assertEqual(r2.status_code, 200)
                sse_objs = []
                for line in r2.text.splitlines():
                    if line.startswith("data: "):
                        d = line[6:].strip()
                        if d and d != "[DONE]":
                            sse_objs.append(json.loads(d))
                self.assertTrue(sse_objs)
                self.assertTrue(all(o["id"] == "chatcmpl-seq_0001__orig_t2" for o in sse_objs))
                self.assertTrue(
                    any(
                        (ch.get("delta") or {}).get("tool_calls")
                        for o in sse_objs
                        for ch in (o.get("choices") or [])
                    )
                )

                # GET /v1/replay/stats returns live counts
                st_resp = client.get("/v1/replay/stats")
                self.assertEqual(st_resp.status_code, 200)
                st_json = st_resp.json()
                self.assertEqual(st_json["total_matched_turns"], 2)
                self.assertEqual(st_json["strategy_counts"]["exact_hash_temp"], 2)

                # /v1/tasks/end flushes gateway-replay-router-stats.json immediately!
                r_end = client.post(
                    ROUTE_TASK_END,
                    json={"run_task_id": "seq_0001", "finished_ns": 2000, "status": "completed"},
                )
                self.assertEqual(r_end.status_code, 200)

            # Verify upstream saw EXACTLY 1 X-Request-Id header per request (no duplicates!)
            self.assertEqual(cap_sg[0]["x_request_id_headers"], ["seq_0001__orig_t1"])
            self.assertEqual(cap_sg[1]["x_request_id_headers"], ["seq_0001__orig_t2"])

            # Verify gateway-requests.jsonl AND http-requests.jsonl carry exact canonical_rid
            gw_recs = [
                json.loads(ln)
                for ln in (run_sg / FILE_GATEWAY_REQUESTS_JSONL).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            http_recs = [
                json.loads(ln)
                for ln in (run_sg / FILE_VLLM_HTTP_JSONL).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(
                [r["request_id"] for r in gw_recs],
                ["chatcmpl-seq_0001__orig_t1", "chatcmpl-seq_0001__orig_t2"],
            )
            self.assertEqual(
                [r["request_id"] for r in http_recs],
                ["chatcmpl-seq_0001__orig_t1", "chatcmpl-seq_0001__orig_t2"],
            )

            # Verify stats file was dumped atomically on /v1/tasks/end and privacy-clean
            stats_file = run_sg / "gateway-replay-router-stats.json"
            self.assertTrue(stats_file.is_file())
            dumped_stats = json.loads(stats_file.read_text(encoding="utf-8"))
            self.assertEqual(dumped_stats["total_matched_turns"], 2)
            self.assertEqual(_find_forbidden_keys_recursive(dumped_stats), [])

            # Part B: vLLM engine (emit_engine_http_trace=False) + custom BENCH_GATEWAY_REPLAY_STATS_OUT
            up_vllm, cap_vllm = self._build_spy_upstream(xml_tool_reply=False)
            up_vllm_srv = UvicornThreadServer(up_vllm).start("/health")
            self.addCleanup(up_vllm_srv.stop)

            run_vllm = root / "run_vllm"
            custom_stats_out = root / "custom_stats" / "router_stats.json"
            env_vllm = {
                "MOE_PROBE_MODE": "replay_moe",
                "BENCH_LIVE_TOOL_REPLAY": "1",
                "BENCH_GATEWAY_REPLAY_MAP": str(router_map_path),
                "BENCH_GATEWAY_REPLAY_STATS_OUT": str(custom_stats_out),
            }
            with mock.patch.dict(os.environ, env_vllm, clear=False):
                gw_vllm_app = create_gateway_app(
                    vllm_base_url=up_vllm_srv.base_url,
                    run_dir=run_vllm,
                    engine_name="vllm",
                    emit_engine_http_trace=False,
                )
            gw_vllm_srv = UvicornThreadServer(gw_vllm_app).start("/gateway/health")

            with httpx.Client(base_url=gw_vllm_srv.base_url, trust_env=False, timeout=20.0) as client:
                rv = client.post(
                    ROUTE_CHAT_COMPLETIONS,
                    headers={
                        HDR_TASK_ID: "seq_0001",
                        HDR_TASK_ROLE: "agent",
                        "X-Request-Id": "client-vllm-1",
                    },
                    json={"model": DEFAULT_MODEL_ID, "messages": m0, "temperature": 0.0},
                )
                self.assertEqual(rv.status_code, 200)
                self.assertEqual(rv.json()["id"], "chatcmpl-seq_0001__orig_t1")

            # Stop gateway cleanly to verify lifespan shutdown dumps stats even without /v1/tasks/end
            gw_vllm_srv.stop()
            self.assertEqual(cap_vllm[0]["x_request_id_headers"], ["seq_0001__orig_t1"])
            self.assertTrue(custom_stats_out.is_file())
            vllm_stats = json.loads(custom_stats_out.read_text(encoding="utf-8"))
            self.assertEqual(vllm_stats["total_matched_turns"], 1)
            self.assertEqual(vllm_stats["total_unconsumed_turns"], 1)

            # Part C: Inactive router -> GET /v1/replay/stats returns {}
            with mock.patch.dict(os.environ, {"MOE_PROBE_MODE": "off"}, clear=False):
                os.environ.pop("BENCH_LIVE_TOOL_REPLAY", None)
                os.environ.pop("BENCH_GATEWAY_REPLAY_MAP", None)
                os.environ.pop("BENCH_GATEWAY_REPLAY_STATS_OUT", None)
                gw_off_app = create_gateway_app(
                    vllm_base_url=up_vllm_srv.base_url,
                    run_dir=root / "run_off",
                    engine_name="vllm",
                )
            gw_off_srv = UvicornThreadServer(gw_off_app).start("/gateway/health")
            self.addCleanup(gw_off_srv.stop)
            with httpx.Client(base_url=gw_off_srv.base_url, trust_env=False, timeout=10.0) as client:
                self.assertEqual(client.get("/v1/replay/stats").json(), {})


class TestTrajectoryUnpackRouterAndPrivacy(unittest.TestCase):
    def test_unpack_emits_privacy_clean_router_json_and_tac_plane_oracle(self) -> None:
        secret_case_id = "SECRET_TAC_CASE_9911"
        secret_solo_s = 42.12345
        u_proj = "303ba1de-fedd-4500-b54f-359f80233a4b"

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            export_root = root / "export"
            dump_dir = root / "worker_dump"
            bundle_dir = root / "bundle"
            dump_dir.mkdir(parents=True, exist_ok=True)

            req_id = "chatcmpl-tac-turn-1"
            prompt_ids = [10] * 32
            output_ids = [20] * 8
            t_len = len(prompt_ids) + len(output_ids)
            raw_moe = np.zeros((t_len, 40, 8), dtype=np.uint8)
            np.save(dump_dir / "record_arena_u8.npy", raw_moe)

            with (dump_dir / "recorded_XY.pkl").open("wb") as pf:
                pickle.dump({"X": {req_id: prompt_ids}, "Y": {req_id: output_ids}}, pf)
            with (dump_dir / "record_steps_meta.pkl").open("wb") as mf:
                pickle.dump(
                    {
                        "num_layers": 40,
                        "top_k": 8,
                        "num_experts": 256,
                        "steps": [([(req_id, 0, t_len, 0, t_len)], 0, t_len)],
                    },
                    mf,
                )

            tac_msgs = [
                {"role": "system", "content": "TAC workspace agent"},
                {"role": "user", "content": "Create a Plane project"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "tc_1",
                            "type": "function",
                            "function": {
                                "name": "plane_request",
                                "arguments": json.dumps(
                                    {"method": "POST", "path": "projects/", "body": {"name": "Alpha"}}
                                ),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "tc_1",
                    "content": json.dumps({"id": u_proj, "name": "Alpha"}),
                },
            ]
            gw_slice = [
                {
                    "request_id": req_id,
                    "role": "agent",
                    "http_status": 200,
                    "start_ns": 1000,
                    "end_ns": 5000,
                }
            ]
            http_slice = [
                {
                    "request_id": req_id,
                    "x_request_id": "tac-turn-1",
                    "http_status": 200,
                    "order": 1,
                    "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(output_ids)},
                    "raw_body": json.dumps(
                        {"model": DEFAULT_MODEL_ID, "messages": tac_msgs, "temperature": 0.0}
                    ),
                }
            ]

            from bench.replay.roster_646 import task_slug

            slug = task_slug("tac", secret_case_id)
            pkg = package_and_save_task_trajectory(
                slug=slug,
                roster_item={"benchmark": "tac", "case_id": secret_case_id, "pool_role": "test"},
                ores_dict={
                    "status": "completed",
                    "online_start_ns": 400,
                    "agent_start_ns": 500,
                    "agent_end_ns": 6000,
                    "online_end_ns": 6100,
                    "requests": gw_slice,
                },
                gres_dict={"passed": True, "score": 1.0},
                summary_rec={
                    "benchmark": "tac",
                    "case_id": secret_case_id,
                    "online_status": "completed",
                    "trace_audit": {"audit_passed": True},
                    "audit_passed": True,
                    "passed": True,
                    "solo_agent_s": secret_solo_s,
                },
                gw_slice=gw_slice,
                http_turns_slice=http_slice,
                worker_dump_dir=dump_dir,
                export_root=export_root,
            )
            self.assertTrue(pkg["replay_eligible"])

            plan = unpack_trajectories_to_replay_bundle(
                export_root,
                [("run_tac_01", "tac", secret_case_id, "urgent")],
                bundle_dir,
                include_moe=True,
            )
            self.assertIn("run_tac_01", plan)

            # Check gateway_replay_router.json schema & strict privacy boundary
            router_path = bundle_dir / "gateway_replay_router.json"
            self.assertTrue(router_path.is_file())
            raw_router_txt = router_path.read_text(encoding="utf-8")
            self.assertNotIn("case_id", raw_router_txt)
            self.assertNotIn("solo_agent_s", raw_router_txt)
            self.assertNotIn(secret_case_id, raw_router_txt)
            self.assertNotIn(str(secret_solo_s), raw_router_txt)

            router_doc = json.loads(raw_router_txt)
            self.assertEqual(router_doc["schema_version"], ROUTER_SCHEMA_VERSION)
            self.assertEqual(_find_forbidden_keys_recursive(router_doc), [])
            t0 = router_doc["tasks"]["run_tac_01"]["turns"][0]
            for required_key in (
                "idx",
                "turn_idx",
                "x_request_id",
                "canonical_rid",
                "role",
                "pred_indices",
                "temperature",
                "messages_sha256",
                "system_sha256",
                "num_messages",
                "prompt_tokens",
                "completion_tokens",
            ):
                self.assertIn(required_key, t0)
            self.assertEqual(t0["x_request_id"], "run_tac_01__tac-turn-1")
            self.assertEqual(t0["canonical_rid"], "chatcmpl-run_tac_01__tac-turn-1")
            self.assertEqual(t0["num_messages"], 4)

            # Round-trip load via GatewayReplayRouter.from_json_file
            router = GatewayReplayRouter.from_json_file(router_path)
            matched = router.resolve_turn("run_tac_01", "agent", {"messages": tac_msgs, "temperature": 0.0})
            self.assertIsNotNone(matched)
            self.assertEqual(matched["canonical_rid"], "chatcmpl-run_tac_01__tac-turn-1")

            # Check tac_plane_uuid_oracles/<run_task_id>.json
            oracle_path = bundle_dir / "tac_plane_uuid_oracles" / "run_tac_01.json"
            self.assertTrue(oracle_path.is_file())
            oracle_doc = json.loads(oracle_path.read_text(encoding="utf-8"))
            self.assertEqual(oracle_doc["schema_version"], TAC_PLANE_ORACLE_SCHEMA_VERSION)
            self.assertEqual(oracle_doc["run_task_id"], "run_tac_01")
            self.assertEqual(oracle_doc["num_plane_calls"], 1)
            self.assertEqual(oracle_doc["plane_calls"][0]["recorded_uuids"], [u_proj])
            self.assertEqual(oracle_doc["plane_calls"][0]["recorded_response_json"]["id"], u_proj)
            self.assertEqual(_find_forbidden_keys_recursive(oracle_doc), [])

    @unittest.skipUnless(QWEN36_FROZEN_TRAJ_ROOT.is_dir(), "Frozen Qwen3.6 corpus not mounted")
    def test_unpack_real_frozen_tac_plane_and_hotpotqa_and_tau(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td) / "real_bundle"
            assignments = [
                ("seq_tac_plane", "tac", "pm-assign-issues", "urgent"),
                ("seq_tac_npc", "tac", "admin-ask-for-meeting-feedback", "normal"),
                ("seq_hp", "hotpotqa", "5a713ea95542994082a3e6e4", "urgent"),
            ]
            plan = unpack_trajectories_to_replay_bundle(
                QWEN36_FROZEN_TRAJ_ROOT,
                assignments,
                bundle_dir,
                include_moe=False,
            )
            self.assertEqual(set(plan.keys()), {"seq_tac_plane", "seq_tac_npc", "seq_hp"})

            router_path = bundle_dir / "gateway_replay_router.json"
            raw_txt = router_path.read_text(encoding="utf-8")
            self.assertNotIn("case_id", raw_txt)
            self.assertNotIn("solo_agent_s", raw_txt)
            self.assertNotIn("pm-assign-issues", raw_txt)

            # Plane oracle emitted ONLY for seq_tac_plane (not for seq_tac_npc or seq_hp!)
            oracle_file = bundle_dir / "tac_plane_uuid_oracles" / "seq_tac_plane.json"
            self.assertTrue(oracle_file.is_file())
            self.assertFalse((bundle_dir / "tac_plane_uuid_oracles" / "seq_tac_npc.json").exists())
            self.assertFalse((bundle_dir / "tac_plane_uuid_oracles" / "seq_hp.json").exists())

            oracle = json.loads(oracle_file.read_text(encoding="utf-8"))
            self.assertGreaterEqual(oracle["num_plane_calls"], 5)
            post_proj_calls = [
                c for c in oracle["plane_calls"] if c["method"] == "POST" and c["path"].startswith("projects")
            ]
            self.assertTrue(post_proj_calls)
            self.assertTrue(post_proj_calls[0]["recorded_uuids"])

            # End-to-end interop check with TAC worker PlaneReplayUuidRewriter
            import importlib.util
            import sys

            worker_bundle_dir = str(Path(__file__).resolve().parents[1] / "external_glue" / "tac" / "worker_bundle")
            added_path = worker_bundle_dir not in sys.path
            if added_path:
                sys.path.insert(0, worker_bundle_dir)
            try:
                spec = importlib.util.spec_from_file_location(
                    "_test_plane_tools_interop",
                    Path(worker_bundle_dir) / "plane_tools.py",
                )
                assert spec is not None and spec.loader is not None
                pt_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(pt_mod)
                PlaneReplayUuidRewriter = pt_mod.PlaneReplayUuidRewriter
            finally:
                if added_path and worker_bundle_dir in sys.path:
                    sys.path.remove(worker_bundle_dir)

            rewriter = PlaneReplayUuidRewriter(oracle_file)
            rec_proj_id = post_proj_calls[0]["recorded_response_json"]["id"]
            live_proj_id = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
            # Observe prior GET calls if any, then simulate live POST projects/ returning a fresh UUID
            for c in oracle["plane_calls"]:
                if c["method"] == "POST" and c["path"] == "projects/":
                    learned = rewriter.observe_response(
                        "POST",
                        "projects/",
                        201,
                        {"id": live_proj_id, "name": "Backend Development", "identifier": "BACKEND"},
                    )
                    self.assertEqual(learned.get(rec_proj_id.lower()), live_proj_id)
                    break
                elif not c["response_is_error"]:
                    rewriter.observe_response(c["method"], c["path"], 200, c["recorded_response_json"])
            rewritten_path, _, _ = rewriter.rewrite_request("POST", f"projects/{rec_proj_id}/issues/")
            self.assertEqual(rewritten_path, f"projects/{live_proj_id}/issues/")

            # Verify every recorded turn in the real unpacked bundle matches itself with 100% exact_match_rate
            router = GatewayReplayRouter.from_json_file(router_path)
            for run_task_id in ("seq_tac_plane", "seq_tac_npc", "seq_hp"):
                for turn in plan[run_task_id]["turns"]:
                    body = json.loads(turn["raw_body"])
                    matched = router.resolve_turn(run_task_id, turn["role"], body)
                    self.assertIsNotNone(matched)
                    self.assertEqual(matched["canonical_rid"], turn["request_id"])
            stats = router.get_stats()
            self.assertEqual(stats["total_unconsumed_turns"], 0)
            self.assertEqual(stats["total_unmatched_extra_turns"], 0)
            self.assertEqual(stats["exact_match_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
