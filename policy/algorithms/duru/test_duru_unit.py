#!/usr/bin/env python3
"""Rigorous Mathematical & Adversarial Unit Test Suite for Duru (`arXiv:2611.23558`).

Verifies EVERY invariant before touching any GPU:
  1. `StandaloneLatencyModel`: strict missing-LUT failure, 2D bilinear Prefill monotonicity,
     1D Decode integration, and 5-iteration lookahead (`§3` & `§5.3`).
  2. `OnlineFairnessTracker`:
     - Exact PS virtual-time conservation (`sum_r E_r == elapsed_s`);
     - Strict tool-execution gap pausing (`k_r == 0` -> `E_r` freezes completely);
     - Multi-branch LATS aggregation (`k_r = 3` branches accrue `1 / N`, NEVER `3 / N`!);
     - Cross-process `DuruSharedStateTable` `mmap` `float64` consistency.
  3. `DuruPolicy` (`Algorithm 1 AdmitCandidates`):
     - Working-set budget gating `W_1 + w_a <= B_1`;
     - Backfill (smaller fitting agent bypasses deferred giant agent with `U_bar < alpha`);
     - Starvation-aware Admission Exception (`U_bar >= alpha = 1.0` force-admits over budget);
     - Over-budget tool-phase pausing (`smallest-w_a` tool-waiting agent paused first until `W_1 <= B_1`).
  4. `vllm_shim` (`Algorithm 1 ScheduleWaiting`):
     - Exact `float64` live `U_bar(t)` heap reordering with ZERO `[1000, 1001]` bucket inversion;
     - Non-preemptive KV-capacity Backfill (`held_waiting` skips oversized head request & restores in `finally:`);
     - Atomic `duru-runtime-proof.json` telemetry output.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import heapq
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from typing import Any

POLICY_ROOT = Path(__file__).resolve().parents[2]
if str(POLICY_ROOT) not in sys.path:
    sys.path.insert(0, str(POLICY_ROOT))

# Minimal `bench.contracts` stub for standalone offline testing on Windows/Linux without L1 repo in path
if "bench.contracts" not in sys.modules:
    import types

    bench_mod = types.ModuleType("bench")
    contracts_mod = types.ModuleType("bench.contracts")

    @dataclass
    class TaskContext:
        run_task_id: str
        priority: str = "normal"
        submitted_ns: int = 0
        gateway_registered_ns: int = 0
        deadline_s: float | None = None
        benchmark: str | None = None
        turn_count: int = 0
        in_flight_requests: int = 0
        last_prompt_tokens: int = 0
        total_prompt_tokens: int = 0
        total_completion_tokens: int = 0
        last_response_end_ns: int | None = None
        state: str = "ARRIVED"
        extra: dict[str, Any] = field(default_factory=dict)

    @dataclass
    class GatewayRequestRecord:
        run_task_id: str
        priority: str
        role: str
        turn_index: int
        request_id: str | None
        streamed: bool
        http_status: int
        gateway_arrival_ns: int
        gateway_forward_ns: int
        gateway_first_byte_ns: int | None
        gateway_end_ns: int
        gateway_hold_ms: float
        prompt_tokens: int | None
        completion_tokens: int | None
        error: str | None = None

    class SchedulerPolicy:
        pass

    contracts_mod.TaskContext = TaskContext  # type: ignore[attr-defined]
    contracts_mod.GatewayRequestRecord = GatewayRequestRecord  # type: ignore[attr-defined]
    contracts_mod.SchedulerPolicy = SchedulerPolicy  # type: ignore[attr-defined]
    sys.modules["bench"] = bench_mod
    sys.modules["bench.contracts"] = contracts_mod

from bench.contracts import GatewayRequestRecord, TaskContext  # noqa: E402
from algorithms.duru.fairness_tracker import (  # noqa: E402
    DuruSharedStateTable,
    OnlineFairnessTracker,
    StandaloneLatencyModel,
    encode_u_bar_to_vllm_priority,
)
from algorithms.duru.policy import DuruPolicy  # noqa: E402
import algorithms.duru.vllm_shim.sitecustomize as vllm_shim  # noqa: E402


class TestDuruMathematicsAndRuntime(unittest.TestCase):
    def test_strict_lut_missing_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            StandaloneLatencyModel.from_json_path("/nonexistent/lut_file_12345.json", allow_fallback=False)

    def test_lut_interpolation_and_5iter_lookahead(self) -> None:
        lut = StandaloneLatencyModel(StandaloneLatencyModel.default_analytical_a800_qwen36_lut())
        pf_short = lut.estimate_prefill_s(512, 0)
        pf_long = lut.estimate_prefill_s(16384, 0)
        self.assertGreater(pf_long, pf_short * 5.0)

        la_short = lut.estimate_lookahead5_work_s(600, 0)
        la_30k = lut.estimate_lookahead5_work_s(30000, 0)
        # 30K prompt requires chunked prefill iterations, so its 5-iter lookahead is much larger
        self.assertGreater(la_30k, la_short * 5.0)

    def test_ps_entitlement_conservation_tool_gap_and_branches(self) -> None:
        lut = StandaloneLatencyModel(StandaloneLatencyModel.default_analytical_a800_qwen36_lut())
        with tempfile.TemporaryDirectory() as td:
            shm_p = Path(td) / "duru.bin"
            shm_w = DuruSharedStateTable(shm_p, create=True)
            shm_r = DuruSharedStateTable(shm_p, create=False)
            try:
                t0 = 1_000_000_000_000
                trk = OnlineFairnessTracker(lut, shm_table=shm_w, start_mono_ns=t0)

                # t=0s: Agent A (single request) and Agent B (3 parallel LATS branches!) arrive
                st_a = trk.on_request_arrive("agent_A", est_prompt_tokens=1000, cache_resident=False, now_ns=t0)
                st_b = trk.on_request_arrive("agent_B", est_prompt_tokens=1000, cache_resident=False, now_ns=t0)
                trk.on_request_arrive("agent_B", est_prompt_tokens=1000, cache_resident=True, now_ns=t0)
                trk.on_request_arrive("agent_B", est_prompt_tokens=1000, cache_resident=True, now_ns=t0)
                self.assertEqual(trk.active_root_count, 2)  # 2 root agents, NOT 4!

                # Advance 4.0s: both root agents must get exact 2.0s PS entitlement (conservation: 2 + 2 = 4s)
                t1 = t0 + 4_000_000_000
                trk.advance_clock(t1)
                self.assertAlmostEqual(trk.current_entitlement_s(st_a), 2.0, places=6)
                self.assertAlmostEqual(trk.current_entitlement_s(st_b), 2.0, places=6)

                # Verify cross-process mmap reader gives exact float64 U_bar at t1 + 2.0s (no gateway write needed!)
                u_a_gw_t2 = (2.0 + 1.0) / st_a.lookahead5_work_s
                u_a_shm_t2 = shm_r.read_live_u_bar(st_a.slot_id, (t1 + 2_000_000_000) / 1e9)
                self.assertIsNotNone(u_a_shm_t2)
                self.assertAlmostEqual(float(u_a_shm_t2 or 0.0), u_a_gw_t2, places=5)

                # Complete Agent A's turn at t1 -> Agent A enters TOOL_WAITING gap (k_A = 0)
                trk.on_request_complete(
                    "agent_A",
                    prompt_tokens=1000,
                    completion_tokens=100,
                    was_cache_resident=False,
                    now_ns=t1,
                )
                self.assertEqual(trk.active_root_count, 1)  # Only Agent B active now

                # Advance 6.0s while Agent A runs Docker tool: Agent A accrues ZERO entitlement; Agent B gets full 6.0s!
                t2 = t1 + 6_000_000_000
                trk.advance_clock(t2)
                self.assertAlmostEqual(trk.current_entitlement_s(st_a), 2.0, places=6)
                self.assertAlmostEqual(trk.current_entitlement_s(st_b), 8.0, places=6)
            finally:
                shm_r.close()
                shm_w.close()

    def test_gateway_backfill_exception_and_smallest_wa_pause(self) -> None:
        async def _run() -> None:
            pol = DuruPolicy(
                mode="duru_full",
                alpha=1.0,
                kv_total_tokens_est=10000.0,
                working_set_budget_ratio=1.0,  # Budget B_1 = 10,000 tokens
                tick_ms=10.0,
                allow_uncalibrated_lut=True,
            )
            # Force exact deterministic token counts for 4 synthetic agents
            tok_map = {"A_tool_small": 3000, "B_tool_large": 6000, "C_huge_wait": 5000, "D_tiny_backfill": 800}
            pol.tok_counter.count_tokens = lambda p: tok_map[p["tag"]]  # type: ignore[method-assign]

            ctx_a = TaskContext("A_tool_small", "normal", 0, 0)
            ctx_b = TaskContext("B_tool_large", "normal", 0, 0)
            ctx_c = TaskContext("C_huge_wait", "normal", 0, 0)
            ctx_d = TaskContext("D_tiny_backfill", "normal", 0, 0)
            for c in (ctx_a, ctx_b, ctx_c, ctx_d):
                await pol.on_task_start(c)

            # 1. Admit A (3000) & B (6000) -> W_1 = 9000 <= 10000, then both finish turn 1 and enter tool phase!
            await pol.before_llm_request(ctx_a, {"tag": "A_tool_small"}, {})
            await pol.before_llm_request(ctx_b, {"tag": "B_tool_large"}, {})
            now = time.monotonic_ns()
            await pol.after_llm_response(
                ctx_a,
                GatewayRequestRecord("A_tool_small", "normal", "user", 1, "r1", True, 200, now, now, now, now, 0.1, 2900, 100),
            )
            await pol.after_llm_response(
                ctx_b,
                GatewayRequestRecord("B_tool_large", "normal", "user", 1, "r2", True, 200, now, now, now, now, 0.1, 5900, 100),
            )
            self.assertEqual(pol.current_working_set_tokens, 9000)

            # 2. Submit C (5000 tokens -> 9000 + 5000 = 14000 > 10000 -> deferred initially)
            task_c = asyncio.create_task(pol.before_llm_request(ctx_c, {"tag": "C_huge_wait"}, {}))
            await asyncio.sleep(0.005)
            self.assertFalse(task_c.done())

            # 3. Submit D (800 tokens -> 9000 + 800 = 9800 <= 10000 -> MUST BACKFILL immediately ahead of C!)
            out_d, _ = await asyncio.wait_for(pol.before_llm_request(ctx_d, {"tag": "D_tiny_backfill"}, {}), timeout=0.05)
            self.assertIn("priority", out_d)
            self.assertEqual(pol.stats["backfill_admissions"], 1)

            # 4. Wait ~0.25s for C's U_bar to exceed alpha = 1.0 -> Admission Exception force-admits C,
            #    and pauses smallest-w_a tool-phase agent (`A_tool_small` 3000 < `B_tool_large` 6000) first!
            out_c, _ = await asyncio.wait_for(task_c, timeout=1.5)
            self.assertIn("priority", out_c)
            self.assertGreaterEqual(pol.stats["exception_force_admissions"], 1)
            self.assertGreaterEqual(pol.stats["tool_phase_pauses"], 1)
            self.assertIn("A_tool_small", pol._paused_agents)

        asyncio.run(_run())

    def test_vllm_kernel_shim_exact_float64_ordering_and_kv_backfill(self) -> None:
        @dataclass
        class DummyReq:
            request_id: str
            priority: int
            num_tokens: int
            num_prompt_tokens: int
            num_computed_tokens: int = 0
            arrival_time: float = 0.0

            def __lt__(self, other: "DummyReq") -> bool:
                return (self.priority, self.arrival_time) < (other.priority, other.arrival_time)

        class DummyBlockPool:
            def __init__(self, free_blocks: int) -> None:
                self._fb = free_blocks

            def get_num_free_blocks(self) -> int:
                return self._fb

        class DummyKVM:
            def __init__(self, free_blocks: int) -> None:
                self.block_pool = DummyBlockPool(free_blocks)

            def get_num_cached_tokens(self, req: DummyReq) -> int:
                return 0

        class DummyWaitQueue:
            def __init__(self, reqs: list[DummyReq]) -> None:
                self._heap = list(reqs)
                heapq.heapify(self._heap)

        class DummyScheduler:
            def __init__(self, waiting_reqs: list[DummyReq], running_reqs: list[DummyReq], free_blocks: int) -> None:
                self.waiting = DummyWaitQueue(waiting_reqs)
                self.running = running_reqs
                self.kv_cache_manager = DummyKVM(free_blocks)
                self.max_num_running_reqs = 48
                self.max_num_scheduled_tokens = 8192
                self.block_size = 16
                self.popped_ids: list[str] = []

            def schedule(self) -> list[str]:
                # Simulate vanilla vLLM: pop head of heap; if blocks > free, break (HoL blocking!)
                fb = self.kv_cache_manager.block_pool.get_num_free_blocks()
                out = []
                while self.waiting._heap:
                    r = self.waiting._heap[0]
                    need = math.ceil(r.num_tokens / 16)
                    if need > fb:
                        break
                    heapq.heappop(self.waiting._heap)
                    fb -= need
                    out.append(r.request_id)
                self.popped_ids = out
                return out

        with tempfile.TemporaryDirectory() as td:
            shm_p = Path(td) / "duru_k.bin"
            proof_p = Path(td) / "proof.json"
            os.environ["DURU_SHM_PATH"] = str(shm_p)
            os.environ["DURU_RUNTIME_PROOF_PATH"] = str(proof_p)
            os.environ["DURU_WORKER_FCFS_ONLY"] = "0"

            shm_w = DuruSharedStateTable(shm_p, create=True)
            try:
                # Slot 1: U_bar = 1.000, giant request needing 200 blocks (3200 tokens)
                # Slot 2: U_bar = 1.001 (0.1% higher -> tests zero bucket inversion!), medium needing 10 blocks (160 tokens)
                # Slot 3: U_bar = 0.900, small needing 8 blocks (128 tokens)
                shm_w.write_header(vps_s=10.0, last_mono_s=1e12, active_roots=3, max_slot=3)
                shm_w.write_slot(1, banked_e_s=1.000, active_since_vps_s=10.0, denom_w_s=1.0, is_active=True)
                shm_w.write_slot(2, banked_e_s=1.001, active_since_vps_s=10.0, denom_w_s=1.0, is_active=True)
                shm_w.write_slot(3, banked_e_s=0.900, active_since_vps_s=10.0, denom_w_s=1.0, is_active=True)

                r1 = DummyReq("req_giant_u1.000", encode_u_bar_to_vllm_priority(1.000, 1), 3200, 3200, arrival_time=1.0)
                r2 = DummyReq("req_med_u1.001", encode_u_bar_to_vllm_priority(1.001, 2), 160, 160, arrival_time=2.0)
                r3 = DummyReq("req_small_u0.900", encode_u_bar_to_vllm_priority(0.900, 3), 128, 128, arrival_time=3.0)
                run0 = DummyReq("running_0", 100, 512, 512, num_computed_tokens=512)

                vllm_shim.wrap_vllm_scheduler_class(DummyScheduler)
                # Only 25 free blocks! Without Duru backfill, after r2 (10 blocks), r1 (200 blocks) would `break` and block r3!
                sched = DummyScheduler([r1, r2, r3], [run0], free_blocks=25)
                admitted = sched.schedule()

                # Expect r2 (U=1.001 > 1.000!) first, r1 deferred by KV backfill, r3 backfilled second, and r1 still in waiting!
                self.assertEqual(admitted, ["req_med_u1.001", "req_small_u0.900"])
                self.assertEqual([r.request_id for r in sched.waiting._heap], ["req_giant_u1.000"])
                # Original priority (preserving slot_id=1) must be restored intact in `finally:`!
                self.assertEqual(r1.priority % 4096, 1)
                self.assertTrue(proof_p.is_file())
                pf = json.loads(proof_p.read_text(encoding="utf-8"))
                self.assertTrue(pf["hook_active"])
                self.assertEqual(pf["kv_backfill_defer_steps"], 1)
            finally:
                if hasattr(DummyScheduler, "_duru_shm_reader"):
                    DummyScheduler._duru_shm_reader.close()
                shm_w.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
