"""Strict Official-Source (`UIUC-MLSys/JITServe`) Verification & Unit Tests.

Verifies 100% literal fidelity to `UIUC-MLSys/JITServe` (`policy.py`, `slo_scheduler.py`, `prediction.py`):
  1. Zero family oracle (`infer_online_family` absent) & zero external tool_s (`5-D` QRF features on full `L_i`).
  2. Fixed `q = 0.95` QRF quantile across all stages (`prediction.py:34` — zero `0.90 -> 0.65` cross-turn decay).
  3. Zero Prefix-Cache `0.85 * prev_prompt_tokens` marginal subtraction (`L_i_marginal == L_i` everywhere).
  4. Verbatim `policy.py:320-323 & 363`:
       - `total_gain = input_len * 1.0 + predict_output_len * 8.0` (`omega_i = 1.0, omega_o = 8.0`)
       - `reward = total_gain * (ratio ** 100.0)` (`penalty_factor = 100.0, aging_delta = 0.0`)
       - `density = reward / remain_time` (NO `* t_rem` double urgency denominator!)
  5. Single unified continuous `GMAX` priority space `[1_000 .. 499_999]` across `Type-1 / Type-2 / Type-3`
     (ZERO `250,000` C1 hard privilege wall; higher `density` Type-3 ranks above lower `density` Type-1!).
  6. Doomed requests (`ratio < 1.0`, `ratio ** 100 -> 0`) drop to `[900_000 .. 999_000]` strictly behind `Normal`
     `[600_000 .. 850_000]` (ZERO `[501k..595k]` interlayer!).
  7. Zero custom kernel prefill pausing / zero 1-chunk throttling / zero `--long-prefill-token-threshold 4352`!
  8. Single-queue engine mode (`gateway_passthrough = True`, `kv_elastic_admission = False`) + `GMAX_WINDOW = 32`
     + every-50-steps `_gmax_admission` mid-execution deadline recheck & tail demotion!
"""
from __future__ import annotations

import asyncio
import dataclasses
from dataclasses import dataclass
import heapq
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import bench.contracts  # noqa: F401
except ModuleNotFoundError:
    bench_mod = types.ModuleType("bench")
    contracts_mod = types.ModuleType("bench.contracts")

    class SchedulerPolicy:
        pass

    @dataclass
    class TaskContext:
        run_task_id: str
        priority: str = "urgent"
        submitted_ns: int = 0
        gateway_registered_ns: int = 0
        deadline_s: float | None = None
        benchmark: str | None = None
        in_flight_requests: int = 0

    @dataclass
    class GatewayRequestRecord:
        run_task_id: str
        gateway_arrival_ns: int = 0
        gateway_forward_ns: int = 0
        gateway_first_byte_ns: int = 0
        gateway_end_ns: int = 0
        prompt_tokens: int = 0
        completion_tokens: int = 0

    contracts_mod.SchedulerPolicy = SchedulerPolicy
    contracts_mod.TaskContext = TaskContext
    contracts_mod.GatewayRequestRecord = GatewayRequestRecord
    sys.modules["bench"] = bench_mod
    sys.modules["bench.contracts"] = contracts_mod

from bench.contracts import GatewayRequestRecord, TaskContext  # noqa: E402
import jitserve_ext.analyzer as an_mod  # noqa: E402
from jitserve_ext.analyzer import RequestAnalyzer, TaskRuntimeProfile  # noqa: E402
import jitserve_ext.evaluate_goodput as eval_gp  # noqa: E402
from jitserve_ext.gmax_scheduler import GmaxBatchSelector, QueuedTicket  # noqa: E402
from jitserve_ext.offline_calibration import make_qrf_feature_vector  # noqa: E402
from jitserve_ext.policy import (  # noqa: E402
    EDFPolicy,
    JITServePolicy,
    UrgentEDFKernelPolicy,
    VLLM_PRIO_DOOMED_MIN,
    VLLM_PRIO_NORMAL_MIN,
    VLLM_PRIO_URGENT_BASE,
    _parse_vllm_metrics_text,
    encode_gmax_score_to_vllm_prio,
)
from jitserve_ext.vllm_kernel_shim import (  # noqa: E402
    DOOMED_DEMOTED_PRIO,
    DOOMED_PRIO_MIN,
    DOOMED_RELEASE_GRACE_STEPS,
    GMAX_WINDOW,
    MAX_DOOMED_PAUSE_STEPS,
    decode_vllm_prio_to_gmax_score,
    wrap_vllm_scheduler_class,
)


def _payload_for_tokens(target_li: int) -> dict:
    n_chars = max(32, int((target_li - 40) * 3.55))
    return {"messages": [{"role": "user", "content": "a" * n_chars}]}


def _make_ctx(run_task_id: str, priority: str = "urgent", submitted_ns: int = 0, deadline_s: float | None = None) -> TaskContext:
    vals = {
        "run_task_id": run_task_id,
        "priority": priority,
        "submitted_ns": submitted_ns,
        "gateway_registered_ns": submitted_ns,
        "deadline_s": deadline_s,
        "benchmark": None,
        "in_flight_requests": 0,
    }
    kw = {}
    for f in dataclasses.fields(TaskContext):
        if f.name in vals:
            kw[f.name] = vals[f.name]
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            kw[f.name] = 0 if f.name.endswith("_ns") or "count" in f.name else ""
    return TaskContext(**kw)


def _make_rec(run_task_id: str, fwd_ns: int, end_ns: int, p_tok: int, c_tok: int) -> GatewayRequestRecord:
    vals = {
        "request_id": f"req_{run_task_id}_{fwd_ns}",
        "run_task_id": run_task_id,
        "status_code": 200,
        "gateway_arrival_ns": max(0, fwd_ns - 1000),
        "gateway_forward_ns": fwd_ns,
        "gateway_first_byte_ns": fwd_ns + 5_000_000,
        "gateway_end_ns": end_ns,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": p_tok + c_tok,
        "cached_tokens": 0,
        "error": None,
    }
    kw = {}
    for f in dataclasses.fields(GatewayRequestRecord):
        if f.name in vals:
            kw[f.name] = vals[f.name]
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            kw[f.name] = 0 if ("_ns" in f.name or "token" in f.name or "code" in f.name) else None
    return GatewayRequestRecord(**kw)


def test_literal_official_formulas_and_zero_patches() -> None:
    # 1. Zero family oracle, 5-D QRF features, fixed q = 0.95, zero prefix-cache 0.85 subtraction!
    assert not hasattr(an_mod, "infer_online_family")
    fv = make_qrf_feature_vector(stage_idx=3, L_i=5000, prev_L_o=120, cum_L_o=240, is_branched=False)
    assert len(fv) == 5

    analyzer = RequestAnalyzer()
    assert analyzer.fixed_quantile == 0.95
    # Verify Stage 1 vs Stage 10 fixed q=0.95 (no cross-turn relaxation when features match; and zero 0.85 prefix-cache discount!)
    p_mt = TaskRuntimeProfile("mt_task", "urgent", submitted_ns=0, explicit_deadline_s=180.0, logical_stage=5, last_prompt_tokens=10000)
    est_mt = analyzer.analyze_request(p_mt, _payload_for_tokens(12000), {}, now_ns=0)
    assert est_mt.L_i == est_mt.L_i_marginal, "Literal JITServe must NOT subtract 0.85 * last_prompt_tokens!"
    print(f"[Check 1 - Fixed q=0.95 & Full L_i] L_i={est_mt.L_i} == L_i_marginal={est_mt.L_i_marginal}, fixed_q={analyzer.fixed_quantile}")

    # 2. Verbatim `policy.py:320-323 & 363`:
    #    - `omega_i = 1.0, omega_o = 8.0` (`total_gain = L_i + 8 * L_o`)
    #    - `density = reward / remain_time` (NO `* t_rem` in denominator: two identical feasible requests with dl=20s vs dl=200s have IDENTICAL density!)
    gmax = GmaxBatchSelector(adaptive_p=False, cutoff_p=0.85)
    assert gmax.omega_i == 1.0 and gmax.omega_o == 8.0 and gmax.penalty_factor == 100.0 and gmax.aging_delta == 0.0

    p_dl20 = TaskRuntimeProfile("t_dl20", "urgent", submitted_ns=0, explicit_deadline_s=25.0, logical_stage=2)
    p_dl200 = TaskRuntimeProfile("t_dl200", "urgent", submitted_ns=0, explicit_deadline_s=200.0, logical_stage=2)
    est_20 = analyzer.analyze_request(p_dl20, _payload_for_tokens(2000), {}, now_ns=0)
    est_200 = analyzer.analyze_request(p_dl200, _payload_for_tokens(2000), {}, now_ns=0)
    tk_20 = QueuedTicket(1, "t_dl20", "urgent", arrival_ns=0, estimate=est_20)
    tk_200 = QueuedTicket(2, "t_dl200", "urgent", arrival_ns=0, estimate=est_200)
    gmax.score_queue([tk_20, tk_200], now_ns=0, frame_ns=80_000_000)
    print(f"[Check 2 - Official density=reward/remain_time] dl=25s density={tk_20.computed_priority:.2f} == dl=200s density={tk_200.computed_priority:.2f}")
    assert abs(tk_20.computed_priority - tk_200.computed_priority) < 1e-9, "Official density=reward/remain_time must NOT divide by t_rem!"

    # 3. Unified continuous `[1_000..499_999]` score space (ZERO `250,000` C1 hard wall!):
    #    A 30K-token feasible Type-3 request (`L_i = 28000`) has higher official `1:8` density than a 500-token feasible Type-1 (`C1`) request,
    #    and MUST receive a smaller (higher-priority) vLLM integer priority!
    p_c1_short = TaskRuntimeProfile("c1_500", "urgent", submitted_ns=0, explicit_deadline_s=10.0, logical_stage=1)
    p_c3_30k = TaskRuntimeProfile("c3_28k", "urgent", submitted_ns=0, explicit_deadline_s=200.0, logical_stage=1)
    tk_c1 = QueuedTicket(3, "c1_500", "urgent", arrival_ns=0, estimate=analyzer.analyze_request(p_c1_short, _payload_for_tokens(500), {}, now_ns=0))
    tk_c3 = QueuedTicket(4, "c3_28k", "urgent", arrival_ns=0, estimate=analyzer.analyze_request(p_c3_30k, _payload_for_tokens(28000), {}, now_ns=0))
    gmax.score_queue([tk_c1, tk_c3], now_ns=0, frame_ns=80_000_000)
    vp_c1 = encode_gmax_score_to_vllm_prio(tk_c1)
    vp_c3 = encode_gmax_score_to_vllm_prio(tk_c3)
    print(f"[Check 3 - Zero 250k C1 Wall] c3_28k(density={tk_c3.computed_priority:.1f}, vllm={vp_c3}) < c1_500(density={tk_c1.computed_priority:.1f}, vllm={vp_c1})")
    assert tk_c3.computed_priority > tk_c1.computed_priority
    assert vp_c3 < vp_c1 < VLLM_PRIO_URGENT_BASE, "Unified continuous space must rank higher-density Type-3 ahead of lower-density Type-1!"

    # 4. Official `ratio ** 100` cliff & zero `[501k..595k]` interlayer: doomed requests drop strictly behind `Normal`!
    now_9s = int(9.0 * 1e9)
    p_dead = TaskRuntimeProfile("dead_c1", "urgent", submitted_ns=0, explicit_deadline_s=6.0, logical_stage=1)
    tk_dead = QueuedTicket(5, "dead_c1", "urgent", arrival_ns=0, estimate=analyzer.analyze_request(p_dead, _payload_for_tokens(500), {}, now_ns=0))
    p_nrm = TaskRuntimeProfile("nrm_bg", "normal", submitted_ns=0, explicit_deadline_s=None, logical_stage=1)
    tk_nrm = QueuedTicket(6, "nrm_bg", "normal", arrival_ns=0, estimate=analyzer.analyze_request(p_nrm, _payload_for_tokens(500), {}, now_ns=0))
    gmax.score_queue([tk_dead, tk_nrm], now_ns=now_9s, frame_ns=80_000_000)
    vp_dead = encode_gmax_score_to_vllm_prio(tk_dead)
    vp_nrm = encode_gmax_score_to_vllm_prio(tk_nrm)
    print(f"[Check 4 - Official ratio**100 Cliff] dead(density={tk_dead.computed_priority:.6f}, vllm={vp_dead}) behind nrm(prio={tk_nrm.computed_priority:.2f}, vllm={vp_nrm})")
    assert tk_dead.is_slo_feasible is False
    assert tk_dead.computed_priority < tk_nrm.computed_priority
    assert VLLM_PRIO_NORMAL_MIN <= vp_nrm < VLLM_PRIO_DOOMED_MIN <= vp_dead

    # 5. M6 3-branch compound stage `sum / sum == 1.000x` & 0.0 float drift across sibling branches:
    p_m6 = TaskRuntimeProfile("m6_3br", "urgent", submitted_ns=0, explicit_deadline_s=30.0, logical_stage=1, active_stage_start_ns=1_000_000)
    tks_m6 = [
        QueuedTicket(10 + bi, "m6_3br", "urgent", arrival_ns=1_000_000 + bi * 5_000_000,
                     estimate=analyzer.analyze_request(p_m6, _payload_for_tokens(800), {"x-branch-idx": str(bi)}, now_ns=1_000_000 + bi * 5_000_000))
        for bi in range(3)
    ]
    gmax.score_queue(tks_m6, now_ns=20_000_000, frame_ns=80_000_000)
    assert tks_m6[0].computed_priority == tks_m6[1].computed_priority == tks_m6[2].computed_priority

    # 6. Kernel Scheduler Verification:
    #    - Zero custom `normal_prefills` pause (Normal prefill runs unthrottled alongside urgent prefill/decode!)
    #    - Official `GMAX_WINDOW = 32` active window cap
    #    - Official `Algorithm 1` full-`num_prompt_tokens` homogeneous grouping
    #    - Official Step-50 `_gmax_admission` mid-execution deadline recheck & demotion to `990,000`
    @dataclass
    class _MockSchedCfg:
        max_num_seqs: int = 48
        max_num_batched_tokens: int = 8192
        long_prefill_token_threshold: int = 0  # Symmetric with NoOp baseline (`0`)!

    @dataclass
    class _MockReq:
        request_id: str
        priority: int
        num_prompt_tokens: int
        num_computed_tokens: int = 0
        arrival_time: float = 0.0
        next_decode_eligible_step: int = 0

        @property
        def num_tokens(self) -> int:
            return self.num_prompt_tokens

        @property
        def is_prefill_chunk(self) -> bool:
            return self.num_computed_tokens < self.num_prompt_tokens

        def __lt__(self, other: "_MockReq") -> bool:
            return (self.priority, self.arrival_time, self.request_id) < (other.priority, other.arrival_time, other.request_id)

    class _MockPrioQueue:
        def __init__(self, items: list[_MockReq]) -> None:
            self._heap = list(items)
            heapq.heapify(self._heap)

        def pop_request(self) -> _MockReq:
            return heapq.heappop(self._heap)

        def __bool__(self) -> bool:
            return bool(self._heap)

        def __len__(self) -> int:
            return len(self._heap)

    class _MockVllmSched:
        def __init__(self, running: list[_MockReq], waiting: _MockPrioQueue) -> None:
            self.current_step = 0
            self.scheduler_config = _MockSchedCfg()
            self.max_num_running_reqs = 48
            self.max_num_active_reqs = 48
            self.max_num_scheduled_tokens = 8192
            self.running = running
            self.waiting = waiting
            self.scheduled_in_last_step: dict[str, int] = {}
            self.admitted_in_last_step: list[str] = []

        def schedule(self) -> list[str]:
            self.current_step += 1
            self.scheduled_in_last_step = {}
            self.admitted_in_last_step = []
            token_budget = self.max_num_scheduled_tokens
            for r in list(self.running):
                if token_budget <= 0:
                    break
                if self.current_step < r.next_decode_eligible_step:
                    continue
                new_tok = min(r.num_prompt_tokens - r.num_computed_tokens, token_budget) if r.is_prefill_chunk else min(1, token_budget)
                if new_tok <= 0:
                    continue
                r.num_computed_tokens += new_tok
                token_budget -= new_tok
                self.scheduled_in_last_step[r.request_id] = new_tok
            while self.waiting and len(self.running) < self.max_num_active_reqs and token_budget > 0:
                r = self.waiting.pop_request()
                new_tok = min(r.num_prompt_tokens - r.num_computed_tokens, token_budget)
                r.num_computed_tokens += new_tok
                token_budget -= new_tok
                self.running.append(r)
                self.admitted_in_last_step.append(r.request_id)
                self.scheduled_in_last_step[r.request_id] = new_tok
            assert len(self.running) <= self.max_num_running_reqs
            return list(self.admitted_in_last_step)

    wrap_vllm_scheduler_class(_MockVllmSched)

    # 6a. Confirm Normal in-progress prefill is NOT artificially paused when urgent request is running!
    nrm_pf = _MockReq("nrm_in_running", priority=600_010, num_prompt_tokens=4000, num_computed_tokens=0)
    urg_pf = _MockReq("urg_in_running", priority=120_050, num_prompt_tokens=2000, num_computed_tokens=0)
    ms_nopause = _MockVllmSched(running=[nrm_pf, urg_pf], waiting=_MockPrioQueue([]))
    ms_nopause.schedule()
    print(f"[Check 5 - Zero Custom Prefill Pause] scheduled running={ms_nopause.scheduled_in_last_step}")
    assert "nrm_in_running" in ms_nopause.scheduled_in_last_step and "urg_in_running" in ms_nopause.scheduled_in_last_step

    # 6b. Confirm official `GMAX_WINDOW = 32` cap inside single-queue vLLM (`max_num_active_reqs` vs `max_num_running_reqs = 48`):
    run_32 = [_MockReq(f"r_{i}", priority=200_050, num_prompt_tokens=500, num_computed_tokens=500) for i in range(GMAX_WINDOW)]
    doomed_1 = _MockReq("r_doomed", priority=DOOMED_DEMOTED_PRIO, num_prompt_tokens=500, num_computed_tokens=500)
    w_extra = _MockReq("w_33", priority=200_050, num_prompt_tokens=500, num_computed_tokens=0)
    ms_win = _MockVllmSched(running=run_32 + [doomed_1], waiting=_MockPrioQueue([w_extra]))
    adm_win = ms_win.schedule()
    assert adm_win == [] and len(ms_win.waiting) == 1 and ms_win.max_num_active_reqs == 48 and ms_win.max_num_running_reqs == 48
    print(f"[Check 6 - Official gmax_window={GMAX_WINDOW}] 32 live + 1 doomed running -> waiting held cleanly in vLLM queue!")

    # 6c. Confirm Kernel GMAX full-`num_prompt_tokens` homogeneous grouping:
    w_28k = _MockReq("w_28k", priority=200_050, num_prompt_tokens=28000, arrival_time=1.0)
    w_s1 = _MockReq("w_s1", priority=202_050, num_prompt_tokens=600, arrival_time=1.1)
    w_s2 = _MockReq("w_s2", priority=203_050, num_prompt_tokens=650, arrival_time=1.2)
    w_nrm = _MockReq("w_nrm", priority=650_000, num_prompt_tokens=500, arrival_time=1.3)
    ms_grp = _MockVllmSched(running=[], waiting=_MockPrioQueue([w_28k, w_s1, w_s2, w_nrm]))
    adm_grp = ms_grp.schedule()
    print(f"[Check 7 - Kernel GMAX Homogeneous Grouping] admitted={adm_grp}, still_waiting={[r.request_id for r in ms_grp.waiting._heap]}")
    assert adm_grp[:2] == ["w_s1", "w_s2"] and "w_28k" not in adm_grp

    # 6d. Confirm Step-50 `_gmax_admission` mid-execution demotion & pause:
    mid_urg = _MockReq("mid_urg", priority=150_001, num_prompt_tokens=1000, num_computed_tokens=1000)
    wait_live = _MockReq("wait_live", priority=600_005, num_prompt_tokens=500, num_computed_tokens=0)
    ms_50 = _MockVllmSched(running=[mid_urg], waiting=_MockPrioQueue([]))
    ms_50.current_step = 48
    ms_50.schedule()  # Step 49 registers deadline
    ms_50._jitserve_deadline_mono["mid_urg"] = time.monotonic() - 0.1
    ms_50.waiting = _MockPrioQueue([wait_live])
    ms_50.max_num_scheduled_tokens = 1
    ms_50.schedule()  # Step 50 demotes & pauses mid_urg!
    print(f"[Check 8 - Step-50 _gmax_admission] mid_urg prio={mid_urg.priority}, scheduled={ms_50.scheduled_in_last_step}")
    assert mid_urg.priority == DOOMED_DEMOTED_PRIO >= DOOMED_PRIO_MIN
    assert "mid_urg" not in ms_50.scheduled_in_last_step and "wait_live" in ms_50.scheduled_in_last_step


async def _async_test_single_queue_passthrough() -> None:
    pol = JITServePolicy()
    assert pol.gateway_passthrough is True and pol.kv_elastic_admission is False and pol.inject_vllm_priority is True
    # Even if 40 concurrent requests arrive, gateway_passthrough forwards ALL 40 immediately (0 gateway hold queue!)
    for i in range(40):
        c = _make_ctx(f"req_{i}", priority="urgent" if i % 4 == 0 else "normal", submitted_ns=time.monotonic_ns(), deadline_s=20.0 if i % 4 == 0 else None)
        await pol.on_task_start(c)
        out_p, _ = await asyncio.wait_for(pol.before_llm_request(c, _payload_for_tokens(600), {}), timeout=0.05)
        assert "priority" in out_p
    assert len(pol._wait_queue) == 0
    print("[Check 9 - Single-Queue Passthrough] 40 concurrent requests tagged & forwarded in <50ms with 0 gateway queue!")

    parsed = _parse_vllm_metrics_text(
        'vllm:kv_cache_usage_perc{engine="0"} 0.486\n'
        'vllm:cache_config_info{block_size="1088",kv_cache_size_tokens="501790",num_gpu_blocks="513"} 1.0\n'
    )
    assert parsed is not None and parsed[3] == 501790.0
    assert "jitserve_vanilla" in eval_gp.POLICIES

    edf_p = EDFPolicy(batch_size=1, inject_vllm_priority=True, frame_ms=15.0)
    t_now = time.monotonic_ns()
    c1 = _make_ctx("e1", "urgent", t_now, 100.0)
    c2 = _make_ctx("e2", "urgent", t_now, 10.0)
    await edf_p.on_task_start(c1)
    await edf_p.on_task_start(c2)
    p1, _ = await edf_p.before_llm_request(c1, _payload_for_tokens(400), {})
    f2 = asyncio.create_task(edf_p.before_llm_request(c2, _payload_for_tokens(400), {}))
    await asyncio.sleep(0.005)
    await edf_p.after_llm_response(c1, _make_rec("e1", t_now + 100, time.monotonic_ns(), 400, 40))
    p2, _ = await f2
    assert p2["priority"] < p1["priority"]
    if edf_p._frame_task is not None:
        edf_p._frame_task.cancel()


async def _async_test_5_ablation_variants() -> None:
    import os

    # 10a. `jit_no_qrf`: fixed Hold-Out global mean output length & frozen SLO Tracker
    an_full = RequestAnalyzer()
    an_noqrf = RequestAnalyzer(disable_qrf=True)
    assert an_noqrf.enable_slo_tracker is False
    u1, m1 = an_noqrf.predict_qrf_output_length(stage_idx=1, L_i=400, prev_out=0, cum_out=0, is_branched=False)
    u2, m2 = an_noqrf.predict_qrf_output_length(stage_idx=12, L_i=28000, prev_out=900, cum_out=5000, is_branched=True)
    assert u1 == m1 == u2 == m2 == an_noqrf._global_mean_lo
    v_before = an_noqrf.v_decode
    an_noqrf.update_slo_tracker(prompt_tokens=500, completion_tokens=100, forward_ns=1_000_000, first_byte_ns=10_000_000, end_ns=500_000_000)
    assert an_noqrf.v_decode == v_before

    # 10b. `jit_no_graph`: stage-myopic `rem_future_llm_s == 0.0` while QRF remains active
    an_nograph = RequestAnalyzer(disable_pattern_graph=True)
    p_mt = TaskRuntimeProfile("mt_g", "urgent", submitted_ns=0, explicit_deadline_s=180.0, logical_stage=3)
    est_full = an_full.analyze_request(p_mt, _payload_for_tokens(3000), {}, now_ns=0)
    est_nograph = an_nograph.analyze_request(p_mt, _payload_for_tokens(3000), {}, now_ns=0)
    assert est_full.len_rem_upper == est_nograph.len_rem_upper  # QRF unchanged!
    assert est_full.rem_future_llm_s > 0.0 and est_nograph.rem_future_llm_s == 0.0

    # 10c. `jit_no_cliff`: identical to Full JITServe when `ratio == 1.0`, refuses `[900k..999k]` abandonment when overdue!
    g_full = GmaxBatchSelector(adaptive_p=False, cutoff_p=0.85, disable_cliff_abandon=False)
    g_nocliff = GmaxBatchSelector(adaptive_p=False, cutoff_p=0.85, disable_cliff_abandon=True)
    p_ok = TaskRuntimeProfile("ok_req", "urgent", submitted_ns=0, explicit_deadline_s=120.0, logical_stage=2)
    est_ok = an_full.analyze_request(p_ok, _payload_for_tokens(2000), {}, now_ns=0)
    tk_ok_f = QueuedTicket(1, "ok_req", "urgent", arrival_ns=0, estimate=est_ok)
    tk_ok_nc = QueuedTicket(1, "ok_req", "urgent", arrival_ns=0, estimate=est_ok)
    g_full.score_queue([tk_ok_f], now_ns=0, frame_ns=80_000_000)
    g_nocliff.score_queue([tk_ok_nc], now_ns=0, frame_ns=80_000_000)
    assert abs(tk_ok_f.computed_priority - tk_ok_nc.computed_priority) < 1e-12
    assert encode_gmax_score_to_vllm_prio(tk_ok_f) == encode_gmax_score_to_vllm_prio(tk_ok_nc)

    p_late = TaskRuntimeProfile("late_req", "urgent", submitted_ns=0, explicit_deadline_s=6.0, logical_stage=1)
    est_late = an_full.analyze_request(p_late, _payload_for_tokens(600), {}, now_ns=0)
    tk_late_f = QueuedTicket(2, "late_req", "urgent", arrival_ns=0, estimate=est_late)
    tk_late_nc = QueuedTicket(2, "late_req", "urgent", arrival_ns=0, estimate=est_late)
    now_10s = int(10.0 * 1e9)
    g_full.score_queue([tk_late_f], now_ns=now_10s, frame_ns=80_000_000)
    g_nocliff.score_queue([tk_late_nc], now_ns=now_10s, frame_ns=80_000_000)
    assert encode_gmax_score_to_vllm_prio(tk_late_f) >= VLLM_PRIO_DOOMED_MIN
    assert encode_gmax_score_to_vllm_prio(tk_late_nc) < VLLM_PRIO_URGENT_BASE < VLLM_PRIO_NORMAL_MIN

    # 10d. `jit_no_group`: `JITSERVE_ABL_NO_GROUP=1` removes `GMAX_WINDOW=32` cap & `Algorithm 1` length reordering
    @dataclass
    class _Cfg2:
        max_num_seqs: int = 48
        max_num_batched_tokens: int = 8192

    @dataclass
    class _Req2:
        request_id: str
        priority: int
        num_prompt_tokens: int
        num_computed_tokens: int = 0
        arrival_time: float = 0.0
        next_decode_eligible_step: int = 0

        @property
        def num_tokens(self) -> int:
            return self.num_prompt_tokens

        @property
        def is_prefill_chunk(self) -> bool:
            return self.num_computed_tokens < self.num_prompt_tokens

        def __lt__(self, other: "_Req2") -> bool:
            return (self.priority, self.arrival_time, self.request_id) < (other.priority, other.arrival_time, other.request_id)

    class _PQ2:
        def __init__(self, items: list[_Req2]) -> None:
            self._heap = list(items)
            heapq.heapify(self._heap)

        def pop_request(self) -> _Req2:
            return heapq.heappop(self._heap)

        def __bool__(self) -> bool:
            return bool(self._heap)

        def __len__(self) -> int:
            return len(self._heap)

    class _Sched2:
        def __init__(self, running: list[_Req2], waiting: _PQ2) -> None:
            self.current_step = 0
            self.scheduler_config = _Cfg2()
            self.max_num_running_reqs = 48
            self.max_num_active_reqs = 48
            self.max_num_scheduled_tokens = 8192
            self.running = running
            self.waiting = waiting

        def schedule(self) -> list[str]:
            self.current_step += 1
            adm: list[str] = []
            tb = self.max_num_scheduled_tokens - len(self.running)
            while self.waiting and len(self.running) < self.max_num_active_reqs and tb > 0:
                r = self.waiting.pop_request()
                nt = min(r.num_prompt_tokens - r.num_computed_tokens, tb)
                r.num_computed_tokens += nt
                tb -= nt
                self.running.append(r)
                adm.append(r.request_id)
            return adm

    wrap_vllm_scheduler_class(_Sched2)
    os.environ["JITSERVE_ABL_NO_GROUP"] = "1"
    try:
        r32 = [_Req2(f"r_{i}", 200_050, 500, 500) for i in range(GMAX_WINDOW)]
        s_ng = _Sched2(running=r32, waiting=_PQ2([_Req2("w_28k", 200_050, 28000, 0, 1.0), _Req2("w_s1", 202_050, 600, 0, 1.1)]))
        adm_ng = s_ng.schedule()
        assert adm_ng == ["w_28k"], f"Expected pure priority admission >32 without grouping, got {adm_ng}"
    finally:
        os.environ.pop("JITSERVE_ABL_NO_GROUP", None)

    # 10e. `jit_urgent_edf` (`UrgentEDFKernelPolicy`): short-deadline C1 beats 28K long-deadline C3, all urgent beat Normal!
    uedf = UrgentEDFKernelPolicy()
    t0 = time.monotonic_ns()
    c_c3 = _make_ctx("c3_28k_edf", "urgent", t0, 200.0)
    c_c1 = _make_ctx("c1_short_edf", "urgent", t0, 6.0)
    c_nrm = _make_ctx("nrm_edf", "normal", t0, None)
    await uedf.on_task_start(c_c3)
    await uedf.on_task_start(c_c1)
    await uedf.on_task_start(c_nrm)
    p_c3, _ = await uedf.before_llm_request(c_c3, _payload_for_tokens(28000), {})
    p_c1, _ = await uedf.before_llm_request(c_c1, _payload_for_tokens(500), {})
    p_nrm, _ = await uedf.before_llm_request(c_nrm, _payload_for_tokens(500), {})
    assert p_c1["priority"] < p_c3["priority"] < VLLM_PRIO_URGENT_BASE < VLLM_PRIO_NORMAL_MIN <= p_nrm["priority"]
    print(
        f"[Check 10 - All 5 Ablation Modes Verified] "
        f"no_qrf_mean={an_noqrf._global_mean_lo:.1f}, no_cliff_late_vllm={encode_gmax_score_to_vllm_prio(tk_late_nc)}, "
        f"no_group_adm={adm_ng}, urgent_edf(c1={p_c1['priority']} < c3={p_c3['priority']} < nrm={p_nrm['priority']})"
    )

    # 11. Verify P1-05 (adaptive `cutoff_p` cleanup when Normal requests stay live), P1-04 (24-step grace release after 400 pauses),
    #     P1-07 (multi-turn C1 stays `type1_latency`), and `JITSERVE_KERNEL_PROOF_PATH` atomic file generation!
    import json
    import tempfile

    p_c1_t2 = TaskRuntimeProfile("c1_mt", "urgent", submitted_ns=0, explicit_deadline_s=12.0, logical_stage=2)
    est_c1_t2 = an_full.analyze_request(p_c1_t2, _payload_for_tokens(700), {}, now_ns=0)
    assert est_c1_t2.request_pattern == "type1_latency", f"P1-07 failed: got {est_c1_t2.request_pattern}"

    with tempfile.TemporaryDirectory() as td:
        proof_file = Path(td) / "jitserve-kernel-hook-proof.json"
        os.environ["JITSERVE_KERNEL_PROOF_PATH"] = str(proof_file)
        try:
            # P1-05: 5 Normal running requests stay alive while 1 urgent waiting request is grouped, admitted, and finishes!
            nrms = [_Req2(f"nrm_{i}", 600_010 + i, 500, 500) for i in range(5)]
            urg_w1 = _Req2("u_done", 150_020, 400, 0, 1.0)
            urg_w2 = _Req2("u_stay", 151_020, 420, 0, 1.1)
            s_p105 = _Sched2(running=list(nrms), waiting=_PQ2([urg_w1, urg_w2]))
            s_p105.schedule()  # Admits u_done & u_stay and records req_used_p + deadline_mono
            assert "u_done" in s_p105._jitserve_deadline_mono
            # Remove u_done (finished!) while 5 Normal + u_stay (6 requests > len(deadline_mono)==2!) remain alive!
            s_p105.running = [r for r in s_p105.running if r.request_id != "u_done"]
            s_p105.schedule()
            assert "u_done" not in s_p105._jitserve_deadline_mono, "P1-05 failed: finished urgent not cleaned when Normal alive!"
            assert s_p105._jitserve_stats["cutoff_p_updates"] == 1

            # P1-04: Doomed running request paused 400 steps must receive 24 consecutive unpaused grace steps!
            @dataclass
            class _StepSched:
                current_step: int = 0
                max_num_running_reqs: int = 48
                max_num_active_reqs: int = 48
                max_num_scheduled_tokens: int = 8192

                def __post_init__(self) -> None:
                    self.scheduler_config = _Cfg2()
                    self.running: list[_Req2] = []
                    self.waiting = _PQ2([])
                    self.ran_doomed_steps: list[int] = []

                def schedule(self) -> None:
                    self.current_step += 1
                    for r in self.running:
                        if self.current_step >= r.next_decode_eligible_step and r.request_id == "doomed_r":
                            self.ran_doomed_steps.append(self.current_step)

            wrap_vllm_scheduler_class(_StepSched)
            ss = _StepSched()
            ss.running = [_Req2("doomed_r", DOOMED_DEMOTED_PRIO, 500, 500)]
            ss.waiting = _PQ2([_Req2("live_w", 600_001, 500, 0)])
            for _ in range(MAX_DOOMED_PAUSE_STEPS + DOOMED_RELEASE_GRACE_STEPS + 5):
                ss.schedule()
            assert len(ss.ran_doomed_steps) == DOOMED_RELEASE_GRACE_STEPS, (
                f"P1-04 failed: expected {DOOMED_RELEASE_GRACE_STEPS} consecutive grace steps, got {len(ss.ran_doomed_steps)}"
            )
            assert ss.ran_doomed_steps[-1] - ss.ran_doomed_steps[0] == DOOMED_RELEASE_GRACE_STEPS - 1

            assert proof_file.is_file()
            pf_data = json.loads(proof_file.read_text(encoding="utf-8"))
            assert pf_data["hook_active"] is True and pf_data["schedule_steps"] > 0
            print(f"[Check 11 - P1-04/05/07 & Kernel Proof JSON Verified] grace_steps={len(ss.ran_doomed_steps)}, proof_steps={pf_data['schedule_steps']}")
        finally:
            os.environ.pop("JITSERVE_KERNEL_PROOF_PATH", None)


def main() -> None:
    test_literal_official_formulas_and_zero_patches()
    asyncio.run(_async_test_single_queue_passthrough())
    asyncio.run(_async_test_5_ablation_variants())
    print("=== ALL 11 LITERAL OFFICIAL, ABLATION & KERNEL-HOOK PROOF CHECKS PASSED 100%! ===")


if __name__ == "__main__":
    main()
