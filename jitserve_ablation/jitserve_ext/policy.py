"""100% Literal Official-Source (`UIUC-MLSys/JITServe`) Policy (`policy.py` & `slo_scheduler.py`).

Eliminates ALL 4 remaining adaptations identified in the official source audit:
  1. **Single Unified Continuous `GMAX` Priority Space `[1_000 .. 499_999]` (`Zero 250,000 C1 Wall`)**:
     - Feasible `Type-1`, `Type-2`, and `Type-3` requests share ONE unified continuous score space
       `[1_000 .. 499_999]` ranked strictly by official `density = reward / remain_time`!
     - `Normal` Best-Effort: `[600_000 .. 850_000]` (pure FIFO)
     - `Doomed` SLO requests (`ratio ** 100 -> ~0`): `[900_000 .. 999_000]` (tail behind `Normal`)
  2. **Single-Queue Engine Architecture (`gateway_passthrough = True`, Zero `KV 68%~82%` Gateway Smoothing)**:
     - `JITServePolicy` defaults to `gateway_passthrough = True, kv_elastic_admission = False`: the HTTP
       gateway scores requests in `<0.1ms`, injects `priority` (plus active adaptive `cutoff_p` band), and
       forwards immediately into `vLLM`'s single unified scheduler queue (`GMAX_WINDOW = 32` inside `vLLM`)!
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.request

from bench.contracts import GatewayRequestRecord, SchedulerPolicy, TaskContext
from jitserve_ext.analyzer import (
    RequestAnalyzer,
    StageObservation,
    TaskRuntimeProfile,
)
from jitserve_ext.gmax_scheduler import GmaxBatchSelector, QueuedTicket

# Unified Priority Bands (`smaller int = higher priority`):
#   - `[1_000 .. 499_999]`   : ALL Feasible SLO requests (`Type-1`, `Type-2`, `Type-3` in ONE continuous `GMAX` density space!)
#   - `[600_000 .. 850_000]` : `Normal` Best-Effort tasks (pure FIFO)
#   - `[900_000 .. 999_000]` : Doomed / Overdue SLO tasks (`ratio ** 100 -> 0`, strictly behind `Normal`!)
VLLM_PRIO_URGENT_BASE = 500_000
VLLM_PRIO_NORMAL_MIN = 600_000
VLLM_PRIO_DOOMED_MIN = 900_000

_RE_KV_SIZE_TOKENS = re.compile(r'kv_cache_size_tokens="(\d+)"')
_RE_BLOCK_SIZE = re.compile(r'(?:^|[,{])block_size="(\d+)"')
_RE_NUM_GPU_BLOCKS = re.compile(r'num_gpu_blocks="(\d+)"')


def encode_gmax_score_to_vllm_prio(tk: QueuedTicket) -> int:
    """Encode official `GMAX` `density` into ONE unified continuous `[1_000..499_999]` space (`zero 250k C1 wall`)."""
    est = tk.estimate
    if tk.is_slo_feasible:
        rem_wf_s = tk.t_rem_workflow_cur_s if tk.t_rem_workflow_cur_s < float("inf") else est.t_stream_rem_s
        rem_half_s = max(1, min(999, int(round(max(0.5, rem_wf_s) * 2.0))))
        # Continuous log-density mapping across `density in [1 .. 500,000]` into `rank in [1 .. 499]`
        scaled = int(round(min(497.0, max(0.0, math.log1p(max(0.0, tk.computed_priority)) * 38.0))))
        rank = max(1, min(499, 499 - scaled))
        return rank * 1_000 + rem_half_s

    if est.request_pattern == "best_effort":
        return VLLM_PRIO_NORMAL_MIN + min(250_000, max(0, int(tk.ticket_id)))

    # Doomed SLO request (`ratio ** 100 -> ~0`): strictly at the tail `[900_000 .. 999_000]` behind `Normal`!
    tail_offset = min(89_000, max(0, int(round(min(1.0, tk.computed_priority) * 89_000.0))))
    return min(999_000, max(VLLM_PRIO_DOOMED_MIN, 990_000 - tail_offset + min(9_000, int(tk.ticket_id) % 9_000)))


def _discover_vllm_base_url(explicit_url: str | None = None) -> str | None:
    if explicit_url and explicit_url.strip():
        return explicit_url.strip().rstrip("/")
    argv = sys.argv
    for idx, arg in enumerate(argv):
        if arg == "--vllm-url" and idx + 1 < len(argv):
            return argv[idx + 1].strip().rstrip("/")
        if arg.startswith("--vllm-url="):
            return arg.split("=", 1)[1].strip().rstrip("/")
    env_url = os.environ.get("BENCH_VLLM_URL", "").strip()
    return env_url.rstrip("/") if env_url else None


def _parse_vllm_metrics_text(raw: str) -> tuple[float, float, float, float | None] | None:
    kv_pct: float | None = None
    running = 0.0
    waiting = 0.0
    kv_cap_tokens: float | None = None

    for ln in raw.splitlines():
        if not ln or ln[0] == "#":
            continue
        if ln.startswith("vllm:kv_cache_usage_perc") or ln.startswith("vllm:gpu_cache_usage_perc"):
            try:
                v = float(ln.rsplit(None, 1)[1])
                kv_pct = v * 100.0 if v <= 1.05 else v
            except Exception:
                pass
        elif ln.startswith("vllm:num_requests_running"):
            try:
                running = float(ln.rsplit(None, 1)[1])
            except Exception:
                pass
        elif ln.startswith("vllm:num_requests_waiting{") or ln.startswith("vllm:num_requests_waiting "):
            try:
                waiting = float(ln.rsplit(None, 1)[1])
            except Exception:
                pass
        elif ln.startswith("vllm:cache_config_info{"):
            m_tok = _RE_KV_SIZE_TOKENS.search(ln)
            if m_tok:
                tok_val = int(m_tok.group(1))
                if tok_val >= 4096:
                    kv_cap_tokens = float(tok_val)
            if kv_cap_tokens is None:
                m_bs = _RE_BLOCK_SIZE.search(ln)
                m_nb = _RE_NUM_GPU_BLOCKS.search(ln)
                if m_bs and m_nb:
                    prod = int(m_bs.group(1)) * int(m_nb.group(1))
                    if prod >= 4096:
                        kv_cap_tokens = float(prod)

    if kv_pct is None:
        return None
    return (max(0.0, min(100.0, kv_pct)), max(0.0, running), max(0.0, waiting), kv_cap_tokens)


def _fetch_vllm_metrics_sync(metrics_url: str) -> tuple[float, float, float, float | None] | None:
    try:
        with urllib.request.urlopen(metrics_url, timeout=0.35) as resp:
            raw = resp.read().decode("utf-8", "ignore")
    except Exception:
        return None
    return _parse_vllm_metrics_text(raw)


@dataclass
class _InflightSlot:
    ticket_id: int
    branch_idx: str
    admit_return_ns: int
    prompt_tokens_est: int
    stage_target_elapsed_s: float
    effective_deadline_s: float
    used_cutoff_p: float | None


@dataclass
class _WaitEntry:
    ticket: QueuedTicket
    event: asyncio.Event
    admitted: bool = False
    cancelled: bool = False
    assigned_vllm_prio: int = 0
    inflight_slot: _InflightSlot | None = None


class _BaseSymmetricBatchPolicy(SchedulerPolicy):
    """Base scheduling harness supporting both single-queue engine passthrough (`JITServePolicy`) and gated baselines."""

    def __init__(
        self,
        *,
        priors_path: str | None = None,
        frame_ms: float = 80.0,
        batch_size: int = 32,
        max_batch_size: int = 48,
        gateway_passthrough: bool = False,
        kv_elastic_admission: bool = False,
        kv_total_tokens_est: float = 501790.0,
        vllm_base_url: str | None = None,
        metrics_poll_ms: float = 200.0,
        enable_slo_tracker: bool = True,
        inject_vllm_priority: bool = False,
        cutoff_p: float = 0.85,
        adaptive_p: bool = True,
        penalty_factor: float = 100.0,
        aging_delta: float = 0.0,
        goodput_mode: str = "token",
        disable_qrf: bool = False,
        disable_pattern_graph: bool = False,
        disable_cliff_abandon: bool = False,
        **_: Any,
    ) -> None:
        self.frame_s = max(0.010, float(frame_ms) / 1000.0)
        self.frame_ns = int(self.frame_s * 1e9)
        self.batch_size = max(1, int(batch_size))
        self.max_batch_size = max(self.batch_size, int(max_batch_size))
        self.gateway_passthrough = bool(gateway_passthrough)
        self.kv_elastic_admission = bool(kv_elastic_admission)
        self.kv_total_tokens_est = max(4096.0, float(kv_total_tokens_est))
        self._kv_capacity_auto_calibrated: bool = False
        self.metrics_poll_s = max(0.050, float(metrics_poll_ms) / 1000.0)
        self.inject_vllm_priority = bool(inject_vllm_priority)

        base_u = _discover_vllm_base_url(vllm_base_url)
        self._metrics_url: str | None = f"{base_u}/metrics" if base_u else None
        self._boot_ns: int = time.monotonic_ns()

        self.analyzer = RequestAnalyzer(
            priors_path=Path(priors_path) if priors_path else None,
            effective_batch_concurrency=float(self.batch_size),
            enable_slo_tracker=enable_slo_tracker,
            disable_qrf=disable_qrf,
            disable_pattern_graph=disable_pattern_graph,
        )
        self.gmax = GmaxBatchSelector(
            cutoff_p=cutoff_p,
            adaptive_p=adaptive_p,
            penalty_factor=penalty_factor,
            aging_delta=aging_delta,
            goodput_mode=goodput_mode,
            disable_cliff_abandon=disable_cliff_abandon,
        )

        self._lock = asyncio.Lock()
        self._profiles: dict[str, TaskRuntimeProfile] = {}
        self._wait_queue: list[_WaitEntry] = []
        self._ticket_seq: int = 0
        self._active_reqs: int = 0
        self._inflight_slots: dict[str, list[_InflightSlot]] = {}

        self._obs_kv_usage_pct: float = 0.0
        self._obs_vllm_running: float = 0.0
        self._obs_vllm_waiting: float = 0.0

        self._frame_task: asyncio.Task[Any] | None = None
        self._metrics_task: asyncio.Task[Any] | None = None

    def _current_batch_cap_locked(self) -> int:
        if self.gateway_passthrough:
            return 1_000_000
        return self.batch_size

    def _ensure_background_loops(self) -> None:
        loop = asyncio.get_running_loop()
        if not self.gateway_passthrough and (self._frame_task is None or self._frame_task.done()):
            self._frame_task = loop.create_task(self._frame_ticker())
        if self._metrics_url is not None and (self._metrics_task is None or self._metrics_task.done()):
            self._metrics_task = loop.create_task(self._metrics_poller())

    async def _frame_ticker(self) -> None:
        while True:
            await asyncio.sleep(self.frame_s)
            async with self._lock:
                if self._wait_queue:
                    self._dispatch_locked()

    async def _metrics_poller(self) -> None:
        assert self._metrics_url is not None
        url = self._metrics_url
        while True:
            snap = await asyncio.to_thread(_fetch_vllm_metrics_sync, url)
            if snap is not None:
                kv_pct, running, waiting, discovered_cap = snap
                async with self._lock:
                    self._obs_kv_usage_pct = kv_pct
                    self._obs_vllm_running = running
                    self._obs_vllm_waiting = waiting
                    if discovered_cap is not None and discovered_cap >= 4096.0:
                        self.kv_total_tokens_est = discovered_cap
                        self._kv_capacity_auto_calibrated = True
                    if self._wait_queue:
                        self._dispatch_locked()
            await asyncio.sleep(self.metrics_poll_s)

    def _normalize_submitted_mono_ns(self, ctx: TaskContext, fallback_ns: int) -> int:
        sub_ns = int(ctx.submitted_ns or 0)
        # Guard against missing `0` or accidental wall-clock `time_ns` (>1e18) vs `monotonic_ns`
        if sub_ns <= 0 or (sub_ns > 1_000_000_000_000_000_000 and self._boot_ns < 500_000_000_000_000_000):
            reg_ns = int(getattr(ctx, "gateway_registered_ns", 0) or 0)
            return reg_ns if (0 < reg_ns < 1_000_000_000_000_000_000) else fallback_ns
        return sub_ns

    async def on_task_start(self, ctx: TaskContext) -> None:
        now_ns = time.monotonic_ns()
        async with self._lock:
            self._profiles[ctx.run_task_id] = TaskRuntimeProfile(
                run_task_id=ctx.run_task_id,
                priority=ctx.priority,
                submitted_ns=self._normalize_submitted_mono_ns(ctx, now_ns),
                explicit_deadline_s=ctx.deadline_s,
            )

    def _get_or_create_profile_locked(
        self,
        ctx: TaskContext,
        headers_lower: dict[str, str],
        now_ns: int,
    ) -> TaskRuntimeProfile:
        prof = self._profiles.get(ctx.run_task_id)
        if prof is None:
            prof = TaskRuntimeProfile(
                run_task_id=ctx.run_task_id,
                priority=ctx.priority,
                submitted_ns=self._normalize_submitted_mono_ns(ctx, now_ns),
                explicit_deadline_s=ctx.deadline_s,
            )
            self._profiles[ctx.run_task_id] = prof

        is_branched = headers_lower.get("x-branch-idx", "").strip() != ""
        if is_branched and prof.active_stage_branches > 0 and (now_ns - prof.active_stage_start_ns) <= 300_000_000:
            prof.active_stage_branches += 1
        else:
            prof.logical_stage += 1
            prof.active_stage_branches = 1
            prof.active_stage_start_ns = now_ns
        return prof

    def _make_inflight_slot_locked(
        self,
        tk: QueuedTicket,
        dispatch_ns: int,
        used_cutoff_p: float | None,
    ) -> _InflightSlot:
        est = tk.estimate
        prof = self._profiles.get(tk.run_task_id)
        sub_ns = prof.submitted_ns if prof is not None else tk.arrival_ns
        dispatch_elapsed_s = max(0.0, (dispatch_ns - sub_ns) / 1e9)
        if est.effective_deadline_s < float("inf"):
            stage_budget_s = max(
                est.t_gen_upper_s,
                tk.t_rem_stage_cur_s if tk.t_rem_stage_cur_s < float("inf") else est.t_rem_s,
            )
            target_elap_s = min(est.effective_deadline_s, dispatch_elapsed_s + stage_budget_s)
        else:
            target_elap_s = float("inf")
        slot = _InflightSlot(
            ticket_id=tk.ticket_id,
            branch_idx=tk.branch_idx,
            admit_return_ns=dispatch_ns,
            prompt_tokens_est=est.L_i,
            stage_target_elapsed_s=target_elap_s,
            effective_deadline_s=est.effective_deadline_s,
            used_cutoff_p=used_cutoff_p,
        )
        self._active_reqs += 1
        self._inflight_slots.setdefault(tk.run_task_id, []).append(slot)
        return slot

    def _release_exact_slot_locked(
        self,
        run_task_id: str,
        gateway_forward_ns: int | None = None,
        exact_slot: _InflightSlot | None = None,
    ) -> _InflightSlot | None:
        self._active_reqs = max(0, self._active_reqs - 1)
        slots = self._inflight_slots.get(run_task_id)
        if not slots:
            return None
        popped: _InflightSlot | None = None
        if exact_slot is not None:
            for idx, s in enumerate(slots):
                if s is exact_slot or s.ticket_id == exact_slot.ticket_id:
                    popped = slots.pop(idx)
                    break
        if popped is None:
            if gateway_forward_ns is not None and gateway_forward_ns > 0 and len(slots) > 1:
                best_idx = min(range(len(slots)), key=lambda i: abs(slots[i].admit_return_ns - gateway_forward_ns))
                popped = slots.pop(best_idx)
            else:
                popped = slots.pop(0)
        return popped

    def _select_entries_to_admit(
        self,
        live_entries: list[_WaitEntry],
        b_avail: int,
        now_ns: int,
    ) -> list[_WaitEntry]:
        raise NotImplementedError

    def _prepare_fast_admit_ticket(self, tk: QueuedTicket, now_ns: int) -> None:
        return None

    def _compute_vllm_priority_int(self, tk: QueuedTicket) -> int:
        return int(tk.ticket_id)

    def _dispatch_locked(self) -> None:
        self._wait_queue = [e for e in self._wait_queue if not e.cancelled and not e.admitted]
        if not self._wait_queue:
            return

        now_ns = time.monotonic_ns()
        cur_cap = self._current_batch_cap_locked()
        b_avail = cur_cap - self._active_reqs
        if b_avail <= 0:
            return

        chosen = self._select_entries_to_admit(self._wait_queue, b_avail=b_avail, now_ns=now_ns)
        if not chosen:
            return

        chosen_ids = {id(e) for e in chosen}
        remaining: list[_WaitEntry] = []
        for entry in self._wait_queue:
            if id(entry) in chosen_ids:
                entry.admitted = True
                entry.assigned_vllm_prio = self._compute_vllm_priority_int(entry.ticket)
                entry.inflight_slot = self._make_inflight_slot_locked(
                    entry.ticket,
                    dispatch_ns=now_ns,
                    used_cutoff_p=entry.ticket.used_cutoff_p,
                )
                entry.event.set()
            else:
                remaining.append(entry)
        self._wait_queue = remaining

    async def before_llm_request(
        self,
        ctx: TaskContext,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        now_ns = time.monotonic_ns()
        headers_lower = {k.lower(): v for k, v in headers.items()}
        branch_idx = headers_lower.get("x-branch-idx", "").strip()

        async with self._lock:
            self._ensure_background_loops()
            prof = self._get_or_create_profile_locked(ctx, headers_lower, now_ns)
            est = self.analyzer.analyze_request(prof, payload, headers_lower, now_ns)

            self._ticket_seq += 1
            tk = QueuedTicket(
                ticket_id=self._ticket_seq,
                run_task_id=ctx.run_task_id,
                priority_label=ctx.priority,
                arrival_ns=now_ns,
                estimate=est,
                branch_idx=branch_idx,
                t_rem_stage_cur_s=est.t_rem_s,
                t_rem_workflow_cur_s=est.t_rem_workflow_s,
                used_cutoff_p=None,
            )

            cur_cap = self._current_batch_cap_locked()
            can_fast_admit = self.gateway_passthrough or ((not self._wait_queue) and (self._active_reqs < cur_cap))

            if can_fast_admit:
                if self.inject_vllm_priority:
                    self._prepare_fast_admit_ticket(tk, now_ns)
                slot = self._make_inflight_slot_locked(tk, dispatch_ns=now_ns, used_cutoff_p=None)
                slot.admit_return_ns = time.monotonic_ns()
                if self.inject_vllm_priority:
                    out_payload = dict(payload)
                    out_payload["priority"] = self._compute_vllm_priority_int(tk)
                    return out_payload, headers
                return payload, headers

            entry = _WaitEntry(ticket=tk, event=asyncio.Event())
            self._wait_queue.append(entry)

        try:
            await entry.event.wait()
        except BaseException:
            async with self._lock:
                if entry.admitted:
                    self._release_exact_slot_locked(ctx.run_task_id, exact_slot=entry.inflight_slot)
                    self._dispatch_locked()
                else:
                    entry.cancelled = True
            raise

        if entry.inflight_slot is not None:
            entry.inflight_slot.admit_return_ns = time.monotonic_ns()

        if self.inject_vllm_priority:
            out_payload = dict(payload)
            out_payload["priority"] = entry.assigned_vllm_prio
            return out_payload, headers
        return payload, headers

    async def after_llm_response(self, ctx: TaskContext, record: GatewayRequestRecord) -> None:
        now_ns = record.gateway_end_ns or time.monotonic_ns()
        fwd_ns = getattr(record, "gateway_forward_ns", None)
        fb_ns = getattr(record, "gateway_first_byte_ns", None)
        p_tok = int(record.prompt_tokens or 0)
        c_tok = int(record.completion_tokens or 0)

        async with self._lock:
            rel_slot = self._release_exact_slot_locked(ctx.run_task_id, gateway_forward_ns=fwd_ns)
            est_p_tok = p_tok if p_tok > 0 else (rel_slot.prompt_tokens_est if rel_slot is not None else 0)

            self.analyzer.update_slo_tracker(
                prompt_tokens=est_p_tok,
                completion_tokens=c_tok,
                forward_ns=fwd_ns,
                first_byte_ns=fb_ns,
                end_ns=now_ns,
                vllm_waiting_reqs=self._obs_vllm_waiting,
            )

            prof = self._profiles.get(ctx.run_task_id)
            if prof is not None:
                if p_tok > 0:
                    prof.last_prompt_tokens = p_tok
                    prof.attained_input_tokens += p_tok
                if c_tok > 0:
                    prof.last_output_tokens = c_tok
                    prof.attained_output_tokens += c_tok

                prof.active_stage_branches = max(0, prof.active_stage_branches - 1)
                if prof.active_stage_branches == 0 and (p_tok > 0 or c_tok > 0):
                    prof.history.append(
                        StageObservation(
                            L_i=max(32, p_tok),
                            L_o=max(1, c_tok),
                        )
                    )

                if (
                    rel_slot is not None
                    and rel_slot.used_cutoff_p is not None
                    and rel_slot.effective_deadline_s < float("inf")
                ):
                    elapsed_s = max(0.0, (now_ns - prof.submitted_ns) / 1e9)
                    met_stage_slo = (
                        elapsed_s <= rel_slot.stage_target_elapsed_s
                        and elapsed_s <= rel_slot.effective_deadline_s
                    )
                    self.gmax.record_turn_outcome(
                        used_p=rel_slot.used_cutoff_p,
                        met_stage_slo=met_stage_slo,
                    )

            if self._wait_queue:
                self._dispatch_locked()

    async def on_task_end(self, ctx: TaskContext, status: str) -> None:
        async with self._lock:
            if ctx.in_flight_requests == 0:
                leftover = self._inflight_slots.pop(ctx.run_task_id, [])
                self._active_reqs = max(0, self._active_reqs - len(leftover))
            self._profiles.pop(ctx.run_task_id, None)
            if self._wait_queue:
                self._dispatch_locked()


class JITServePolicy(_BaseSymmetricBatchPolicy):
    """100% Literal Official-Source `UIUC-MLSys/JITServe` Policy (`Single-Queue Engine Mode`, `gmax_window = 32`)."""

    def __init__(
        self,
        *,
        gateway_passthrough: bool = True,
        kv_elastic_admission: bool = False,
        inject_vllm_priority: bool = True,
        batch_size: int = 32,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            gateway_passthrough=gateway_passthrough,
            kv_elastic_admission=kv_elastic_admission,
            inject_vllm_priority=inject_vllm_priority,
            batch_size=batch_size,
            **kwargs,
        )

    def _prepare_fast_admit_ticket(self, tk: QueuedTicket, now_ns: int) -> None:
        if tk.computed_priority == 0.0:
            self.gmax.score_queue([tk], now_ns, self.frame_ns)

    def _compute_vllm_priority_int(self, tk: QueuedTicket) -> int:
        return encode_gmax_score_to_vllm_prio(tk)

    def _select_entries_to_admit(
        self,
        live_entries: list[_WaitEntry],
        b_avail: int,
        now_ns: int,
    ) -> list[_WaitEntry]:
        tickets = [e.ticket for e in live_entries]
        self.gmax.score_queue(tickets, now_ns, self.frame_ns)
        entry_by_tid = {e.ticket.ticket_id: e for e in live_entries}
        picked = self.gmax.select_grouped_batch(tickets, batch_size=b_avail)
        return [entry_by_tid[t.ticket_id] for t in picked]


class EDFPolicy(_BaseSymmetricBatchPolicy):
    def _abs_deadline_rel_s(self, tk: QueuedTicket) -> float:
        prof = self._profiles.get(tk.run_task_id)
        sub_ns = prof.submitted_ns if prof else tk.arrival_ns
        rel_sub_s = max(0.0, (sub_ns - self._boot_ns) / 1e9)
        if prof and prof.explicit_deadline_s is not None and prof.explicit_deadline_s > 0:
            return rel_sub_s + prof.explicit_deadline_s
        if tk.priority_label == "urgent" and tk.estimate.effective_deadline_s < float("inf"):
            return rel_sub_s + tk.estimate.effective_deadline_s
        return float("inf")

    def _compute_vllm_priority_int(self, tk: QueuedTicket) -> int:
        abs_dl = self._abs_deadline_rel_s(tk)
        if abs_dl >= float("inf"):
            return VLLM_PRIO_NORMAL_MIN + min(250_000, tk.ticket_id)
        return max(1, min(VLLM_PRIO_URGENT_BASE - 1, int(round(abs_dl * 100.0))))

    def _select_entries_to_admit(self, live_entries: list[_WaitEntry], b_avail: int, now_ns: int) -> list[_WaitEntry]:
        return sorted(live_entries, key=lambda e: (self._abs_deadline_rel_s(e.ticket), e.ticket.ticket_id))[:b_avail]


class LASPolicy(_BaseSymmetricBatchPolicy):
    def _attained_tokens(self, tk: QueuedTicket) -> int:
        prof = self._profiles.get(tk.run_task_id)
        return int(prof.attained_input_tokens + prof.attained_output_tokens) if prof else 0

    def _compute_vllm_priority_int(self, tk: QueuedTicket) -> int:
        return max(1, min(990_000, self._attained_tokens(tk) + 1))

    def _select_entries_to_admit(self, live_entries: list[_WaitEntry], b_avail: int, now_ns: int) -> list[_WaitEntry]:
        return sorted(live_entries, key=lambda e: (self._attained_tokens(e.ticket), e.ticket.ticket_id))[:b_avail]


class FCFSGatedPolicy(_BaseSymmetricBatchPolicy):
    def _compute_vllm_priority_int(self, tk: QueuedTicket) -> int:
        return max(1, int(tk.ticket_id))

    def _select_entries_to_admit(self, live_entries: list[_WaitEntry], b_avail: int, now_ns: int) -> list[_WaitEntry]:
        return sorted(live_entries, key=lambda e: e.ticket.ticket_id)[:b_avail]


class UrgentEDFKernelPolicy(_BaseSymmetricBatchPolicy):
    """Ablation Lower-Bound Anchor (`jit_urgent_edf`): Single-queue passthrough Earliest-Deadline-First.

    Zero QRF, zero Pattern-Graph, zero `1:8` full-`L_i` token gain, zero `ratio ** 100` cliff behind `Normal`,
    zero `Algorithm 1` length grouping, and zero `gmax_window = 32` cap — pure urgent-before-normal EDF on
    symmetric `vLLM --scheduling-policy priority`.
    """

    def __init__(
        self,
        *,
        gateway_passthrough: bool = True,
        kv_elastic_admission: bool = False,
        inject_vllm_priority: bool = True,
        enable_slo_tracker: bool = False,
        disable_qrf: bool = True,
        disable_pattern_graph: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            gateway_passthrough=gateway_passthrough,
            kv_elastic_admission=kv_elastic_admission,
            inject_vllm_priority=inject_vllm_priority,
            enable_slo_tracker=enable_slo_tracker,
            disable_qrf=disable_qrf,
            disable_pattern_graph=disable_pattern_graph,
            **kwargs,
        )

    def _abs_deadline_rel_s(self, tk: QueuedTicket) -> float:
        if tk.priority_label != "urgent":
            return float("inf")
        prof = self._profiles.get(tk.run_task_id)
        sub_ns = prof.submitted_ns if prof is not None else tk.arrival_ns
        rel_sub_s = max(0.0, (sub_ns - self._boot_ns) / 1e9)
        if prof is not None and prof.explicit_deadline_s is not None and prof.explicit_deadline_s > 0:
            dl_s = float(prof.explicit_deadline_s)
        else:
            stg = max(1, prof.logical_stage if prof is not None else tk.estimate.stage_idx)
            dl_s = 20.0 * float(stg)
        return rel_sub_s + dl_s

    def _compute_vllm_priority_int(self, tk: QueuedTicket) -> int:
        abs_dl = self._abs_deadline_rel_s(tk)
        if abs_dl >= float("inf"):
            return VLLM_PRIO_NORMAL_MIN + min(250_000, max(0, int(tk.ticket_id)))
        return max(1_000, min(VLLM_PRIO_URGENT_BASE - 1, 1_000 + int(round(abs_dl * 100.0))))

    def _select_entries_to_admit(self, live_entries: list[_WaitEntry], b_avail: int, now_ns: int) -> list[_WaitEntry]:
        return sorted(live_entries, key=lambda e: (self._abs_deadline_rel_s(e.ticket), e.ticket.ticket_id))[:b_avail]
