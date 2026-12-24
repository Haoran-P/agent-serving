"""Duru Gateway Policy (`arXiv:2611.23558 §5.3–§5.5, Algorithm 1 AdmitCandidates`).

Implements Duru's stateful cross-layer fairness control inside Layer-2 Gateway:
  1. Exact online PS fairness tracking (`OnlineFairnessTracker`) + `/dev/shm` `mmap` sync with `vLLM` worker;
  2. Local fast HuggingFace `AutoTokenizer` prompt token counting (eliminates character heuristic bias);
  3. Working-set admission control (`W_1 + w_a <= B_1`) ordered by decreasing `U_bar_a` with backfill;
  4. Starvation-aware Admission Exceptions (`U_bar_a >= alpha`, default `alpha = 1.0` verbatim from paper);
  5. Over-budget tool-phase pausing (`W_1 > B_1` -> pause smallest-`w_a` tool-waiting agents until `W_1 <= B_1`);
  6. Built-in `§7 Q2` ablation modes: `duru_full` (default), `duru_router_only`, `duru_sched_only`, `duru_adm_only`.
"""
from __future__ import annotations

import asyncio
import atexit
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.request

from bench.contracts import GatewayRequestRecord, SchedulerPolicy, TaskContext
from algorithms.duru.fairness_tracker import (
    DuruSharedStateTable,
    OnlineFairnessTracker,
    StandaloneLatencyModel,
    encode_u_bar_to_vllm_priority,
)

_RE_KV_SIZE_TOKENS = re.compile(r'kv_cache_size_tokens="(\d+)"')
_RE_BLOCK_SIZE = re.compile(r'(?:^|[,{])block_size="(\d+)"')
_RE_NUM_GPU_BLOCKS = re.compile(r'num_gpu_blocks="(\d+)"')

VALID_DURU_MODES = frozenset(("duru_full", "duru_router_only", "duru_sched_only", "duru_adm_only"))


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


def _parse_vllm_kv_capacity(raw: str) -> tuple[float, float | None] | None:
    kv_pct: float | None = None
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
        elif ln.startswith("vllm:cache_config_info{"):
            m_tok = _RE_KV_SIZE_TOKENS.search(ln)
            if m_tok:
                tv = int(m_tok.group(1))
                if tv >= 4096:
                    kv_cap_tokens = float(tv)
            if kv_cap_tokens is None:
                m_bs = _RE_BLOCK_SIZE.search(ln)
                m_nb = _RE_NUM_GPU_BLOCKS.search(ln)
                if m_bs and m_nb:
                    prod = int(m_bs.group(1)) * int(m_nb.group(1))
                    if prod >= 4096:
                        kv_cap_tokens = float(prod)
    if kv_pct is None and kv_cap_tokens is None:
        return None
    return (max(0.0, min(100.0, kv_pct or 0.0)), kv_cap_tokens)


def _fetch_vllm_kv_sync(metrics_url: str) -> tuple[float, float | None] | None:
    try:
        with urllib.request.urlopen(metrics_url, timeout=0.35) as resp:
            raw = resp.read().decode("utf-8", "ignore")
    except Exception:
        return None
    return _parse_vllm_kv_capacity(raw)


def _extract_payload_text_for_tokenization(payload: dict[str, Any]) -> str:
    parts: list[str] = []
    msgs = payload.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "")
            if role:
                parts.append(f"<|im_start|>{role}\n")
            c = m.get("content")
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):
                for p in c:
                    if isinstance(p, dict) and isinstance(p.get("text"), str):
                        parts.append(p["text"])
            tcs = m.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if isinstance(tc, dict):
                        fn = tc.get("function") or {}
                        parts.append(str(fn.get("name") or ""))
                        parts.append(str(fn.get("arguments") or ""))
            parts.append("<|im_end|>\n")
    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        parts.append(json.dumps(tools, ensure_ascii=False))
    return "".join(parts)


class PromptTokenCounter:
    """Fast local Rust `AutoTokenizer` wrapper with fallback for unit tests without model weights."""

    def __init__(self, model_path: str | None = None) -> None:
        self._tok: Any = None
        self.backend: str = "char_fallback"
        cand_paths = [
            model_path,
            os.environ.get("DURU_MODEL_PATH"),
            "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/hot_bench/models/Qwen3.6-35B-A3B",
            "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/local_models/Qwen3.6-35B-A3B",
            "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/models/Qwen3.6-35B-A3B",
        ]
        for cp in cand_paths:
            if cp and Path(cp).is_dir() and (Path(cp) / "tokenizer.json").is_file():
                try:
                    from tokenizers import Tokenizer  # Fast Rust library directly (<0.2ms, zero torch import!)

                    self._tok = Tokenizer.from_file(str(Path(cp) / "tokenizer.json"))
                    self.backend = f"rust_tokenizers:{cp}"
                    break
                except Exception:
                    try:
                        from transformers import AutoTokenizer

                        self._tok = AutoTokenizer.from_pretrained(cp, local_files_only=True, trust_remote_code=True)
                        self.backend = f"hf_autotokenizer:{cp}"
                        break
                    except Exception:
                        continue

    def count_tokens(self, payload: dict[str, Any]) -> int:
        txt = _extract_payload_text_for_tokenization(payload)
        if not txt:
            return 32
        if self._tok is not None:
            try:
                if hasattr(self._tok, "encode"):
                    enc = self._tok.encode(txt)
                    n_ids = len(enc.ids) if hasattr(enc, "ids") else len(enc)
                    return max(16, int(n_ids) + 8)
            except Exception:
                pass
        return max(32, int(round(len(txt) / 3.55)) + 24)


@dataclass
class _PendingTurnWaiter:
    ticket_id: int
    run_task_id: str
    arrival_ns: int
    est_prompt_tokens: int
    event: asyncio.Event = field(default_factory=asyncio.Event)
    admitted: bool = False
    cancelled: bool = False
    admit_reason: str = ""
    assigned_prio: int = 0
    was_cache_resident: bool = False


class DuruPolicy(SchedulerPolicy):
    """Duru Cross-Layer Fairness-Aware Scheduler (`arXiv:2611.23558`)."""

    def __init__(
        self,
        *,
        mode: str = "duru_full",
        alpha: float = 1.0,
        working_set_budget_ratio: float = 1.0,
        kv_total_tokens_est: float = 501790.0,
        tick_ms: float = 25.0,
        metrics_poll_ms: float = 200.0,
        talone_lut_path: str | None = None,
        allow_uncalibrated_lut: bool = False,
        shm_state_path: str | None = None,
        stats_out_path: str | None = None,
        model_path: str | None = None,
        vllm_base_url: str | None = None,
        max_batched_tokens: int = 8192,
        **_: Any,
    ) -> None:
        if mode not in VALID_DURU_MODES:
            raise ValueError(f"Unsupported Duru mode={mode!r}; expected one of {sorted(VALID_DURU_MODES)}")
        self.mode = mode
        self.alpha = float(alpha)
        self.working_set_budget_ratio = max(0.10, float(working_set_budget_ratio))
        self.kv_total_tokens_est = max(4096.0, float(kv_total_tokens_est))
        self._kv_auto_calibrated = False
        self.tick_s = max(0.010, float(tick_ms) / 1000.0)
        self.metrics_poll_s = max(0.050, float(metrics_poll_ms) / 1000.0)

        # Configure ablation flags matching `Duru §7 Q2 (Figure 9)`:
        # - `duru_full`        : Router working-set + U_bar ordering + alpha exceptions + Worker U_bar ordering & backfill
        # - `duru_router_only` : Router working-set + U_bar ordering + alpha exceptions; Worker pure FCFS
        # - `duru_sched_only`  : No Router working-set limit (passthrough); Worker U_bar ordering & backfill
        # - `duru_adm_only`    : Router working-set in FCFS order without exceptions; Worker pure FCFS
        self.enable_working_set_gate = mode in ("duru_full", "duru_router_only", "duru_adm_only")
        self.enable_router_u_ordering = mode in ("duru_full", "duru_router_only")
        self.enable_admission_exceptions = mode in ("duru_full", "duru_router_only")
        self.enable_worker_u_ordering = mode in ("duru_full", "duru_sched_only")

        eff_lut = talone_lut_path or os.environ.get("DURU_TALONE_LUT_PATH") or None
        allow_fb = bool(allow_uncalibrated_lut) or (os.environ.get("DURU_ALLOW_ANALYTICAL_LUT", "0") == "1")
        self.latency_model = StandaloneLatencyModel.from_json_path(
            eff_lut,
            allow_fallback=allow_fb,
            max_batched_tokens=max_batched_tokens,
        )

        eff_shm = shm_state_path or os.environ.get("DURU_SHM_PATH") or ""
        self.shm_table = DuruSharedStateTable(eff_shm, create=True) if eff_shm else None

        now_ns = time.monotonic_ns()
        self.tracker = OnlineFairnessTracker(
            self.latency_model,
            shm_table=self.shm_table,
            start_mono_ns=now_ns,
        )
        self.tok_counter = PromptTokenCounter(model_path=model_path)

        self._stats_path_str = stats_out_path or os.environ.get("DURU_GATEWAY_STATS_PATH", "").strip()
        base_u = _discover_vllm_base_url(vllm_base_url)
        self._metrics_url: str | None = f"{base_u}/metrics" if base_u else None

        self._lock = asyncio.Lock()
        self._ticket_seq: int = 0
        # Active working set `W_1`: maps admitted `run_task_id -> reserved context tokens w_a`
        self._active_working_set: dict[str, int] = {}
        self._paused_agents: set[str] = set()
        self._pending_waiters: list[_PendingTurnWaiter] = []
        # Track per-flight metadata `(est_prompt_tok, was_cache_resident)` for `after_llm_response`
        self._inflight_meta: dict[str, list[tuple[int, bool]]] = {}

        self._obs_kv_pct: float = 0.0
        self._ticker_task: asyncio.Task[Any] | None = None
        self._metrics_task: asyncio.Task[Any] | None = None

        # Telemetry counters for strict audit & mechanism attribution
        self.stats: dict[str, Any] = {
            "policy": "DuruPolicy",
            "mode": self.mode,
            "alpha": self.alpha,
            "working_set_budget_ratio": self.working_set_budget_ratio,
            "kv_total_tokens_est": self.kv_total_tokens_est,
            "kv_auto_calibrated": False,
            "tokenizer_backend": self.tok_counter.backend,
            "lut_source": str(self.latency_model.raw.get("source", "calibrated_json")),
            "total_requests_arrived": 0,
            "active_session_fast_continues": 0,
            "normal_budget_admissions": 0,
            "exception_force_admissions": 0,
            "backfill_admissions": 0,
            "tool_phase_pauses": 0,
            "peak_working_set_tokens": 0,
            "prompt_tok_abs_err_sum": 0,
            "prompt_tok_samples": 0,
            "completed_tasks_u_final": {},
            "completed_tasks_s_final": {},
        }
        atexit.register(self._flush_stats_sync)

    @property
    def working_set_budget_tokens(self) -> int:
        return max(8192, int(round(self.kv_total_tokens_est * self.working_set_budget_ratio)))

    @property
    def current_working_set_tokens(self) -> int:
        return sum(self._active_working_set.values())

    def _ensure_loops_locked(self) -> None:
        loop = asyncio.get_running_loop()
        if self._ticker_task is None or self._ticker_task.done():
            self._ticker_task = loop.create_task(self._periodic_ticker())
        if self._metrics_url is not None and (self._metrics_task is None or self._metrics_task.done()):
            self._metrics_task = loop.create_task(self._metrics_poller())

    async def _periodic_ticker(self) -> None:
        while True:
            await asyncio.sleep(self.tick_s)
            async with self._lock:
                now_ns = time.monotonic_ns()
                self.tracker.advance_clock(now_ns)
                if self._pending_waiters:
                    self._admit_candidates_locked(now_ns)

    async def _metrics_poller(self) -> None:
        assert self._metrics_url is not None
        url = self._metrics_url
        while True:
            snap = await asyncio.to_thread(_fetch_vllm_kv_sync, url)
            if snap is not None:
                kv_pct, cap_tok = snap
                async with self._lock:
                    self._obs_kv_pct = kv_pct
                    if cap_tok is not None and cap_tok >= 4096.0:
                        self.kv_total_tokens_est = cap_tok
                        self._kv_auto_calibrated = True
                        self.stats["kv_total_tokens_est"] = cap_tok
                        self.stats["kv_auto_calibrated"] = True
                    if self._pending_waiters:
                        self._admit_candidates_locked(time.monotonic_ns())
            await asyncio.sleep(self.metrics_poll_s)

    def _compute_priority_int_locked(self, rtid: str, ticket_id: int, now_ns: int) -> int:
        if not self.enable_worker_u_ordering:
            # Pure FCFS at worker (`duru_router_only` / `duru_adm_only`)
            return max(1, int(ticket_id))
        st = self.tracker.get_or_register_agent(rtid, now_ns)
        u_bar = self.tracker.compute_u_bar(rtid, now_ns)
        return encode_u_bar_to_vllm_priority(u_bar, st.slot_id)

    def _pause_tool_phase_agents_if_over_budget_locked(self) -> None:
        """Verbatim `Algorithm 1 L283–286`:
        `for each worker j with W_j > B_j: pause smallest-w_a tool-phase agents until W_j <= B_j`
        """
        budget = self.working_set_budget_tokens
        cur_w = self.current_working_set_tokens
        if cur_w <= budget:
            return
        # Tool-phase agents: currently admitted in `_active_working_set` AND have `outstanding_reqs == 0`
        tool_cands: list[tuple[int, str]] = []
        for rtid, w_a in self._active_working_set.items():
            st = self.tracker.get_agent(rtid)
            if st is not None and st.outstanding_reqs == 0:
                tool_cands.append((w_a, rtid))
        # Sort smallest-`w_a` first (`Algorithm 1` L284 verbatim!)
        tool_cands.sort(key=lambda x: (x[0], x[1]))
        for w_a, rtid in tool_cands:
            if cur_w <= budget:
                break
            self._active_working_set.pop(rtid, None)
            self._paused_agents.add(rtid)
            cur_w -= w_a
            self.stats["tool_phase_pauses"] += 1

    def _admit_candidates_locked(self, now_ns: int) -> None:
        """Verbatim `Algorithm 1 AdmitCandidates(A)` with session-grouped parallel branch release."""
        self._pending_waiters = [w for w in self._pending_waiters if not w.cancelled and not w.admitted]
        if not self._pending_waiters:
            return

        self.tracker.advance_clock(now_ns)
        budget = self.working_set_budget_tokens
        cur_w = self.current_working_set_tokens

        # Group pending waiters by root agent `run_task_id` (`a in A`)
        by_agent: dict[str, list[_PendingTurnWaiter]] = {}
        earliest_arr: dict[str, int] = {}
        demand_by_agent: dict[str, int] = {}
        for w in self._pending_waiters:
            by_agent.setdefault(w.run_task_id, []).append(w)
            if w.run_task_id not in earliest_arr or w.arrival_ns < earliest_arr[w.run_task_id]:
                earliest_arr[w.run_task_id] = w.arrival_ns
            # Parallel branches share prefix; count max prompt + small per-branch divergence
            prev = demand_by_agent.get(w.run_task_id, 0)
            if prev == 0:
                demand_by_agent[w.run_task_id] = w.est_prompt_tokens
            else:
                demand_by_agent[w.run_task_id] = max(prev, w.est_prompt_tokens) + max(128, w.est_prompt_tokens // 10)

        if self.enable_router_u_ordering:
            # Decreasing `U_bar_a`, breaking ties by arrival order (`§5.4 L305`)
            ordered_agents = sorted(
                by_agent.keys(),
                key=lambda rtid: (-self.tracker.compute_u_bar(rtid), earliest_arr[rtid]),
            )
        else:
            # FCFS order (`duru_adm_only`)
            ordered_agents = sorted(by_agent.keys(), key=lambda rtid: earliest_arr[rtid])

        higher_deferred = False
        admitted_any = False

        for rtid in ordered_agents:
            w_a = max(64, demand_by_agent[rtid])
            u_bar = self.tracker.compute_u_bar(rtid)
            admit_kind = ""

            # Never leave an empty GPU 100% idle (`cur_w == 0`) even if single giant request > budget
            if (cur_w + w_a <= budget) or (cur_w == 0 and len(self._active_working_set) == 0):
                admit_kind = "backfill" if higher_deferred else "normal"
            elif self.enable_admission_exceptions and (u_bar >= self.alpha):
                admit_kind = "exception"
            else:
                higher_deferred = True
                continue

            # Admit root agent `rtid` and wake all its pending turns/branches
            was_paused = rtid in self._paused_agents
            self._paused_agents.discard(rtid)
            self._active_working_set[rtid] = max(self._active_working_set.get(rtid, 0), w_a)
            cur_w = self.current_working_set_tokens
            if cur_w > self.stats["peak_working_set_tokens"]:
                self.stats["peak_working_set_tokens"] = cur_w

            if admit_kind == "exception":
                self.stats["exception_force_admissions"] += 1
            elif admit_kind == "backfill":
                self.stats["backfill_admissions"] += 1
            else:
                self.stats["normal_budget_admissions"] += 1

            for waiter in by_agent[rtid]:
                waiter.admitted = True
                waiter.admit_reason = admit_kind
                waiter.was_cache_resident = not was_paused and (
                    (self.tracker.get_agent(rtid) is not None)
                    and (self.tracker.get_agent(rtid).completed_turns > 0)  # type: ignore[union-attr]
                )
                waiter.assigned_prio = self._compute_priority_int_locked(rtid, waiter.ticket_id, now_ns)
                waiter.event.set()
            admitted_any = True

        self._pending_waiters = [w for w in self._pending_waiters if not w.admitted and not w.cancelled]

        if admitted_any and self.current_working_set_tokens > budget:
            self._pause_tool_phase_agents_if_over_budget_locked()

    async def on_task_start(self, ctx: TaskContext) -> None:
        now_ns = time.monotonic_ns()
        async with self._lock:
            self._ensure_loops_locked()
            self.tracker.get_or_register_agent(ctx.run_task_id, now_ns)

    async def before_llm_request(
        self,
        ctx: TaskContext,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        now_ns = time.monotonic_ns()
        est_p_tok = self.tok_counter.count_tokens(payload)
        rtid = ctx.run_task_id

        async with self._lock:
            self._ensure_loops_locked()
            self._ticket_seq += 1
            tid = self._ticket_seq
            self.stats["total_requests_arrived"] += 1

            already_admitted = (rtid in self._active_working_set) and (rtid not in self._paused_agents)
            self.tracker.on_request_arrive(
                rtid,
                est_prompt_tokens=est_p_tok,
                cache_resident=already_admitted,
                now_ns=now_ns,
            )

            # Fast path: working-set gate disabled (`duru_sched_only`) OR agent already admitted in active working set
            if (not self.enable_working_set_gate) or already_admitted:
                if self.enable_working_set_gate:
                    self._active_working_set[rtid] = max(self._active_working_set.get(rtid, 0), est_p_tok)
                    cw = self.current_working_set_tokens
                    if cw > self.stats["peak_working_set_tokens"]:
                        self.stats["peak_working_set_tokens"] = cw
                    if cw > self.working_set_budget_tokens:
                        self._pause_tool_phase_agents_if_over_budget_locked()
                self.stats["active_session_fast_continues"] += 1
                prio = self._compute_priority_int_locked(rtid, tid, now_ns)
                self._inflight_meta.setdefault(rtid, []).append((est_p_tok, already_admitted))
                out_payload = dict(payload)
                out_payload["priority"] = prio
                return out_payload, headers

            waiter = _PendingTurnWaiter(
                ticket_id=tid,
                run_task_id=rtid,
                arrival_ns=now_ns,
                est_prompt_tokens=est_p_tok,
            )
            self._pending_waiters.append(waiter)
            self._admit_candidates_locked(now_ns)

            if waiter.admitted:
                self._inflight_meta.setdefault(rtid, []).append((est_p_tok, waiter.was_cache_resident))
                out_payload = dict(payload)
                out_payload["priority"] = waiter.assigned_prio
                return out_payload, headers

        try:
            await waiter.event.wait()
        except BaseException:
            async with self._lock:
                waiter.cancelled = True
                self.tracker.on_request_abort(rtid, time.monotonic_ns())
                self._admit_candidates_locked(time.monotonic_ns())
            raise

        async with self._lock:
            now2 = time.monotonic_ns()
            prio = self._compute_priority_int_locked(rtid, waiter.ticket_id, now2)
            self._inflight_meta.setdefault(rtid, []).append((est_p_tok, waiter.was_cache_resident))

        out_payload = dict(payload)
        out_payload["priority"] = prio
        return out_payload, headers

    async def after_llm_response(self, ctx: TaskContext, record: GatewayRequestRecord) -> None:
        # Always use `time.monotonic_ns()` (never mix `record.gateway_end_ns` wall epoch with monotonic clock!)
        now_ns = time.monotonic_ns()
        rtid = ctx.run_task_id
        p_tok_obs = int(record.prompt_tokens or 0)
        c_tok_obs = int(record.completion_tokens or 0)

        async with self._lock:
            meta_q = self._inflight_meta.get(rtid)
            if meta_q:
                est_p, was_res = meta_q.pop(0)
            else:
                est_p, was_res = p_tok_obs, True

            if p_tok_obs > 0 and est_p > 0:
                self.stats["prompt_tok_abs_err_sum"] += abs(p_tok_obs - est_p)
                self.stats["prompt_tok_samples"] += 1

            eff_p = p_tok_obs if p_tok_obs > 0 else max(32, est_p)
            st = self.tracker.on_request_complete(
                rtid,
                prompt_tokens=eff_p,
                completion_tokens=c_tok_obs,
                was_cache_resident=was_res,
                now_ns=now_ns,
            )

            if rtid in self._active_working_set:
                self._active_working_set[rtid] = max(self._active_working_set[rtid], eff_p + c_tok_obs)
                if st.outstanding_reqs == 0 and self.current_working_set_tokens > self.working_set_budget_tokens:
                    self._pause_tool_phase_agents_if_over_budget_locked()

            if self._pending_waiters:
                self._admit_candidates_locked(now_ns)

    async def on_task_end(self, ctx: TaskContext, status: str) -> None:
        now_ns = time.monotonic_ns()
        rtid = ctx.run_task_id
        async with self._lock:
            self.tracker.advance_clock(now_ns)
            st = self.tracker.get_agent(rtid)
            if st is not None:
                while st.outstanding_reqs > 0:
                    self.tracker.on_request_abort(rtid, now_ns)
                st.finished = True
                self.stats["completed_tasks_u_final"][rtid] = round(self.tracker.compute_u_bar(rtid), 6)
                self.stats["completed_tasks_s_final"][rtid] = round(self.tracker.compute_s_live(rtid), 6)

            self._active_working_set.pop(rtid, None)
            self._paused_agents.discard(rtid)
            self._inflight_meta.pop(rtid, None)

            if self._pending_waiters:
                self._admit_candidates_locked(now_ns)
            self._flush_stats_sync()

    def _flush_stats_sync(self) -> None:
        if not self._stats_path_str:
            return
        try:
            p = Path(self._stats_path_str)
            p.parent.mkdir(parents=True, exist_ok=True)
            out = dict(self.stats)
            n_s = int(out.get("prompt_tok_samples") or 0)
            out["prompt_tok_mae"] = round(float(out["prompt_tok_abs_err_sum"]) / n_s, 2) if n_s > 0 else 0.0
            out["working_set_budget_tokens"] = self.working_set_budget_tokens
            out["updated_epoch"] = time.time()
            tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
            tmp.replace(p)
        except Exception:
            pass
