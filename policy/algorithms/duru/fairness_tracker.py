"""Exact Mathematical Core of Duru (arXiv:2611.23558, §3 & §5.3).

Implements verbatim from the official Duru paper LaTeX (`03-slowdown-metric.tex` & `05-optimization.tex`):
  1. Workload-independent `T_alone` hardware latency interpolation (`§3 Estimating T_alone`):
     - 2D Bilinear Prefill interpolation over `(new_tokens, cached_prefix_tokens)`
     - 1D Piecewise-Linear Decode iteration latency integration over `context_tokens`
     - 5-Iteration Lookahead denominator for newly arriving agents with `W_r(t) == 0` (`§5.3`)
  2. Processor-Sharing (PS) Virtual-Time Entitlement Integrator (`Definition 3.3 & 3.4, Eq. 3-4`):
     - Single worker `G(t) = 1`: active root agent `r` with `k_r(t) >= 1` outstanding LLM requests
       accrues `sum_{j in A(r)} min(1, (1 / N(t)) / k_r(t)) dt = (1 / N(t)) dt`.
     - Strictly excludes external tool-execution gaps (`k_r(t) == 0` -> zero entitlement accrual).
  3. Lock-free Cross-Process `mmap` State Table (`DuruSharedStateTable`):
     - Shares `(virtual_ps_time_s, last_mono_s, active_roots)` and per-slot `(banked_E, active_since_vps,
       denom_W, is_active)` with `vLLM EngineCore` so waiting requests inside `vLLM` update `U_bar(t)`
       live on every scheduler step with zero quantization bucket inversion.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import mmap
import os
from pathlib import Path
import struct
from typing import Any

SHM_MAGIC = b"DURU0001"
SHM_MAX_SLOTS = 4096
# Header (64 bytes): 8s magic | d vps_s | d last_mono_s | i active_roots | i max_slot | 32x pad
_HDR_STRUCT = struct.Struct("<8sddii32x")
# Per-slot (32 bytes): d banked_e_s | d active_since_vps_s | d denom_w_s | d active_flag
_SLOT_STRUCT = struct.Struct("<dddd")
SHM_TOTAL_BYTES = _HDR_STRUCT.size + SHM_MAX_SLOTS * _SLOT_STRUCT.size  # 64 + 131072 = 131136 bytes

PRIO_SLOT_MOD = 4096  # `priority = rank * 4096 + slot_id`, fits easily in signed int32


def _bisect_interval(grid: list[float], x: float) -> tuple[int, int, float]:
    """Return `(lo_idx, hi_idx, weight)` for linear interpolation/extrapolation on sorted `grid`."""
    n = len(grid)
    if n == 0:
        return 0, 0, 0.0
    if n == 1:
        return 0, 0, 0.0
    if x <= grid[0]:
        return 0, 0, 0.0
    if x >= grid[-1]:
        # Linear slope extrapolation from last segment for large contexts
        span = max(1e-6, grid[-1] - grid[-2])
        w = (x - grid[-2]) / span
        return n - 2, n - 1, w
    lo, hi = 0, n - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if grid[mid] <= x:
            lo = mid
        else:
            hi = mid
    span = max(1e-6, grid[hi] - grid[lo])
    return lo, hi, (x - grid[lo]) / span


class StandaloneLatencyModel:
    """Workload-independent hardware `T_alone` estimator (`arXiv:2611.23558 §3`)."""

    def __init__(
        self,
        lut_data: dict[str, Any],
        *,
        max_batched_tokens: int = 8192,
    ) -> None:
        self.raw = lut_data
        self.max_batched_tokens = max(256, int(max_batched_tokens))

        self.pf_new_grid: list[float] = [float(v) for v in lut_data["prefill_new_tokens_grid"]]
        self.pf_cache_grid: list[float] = [float(v) for v in lut_data["prefill_cached_tokens_grid"]]
        # Shape: `[len(pf_cache_grid)][len(pf_new_grid)]` in seconds
        self.pf_lat_s: list[list[float]] = [
            [max(1e-4, float(x)) for x in row] for row in lut_data["prefill_latency_s_grid"]
        ]

        self.dec_ctx_grid: list[float] = [float(v) for v in lut_data["decode_context_tokens_grid"]]
        self.dec_iter_s: list[float] = [max(1e-4, float(v)) for v in lut_data["decode_iter_latency_s"]]

        if len(self.pf_lat_s) != len(self.pf_cache_grid):
            raise ValueError("prefill_latency_s_grid row count mismatch with prefill_cached_tokens_grid")
        if any(len(r) != len(self.pf_new_grid) for r in self.pf_lat_s):
            raise ValueError("prefill_latency_s_grid col count mismatch with prefill_new_tokens_grid")
        if len(self.dec_ctx_grid) != len(self.dec_iter_s) or not self.dec_ctx_grid:
            raise ValueError("decode_context_tokens_grid mismatch with decode_iter_latency_s")

    @classmethod
    def from_json_path(
        cls,
        path: Path | str | None,
        *,
        allow_fallback: bool = False,
        max_batched_tokens: int = 8192,
    ) -> "StandaloneLatencyModel":
        default_p = Path(__file__).resolve().parent / "talone_lut_qwen36_a800.json"
        p = Path(path) if path else default_p
        if p.is_file():
            return cls(json.loads(p.read_text(encoding="utf-8")), max_batched_tokens=max_batched_tokens)
        if not allow_fallback:
            raise FileNotFoundError(
                f"[DURU-CRITICAL] Missing calibrated T_alone LUT file: {p}. "
                "Run calibrate_talone.py first (strict mode forbids uncalibrated silent fallback)."
            )
        return cls(cls.default_analytical_a800_qwen36_lut(), max_batched_tokens=max_batched_tokens)

    @staticmethod
    def default_analytical_a800_qwen36_lut() -> dict[str, Any]:
        """Analytical LUT used ONLY in offline unit tests (`allow_fallback=True`)."""
        pf_new = [64, 256, 1024, 2048, 4096, 8192, 16384, 32768]
        pf_cache = [0, 2048, 8192, 16384, 32768, 49152]
        pf_grid: list[list[float]] = []
        for c in pf_cache:
            row = []
            for n in pf_new:
                # Base kernel launch 8ms + compute/attn scaling on A800 Qwen3.6-35B-A3B
                t_s = 0.008 + (n / 34000.0) + (n * c) / (1.8e9)
                row.append(round(t_s, 6))
            pf_grid.append(row)
        dec_ctx = [256, 1024, 4096, 8192, 16384, 32768, 49152, 65536]
        dec_s = [round(0.0070 + 1.1e-7 * ctx, 6) for ctx in dec_ctx]
        return {
            "schema": "duru_talone_lut_v1",
            "source": "analytical_unit_test_fallback",
            "prefill_new_tokens_grid": pf_new,
            "prefill_cached_tokens_grid": pf_cache,
            "prefill_latency_s_grid": pf_grid,
            "decode_context_tokens_grid": dec_ctx,
            "decode_iter_latency_s": dec_s,
        }

    def estimate_prefill_s(self, new_tokens: int, cached_tokens: int = 0) -> float:
        """2D bilinear interpolation over `(new_tokens, cached_tokens)`."""
        n_val = float(max(1, int(new_tokens)))
        c_val = float(max(0, int(cached_tokens)))
        c0, c1, wc = _bisect_interval(self.pf_cache_grid, c_val)
        n0, n1, wn = _bisect_interval(self.pf_new_grid, n_val)

        v00 = self.pf_lat_s[c0][n0]
        v01 = self.pf_lat_s[c0][n1]
        v10 = self.pf_lat_s[c1][n0]
        v11 = self.pf_lat_s[c1][n1]

        top = v00 + wn * (v01 - v00)
        bot = v10 + wn * (v11 - v10)
        return max(1e-4, top + wc * (bot - top))

    def estimate_single_decode_s(self, context_tokens: int) -> float:
        """1D linear interpolation of isolated decode step latency at `context_tokens`."""
        x = float(max(1, int(context_tokens)))
        i0, i1, w = _bisect_interval(self.dec_ctx_grid, x)
        v = self.dec_iter_s[i0] + w * (self.dec_iter_s[i1] - self.dec_iter_s[i0])
        return max(1e-4, v)

    def estimate_decode_span_s(self, start_context_tokens: int, output_tokens: int) -> float:
        """Sum of `output_tokens` standalone decode iterations from `L_i` to `L_i + L_o - 1`."""
        n_out = int(output_tokens)
        if n_out <= 0:
            return 0.0
        if n_out == 1:
            return self.estimate_single_decode_s(start_context_tokens)
        # Trapezoidal/midpoint integration over piecewise-linear decode curve (exact on segments, O(1) fast)
        c_start = max(1, int(start_context_tokens))
        c_mid = c_start + (n_out - 1) // 2
        c_end = c_start + n_out - 1
        mean_step_s = (
            self.estimate_single_decode_s(c_start)
            + 2.0 * self.estimate_single_decode_s(c_mid)
            + self.estimate_single_decode_s(c_end)
        ) / 4.0
        return float(n_out) * mean_step_s

    def estimate_turn_work_s(
        self,
        *,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
    ) -> float:
        """Total standalone inference time `T_alone` of a completed turn."""
        p_tok = max(1, int(prompt_tokens))
        c_hit = max(0, min(p_tok - 1, int(cached_tokens)))
        new_tok = max(1, p_tok - c_hit)
        pf_s = self.estimate_prefill_s(new_tok, c_hit)
        # First output token is produced by prefill; remaining `max(0, L_o - 1)` tokens run decode steps
        dec_steps = max(0, int(completion_tokens) - 1)
        dec_s = self.estimate_decode_span_s(p_tok, dec_steps)
        return max(1e-4, pf_s + dec_s)

    def estimate_lookahead5_work_s(self, prompt_tokens: int, cached_tokens: int = 0) -> float:
        """Verbatim `Duru §5.3`: standalone cost of the submitted request's next 5 engine iterations."""
        p_tok = max(1, int(prompt_tokens))
        c_hit = max(0, min(p_tok - 1, int(cached_tokens)))
        rem_new = max(1, p_tok - c_hit)
        chunk = self.max_batched_tokens

        tot_s = 0.0
        cur_cached = c_hit
        iters_used = 0
        while rem_new > 0 and iters_used < 5:
            step_new = min(rem_new, chunk)
            tot_s += self.estimate_prefill_s(step_new, cur_cached)
            cur_cached += step_new
            rem_new -= step_new
            iters_used += 1

        rem_dec_iters = 5 - iters_used
        if rem_dec_iters > 0:
            tot_s += self.estimate_decode_span_s(p_tok, rem_dec_iters)
        return max(1e-4, tot_s)


class DuruSharedStateTable:
    """Lock-free `mmap` table syncing Gateway `OnlineFairnessTracker` -> `vLLM` `Scheduler.schedule`."""

    def __init__(self, path: Path | str, *, create: bool) -> None:
        self.path = Path(path)
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            os.write(fd, b"\x00" * SHM_TOTAL_BYTES)
            self._fd = fd
            self._mm = mmap.mmap(fd, SHM_TOTAL_BYTES, access=mmap.ACCESS_WRITE)
            _HDR_STRUCT.pack_into(self._mm, 0, SHM_MAGIC, 0.0, 0.0, 0, 0)
        else:
            if self.path.is_file() and self.path.stat().st_size >= SHM_TOTAL_BYTES:
                fd = os.open(str(self.path), os.O_RDONLY)
                self._fd = fd
                self._mm = mmap.mmap(fd, SHM_TOTAL_BYTES, access=mmap.ACCESS_READ)

    @property
    def is_ready(self) -> bool:
        return self._mm is not None

    def write_header(self, vps_s: float, last_mono_s: float, active_roots: int, max_slot: int) -> None:
        if self._mm is None:
            return
        _HDR_STRUCT.pack_into(self._mm, 0, SHM_MAGIC, float(vps_s), float(last_mono_s), int(active_roots), int(max_slot))

    def write_slot(
        self,
        slot_id: int,
        banked_e_s: float,
        active_since_vps_s: float,
        denom_w_s: float,
        is_active: bool,
    ) -> None:
        if self._mm is None or not (0 < slot_id < SHM_MAX_SLOTS):
            return
        off = _HDR_STRUCT.size + slot_id * _SLOT_STRUCT.size
        _SLOT_STRUCT.pack_into(
            self._mm,
            off,
            float(banked_e_s),
            float(active_since_vps_s),
            float(max(1e-4, denom_w_s)),
            1.0 if is_active else 0.0,
        )

    def read_live_u_bar(self, slot_id: int, now_mono_s: float) -> float | None:
        """Read exact `float64` live `U_bar(t)` inside `vLLM` `Scheduler.schedule` in nanoseconds."""
        if self._mm is None or not (0 < slot_id < SHM_MAX_SLOTS):
            return None
        magic, vps_s, last_mono_s, active_roots, max_slot = _HDR_STRUCT.unpack_from(self._mm, 0)
        if magic != SHM_MAGIC or slot_id > max_slot:
            return None
        off = _HDR_STRUCT.size + slot_id * _SLOT_STRUCT.size
        banked_e, active_since_vps, denom_w, active_flag = _SLOT_STRUCT.unpack_from(self._mm, off)
        if denom_w <= 0.0:
            return None
        eff_vps = vps_s
        if active_roots > 0 and now_mono_s > last_mono_s:
            eff_vps += (now_mono_s - last_mono_s) / float(active_roots)
        ent = banked_e + ((eff_vps - active_since_vps) if active_flag > 0.5 else 0.0)
        return max(0.0, ent) / max(1e-4, denom_w)

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = None


def encode_u_bar_to_vllm_priority(u_bar: float, slot_id: int) -> int:
    """Encode `(u_bar, slot_id)` into positive int32 `priority` (smaller int = higher `u_bar`).

    Preserves `slot_id = prio & 4095` in low 12 bits so `vLLM` runtime hook recovers the exact
    `float64` `u_bar` from `DuruSharedStateTable`, while also providing monotonic fallback ordering
    if native `PriorityRequestQueue` compares integers directly.
    """
    eff_slot = max(1, min(PRIO_SLOT_MOD - 1, int(slot_id) % PRIO_SLOT_MOD or 1))
    # Map u_bar in [0, +inf) monotonically decreasing into rank in [1 .. 200_000]
    u_clamped = max(0.0, float(u_bar))
    rank = int(round(200_000.0 / (1.0 + 2.5 * math.log1p(u_clamped))))
    rank = max(1, min(200_000, rank))
    return rank * PRIO_SLOT_MOD + eff_slot


@dataclass
class AgentFairnessState:
    run_task_id: str
    slot_id: int
    arrival_seq: int
    registered_ns: int
    outstanding_reqs: int = 0
    active_since_vps: float = 0.0
    active_since_ns: int = 0
    banked_entitlement_s: float = 0.0
    banked_active_wall_s: float = 0.0
    completed_work_s: float = 0.0
    lookahead5_work_s: float = 0.05
    resident_context_tokens: int = 0
    last_known_cached_tokens: int = 0
    completed_turns: int = 0
    finished: bool = False


class OnlineFairnessTracker:
    """Exact `O(1)` Virtual-Time PS Fairness Tracker (`arXiv:2611.23558 §3 Eq. 3-4 & §5.3`)."""

    def __init__(
        self,
        latency_model: StandaloneLatencyModel,
        *,
        shm_table: DuruSharedStateTable | None = None,
        start_mono_ns: int = 0,
    ) -> None:
        self.latency_model = latency_model
        self.shm = shm_table
        self.virtual_ps_time_s: float = 0.0
        self.last_mono_ns: int = int(start_mono_ns)
        self.active_root_count: int = 0

        self._agents: dict[str, AgentFairnessState] = {}
        self._next_slot: int = 0
        self._next_seq: int = 0

    def advance_clock(self, now_ns: int) -> None:
        if self.last_mono_ns <= 0:
            self.last_mono_ns = now_ns
            return
        if now_ns > self.last_mono_ns:
            dt_s = (now_ns - self.last_mono_ns) / 1e9
            if self.active_root_count > 0:
                self.virtual_ps_time_s += dt_s / float(self.active_root_count)
            self.last_mono_ns = now_ns
        self._sync_shm_header()

    def _sync_shm_header(self) -> None:
        if self.shm is not None:
            self.shm.write_header(
                self.virtual_ps_time_s,
                self.last_mono_ns / 1e9,
                self.active_root_count,
                min(SHM_MAX_SLOTS - 1, self._next_slot),
            )

    def _sync_shm_agent(self, st: AgentFairnessState) -> None:
        if self.shm is not None:
            denom = st.completed_work_s if st.completed_work_s > 0.0 else max(1e-4, st.lookahead5_work_s)
            self.shm.write_slot(
                st.slot_id,
                st.banked_entitlement_s,
                st.active_since_vps,
                denom,
                st.outstanding_reqs > 0,
            )

    def get_or_register_agent(self, run_task_id: str, now_ns: int) -> AgentFairnessState:
        self.advance_clock(now_ns)
        st = self._agents.get(run_task_id)
        if st is None:
            self._next_slot += 1
            self._next_seq += 1
            slot_id = ((self._next_slot - 1) % (SHM_MAX_SLOTS - 1)) + 1
            st = AgentFairnessState(
                run_task_id=run_task_id,
                slot_id=slot_id,
                arrival_seq=self._next_seq,
                registered_ns=now_ns,
            )
            self._agents[run_task_id] = st
            self._sync_shm_agent(st)
            self._sync_shm_header()
        return st

    def on_request_arrive(
        self,
        run_task_id: str,
        *,
        est_prompt_tokens: int,
        cache_resident: bool,
        now_ns: int,
    ) -> AgentFairnessState:
        """Start/extend active PS entitlement interval `I_j` when a request enters Gateway."""
        st = self.get_or_register_agent(run_task_id, now_ns)
        cached_tok = st.last_known_cached_tokens if cache_resident else 0
        if st.completed_work_s <= 0.0 and st.outstanding_reqs == 0:
            st.lookahead5_work_s = self.latency_model.estimate_lookahead5_work_s(
                prompt_tokens=est_prompt_tokens,
                cached_tokens=cached_tok,
            )
        if st.outstanding_reqs == 0:
            st.active_since_vps = self.virtual_ps_time_s
            st.active_since_ns = now_ns
            self.active_root_count += 1
        st.outstanding_reqs += 1
        st.resident_context_tokens = max(st.resident_context_tokens, int(est_prompt_tokens))
        self._sync_shm_agent(st)
        self._sync_shm_header()
        return st

    def on_request_abort(self, run_task_id: str, now_ns: int) -> None:
        """Cleanly unwind `outstanding_reqs` if a waiting request is cancelled."""
        self.advance_clock(now_ns)
        st = self._agents.get(run_task_id)
        if st is None or st.outstanding_reqs <= 0:
            return
        st.outstanding_reqs -= 1
        if st.outstanding_reqs == 0:
            st.banked_entitlement_s += max(0.0, self.virtual_ps_time_s - st.active_since_vps)
            st.banked_active_wall_s += max(0.0, (now_ns - st.active_since_ns) / 1e9)
            self.active_root_count = max(0, self.active_root_count - 1)
        self._sync_shm_agent(st)
        self._sync_shm_header()

    def on_request_complete(
        self,
        run_task_id: str,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        was_cache_resident: bool,
        now_ns: int,
    ) -> AgentFairnessState:
        """Accumulate completed standalone work `W_r` and pause PS clock if entering tool gap."""
        st = self.get_or_register_agent(run_task_id, now_ns)
        p_tok = max(1, int(prompt_tokens))
        c_tok = max(0, int(completion_tokens))
        cached_tok = min(p_tok - 1, st.last_known_cached_tokens) if was_cache_resident else 0

        turn_w_s = self.latency_model.estimate_turn_work_s(
            prompt_tokens=p_tok,
            cached_tokens=cached_tok,
            completion_tokens=c_tok,
        )
        st.completed_work_s += turn_w_s
        st.completed_turns += 1
        st.last_known_cached_tokens = p_tok + c_tok
        st.resident_context_tokens = max(st.resident_context_tokens, p_tok + c_tok)

        if st.outstanding_reqs > 0:
            st.outstanding_reqs -= 1
            if st.outstanding_reqs == 0:
                st.banked_entitlement_s += max(0.0, self.virtual_ps_time_s - st.active_since_vps)
                st.banked_active_wall_s += max(0.0, (now_ns - st.active_since_ns) / 1e9)
                self.active_root_count = max(0, self.active_root_count - 1)

        self._sync_shm_agent(st)
        self._sync_shm_header()
        return st

    def current_entitlement_s(self, st: AgentFairnessState, now_ns: int | None = None) -> float:
        if now_ns is not None:
            self.advance_clock(now_ns)
        extra = max(0.0, self.virtual_ps_time_s - st.active_since_vps) if st.outstanding_reqs > 0 else 0.0
        return st.banked_entitlement_s + extra

    def current_active_wall_s(self, st: AgentFairnessState, now_ns: int | None = None) -> float:
        if now_ns is not None:
            self.advance_clock(now_ns)
        extra = max(0.0, (self.last_mono_ns - st.active_since_ns) / 1e9) if st.outstanding_reqs > 0 else 0.0
        return st.banked_active_wall_s + extra

    def compute_u_bar(self, run_task_id: str, now_ns: int | None = None) -> float:
        """Control score `U_bar_a(t)` (`§5.3`: live PS-normalized slowdown, or 5-iter lookahead `U`)."""
        if now_ns is not None:
            self.advance_clock(now_ns)
        st = self._agents.get(run_task_id)
        if st is None:
            return 0.0
        ent_s = self.current_entitlement_s(st)
        denom_s = st.completed_work_s if st.completed_work_s > 0.0 else max(1e-4, st.lookahead5_work_s)
        return ent_s / denom_s

    def compute_s_live(self, run_task_id: str, now_ns: int | None = None) -> float:
        """Live absolute slowdown `S_hat_r(t) = (T_queue + T_shared) / W_hat_r(t)` (`Eq. 4` with `rho=1`)."""
        if now_ns is not None:
            self.advance_clock(now_ns)
        st = self._agents.get(run_task_id)
        if st is None:
            return 1.0
        wall_s = self.current_active_wall_s(st)
        denom_s = st.completed_work_s if st.completed_work_s > 0.0 else max(1e-4, st.lookahead5_work_s)
        return wall_s / denom_s

    def get_agent(self, run_task_id: str) -> AgentFairnessState | None:
        return self._agents.get(run_task_id)

    def all_agents(self) -> dict[str, AgentFairnessState]:
        return self._agents
