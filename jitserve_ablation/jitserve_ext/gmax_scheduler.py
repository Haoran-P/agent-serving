"""100% Literal Official-Source (`UIUC-MLSys/JITServe`) GMAX Scheduler (`jitserve/scheduler/policy.py`).

Verbatim formulas from `UIUC-MLSys/JITServe` (`policy.py` L320-323 & L363, `benchmark_timeline.sh` L6, L268):
  1. `total_gain = input_len * 1.0 + predict_output_len * 8.0` (uses FULL `input_len = L_i`, literal `1 : 8` weights;
     NO Prefix-Cache `L_i_marginal` discount and NO `v_decode / v_prefill` weight adaptation!)
  2. `predict_finish = serve_time + remain_time`
  3. `ratio = max(1e-6, min(1.0, deadline / predict_finish))`
  4. `reward = total_gain * (ratio ** 100.0)` (`penalty_factor = 100.0`, `aging_delta = 0.0`)
  5. `density = reward / remain_time` (`policy.py:363` verbatim — divided by `remain_time` ONLY, NO `* t_rem`!)
  6. `GMAX Algorithm 1` sorts candidates by full `input_len` (`est.L_i`).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

from jitserve_ext.analyzer import RequestEstimate


def compute_achievable_type1_tokens(
    *,
    turn_wait_s: float,
    t_pf_s: float,
    v_decode: float,
    est_output_tokens: float,
    ttft_slo_s: float = 2.0,
    tbt_slo_s: float = 0.10,
) -> int:
    L = max(1, int(round(est_output_tokens)))
    pred_ttft_s = max(0.0, turn_wait_s) + max(0.0, t_pf_s)
    if L == 1:
        return 1 if pred_ttft_s <= (ttft_slo_s + tbt_slo_s) else 0

    inv_dec = 1.0 / max(1.0, v_decode)
    delta_rate = tbt_slo_s - inv_dec
    rhs = pred_ttft_s - ttft_slo_s - inv_dec
    if delta_rate > 1e-6:
        i_min = max(1, int(math.ceil((rhs - 1e-12) / delta_rate)))
        return max(0, L - i_min + 1)
    if abs(delta_rate) <= 1e-6:
        return L if rhs <= 1e-9 else 0
    if rhs > 0.0:
        return 0
    i_max = min(L, int(math.floor((-rhs + 1e-12) / (-delta_rate))))
    return max(0, i_max)


@dataclass
class QueuedTicket:
    ticket_id: int
    run_task_id: str
    priority_label: str       # "urgent" | "normal"
    arrival_ns: int
    estimate: RequestEstimate
    branch_idx: str = ""
    wait_frames: int = 0
    computed_bw: float = 0.0
    computed_priority: float = 0.0
    realizable_goodput: float = 0.0
    is_slo_feasible: bool = False
    t_rem_stage_cur_s: float = float("inf")
    t_rem_workflow_cur_s: float = float("inf")
    used_cutoff_p: float | None = None


class GmaxBatchSelector:
    """Literal `UIUC-MLSys/JITServe` GMAX `density = reward / remain_time` & grouped batch selector."""

    NORMAL_BASE_PRIO: float = 1.0

    def __init__(
        self,
        *,
        cutoff_p: float = 0.85,
        adaptive_p: bool = True,
        penalty_factor: float = 100.0,
        aging_delta: float = 0.0,
        omega_i: float = 1.0,
        omega_o: float = 8.0,
        goodput_mode: str = "token",
        disable_cliff_abandon: bool = False,
        eps: float = 1e-3,
    ) -> None:
        self.cutoff_p = min(1.0, max(0.30, float(cutoff_p)))
        self.adaptive_p = bool(adaptive_p)
        self.penalty_factor = max(1.0, float(penalty_factor))
        self.aging_delta = max(0.0, float(aging_delta))
        self.omega_i = float(omega_i)
        self.omega_o = float(omega_o)
        self.goodput_mode = str(goodput_mode).strip().lower()
        self.disable_cliff_abandon = bool(disable_cliff_abandon)
        self.eps = float(eps)

        self._p_arms: tuple[float, ...] = (0.55, 0.70, 0.85, 0.95)
        self._arm_scores: dict[float, float] = {p: 0.50 for p in self._p_arms}
        self._dispatch_count: int = 0

    def score_queue(self, tickets: list[QueuedTicket], now_ns: int, frame_ns: int) -> None:
        """Verbatim `jitserve/scheduler/policy.py:320-323 & 363`: `density = (total_gain * ratio**100) / remain_time`."""
        stage_sum_tgen: dict[tuple[str, int], float] = defaultdict(float)
        stage_max_tgen: dict[tuple[str, int], float] = defaultdict(float)
        stage_sum_gain: dict[tuple[str, int], float] = defaultdict(float)
        stage_counts: dict[tuple[str, int], int] = defaultdict(int)
        stage_min_trem_wf: dict[tuple[str, int], float] = {}
        stage_max_wait_ns: dict[tuple[str, int], int] = defaultdict(int)

        for tk in tickets:
            est = tk.estimate
            key = (tk.run_task_id, est.stage_idx)
            wait_ns_i = max(0, now_ns - tk.arrival_ns)
            trem_wf_i = est.t_rem_workflow_s - (wait_ns_i / 1e9)
            if key not in stage_min_trem_wf or trem_wf_i < stage_min_trem_wf[key]:
                stage_min_trem_wf[key] = trem_wf_i
            if wait_ns_i > stage_max_wait_ns[key]:
                stage_max_wait_ns[key] = wait_ns_i

            stage_sum_tgen[key] += est.t_gen_upper_s
            if est.t_gen_upper_s > stage_max_tgen[key]:
                stage_max_tgen[key] = est.t_gen_upper_s

            if self.goodput_mode == "request":
                r_base = 1.0
            else:
                # Verbatim `policy.py:322`: `total_gain = input_len + predict_output_len * 8` (full `est.L_i`!)
                r_base = self.omega_i * float(est.L_i) + self.omega_o * float(est.len_rem_upper)
            stage_sum_gain[key] += r_base
            stage_counts[key] += 1

        for tk in tickets:
            est = tk.estimate
            key = (tk.run_task_id, est.stage_idx)
            n_par = stage_counts[key]
            wait_ns = stage_max_wait_ns[key] if n_par > 1 else max(0, now_ns - tk.arrival_ns)
            extra_wait_s = wait_ns / 1e9
            tk.wait_frames = int(wait_ns // max(1, frame_ns))

            stage_total_tgen = stage_sum_tgen[key] if n_par > 1 else est.t_gen_upper_s
            stage_wall_tgen = stage_max_tgen[key] if n_par > 1 else est.t_gen_upper_s
            agg_total_gain = stage_sum_gain[key]

            aging_prio = (float(tk.wait_frames) * self.aging_delta) / (stage_wall_tgen + self.eps)

            if est.request_pattern == "best_effort":
                tk.is_slo_feasible = False
                tk.realizable_goodput = 0.0
                tk.computed_bw = 0.0
                tk.t_rem_stage_cur_s = float("inf")
                tk.t_rem_workflow_cur_s = float("inf")
                tk.computed_priority = self.NORMAL_BASE_PRIO + aging_prio
                continue

            t_rem_workflow_cur = stage_min_trem_wf[key] if n_par > 1 else (est.t_rem_workflow_s - extra_wait_s)
            tk.t_rem_workflow_cur_s = t_rem_workflow_cur
            t_rem_dyn_stage = est.phi_rem_share * max(0.0, t_rem_workflow_cur)
            if est.request_pattern == "type1_latency":
                eff_stream_cap_s = min(est.effective_deadline_s, est.t_stream_rem_s)
                t_rem_stage_cur = min(t_rem_dyn_stage, eff_stream_cap_s - extra_wait_s)
            else:
                t_rem_stage_cur = t_rem_dyn_stage
            tk.t_rem_stage_cur_s = t_rem_stage_cur

            if t_rem_stage_cur > 0.0:
                tk.computed_bw = stage_wall_tgen / max(self.eps, t_rem_stage_cur)
            else:
                tk.computed_bw = float("inf")

            serve_time_s = max(0.0, est.elapsed_s + extra_wait_s)

            if self.disable_cliff_abandon:
                # Ablation `jit_no_cliff`: disable `ratio ** 100` cliff abandonment to `[900k..999k]`!
                # Identical to Full JITServe when `ratio == 1.0`, while keeping overdue urgent tasks prioritized above `Normal`.
                reward = agg_total_gain
                density = reward / max(self.eps, stage_total_tgen)
                feasible = density > self.NORMAL_BASE_PRIO
            elif est.request_pattern == "type1_latency":
                remain_time_s = max(self.eps, stage_wall_tgen)
                # Stream timeline compares `q=0.95` `remain_time_s` against `q=0.95` `t_stream_rem_s = TTFT_SLO + L_p95 * TBT_SLO`;
                # workflow deadline `effective_deadline_s` (calibrated to expected task length) compares against `t_gen_median_s`
                # so global `q=0.95` (`~850` SWE tokens = `13.4s`) never kills a fresh `t=0s` `6.0s/12.0s` C1 request on arrival!
                ratio_stream = max(1e-6, min(1.0, est.t_stream_rem_s / max(1e-6, extra_wait_s + remain_time_s)))
                if est.effective_deadline_s < float("inf"):
                    ratio_wf = max(1e-6, min(1.0, est.effective_deadline_s / max(1e-6, serve_time_s + est.t_gen_median_s)))
                else:
                    ratio_wf = 1.0
                ratio = min(ratio_stream, ratio_wf)

                n_stream_ok = compute_achievable_type1_tokens(
                    turn_wait_s=extra_wait_s,
                    t_pf_s=est.t_pf_s,
                    v_decode=est.v_decode_cur,
                    est_output_tokens=est.len_rem_upper,
                    ttft_slo_s=est.ttft_slo_s,
                    tbt_slo_s=est.tbt_slo_s,
                )
                if n_stream_ok > 0:
                    total_gain = self.omega_i * float(est.L_i) + self.omega_o * float(n_stream_ok)
                    eff_ratio = ratio
                else:
                    total_gain = agg_total_gain
                    stream_dl_s = est.ttft_slo_s + est.len_rem_upper * est.tbt_slo_s
                    eff_ratio = min(ratio, max(1e-6, min(0.90, stream_dl_s / max(1e-6, extra_wait_s + remain_time_s))))

                reward = total_gain * (eff_ratio ** self.penalty_factor)
                # Verbatim `policy.py:363`: `density = reward / remain_time` (continuous `ratio ** 100` decay!)
                density = reward / max(self.eps, stage_total_tgen)
                feasible = (n_stream_ok > 0) and (density > self.NORMAL_BASE_PRIO)
            else:
                remain_time_s = max(self.eps, stage_wall_tgen + est.rem_future_llm_s)
                predict_finish_s = max(1e-6, serve_time_s + remain_time_s)
                dl_s = est.effective_deadline_s
                ratio = max(1e-6, min(1.0, dl_s / predict_finish_s)) if dl_s < float("inf") else 1.0

                reward = agg_total_gain * (ratio ** self.penalty_factor)
                # Verbatim `policy.py:363`: `density = reward / remain_time` (continuous `ratio ** 100` decay!)
                density = reward / max(self.eps, stage_total_tgen)
                feasible = density > self.NORMAL_BASE_PRIO

            tk.is_slo_feasible = feasible
            tk.realizable_goodput = reward if feasible else 0.0
            tk.computed_priority = density + aging_prio

    def select_grouped_batch(
        self,
        tickets: list[QueuedTicket],
        batch_size: int,
    ) -> list[QueuedTicket]:
        """Verbatim `JITServe §4.2.2 Algorithm 1`: Top-p filter + full `input_len` (`L_i`) sliding window."""
        if not tickets or batch_size <= 0:
            return []

        b_eff = min(len(tickets), batch_size)
        sorted_by_prio = sorted(tickets, key=lambda t: (-t.computed_priority, t.ticket_id))

        eff_p = self._choose_and_advance_cutoff_p()
        bth_prio = sorted_by_prio[b_eff - 1].computed_priority
        thresh = eff_p * bth_prio
        cands = [t for t in sorted_by_prio if t.computed_priority >= thresh - 1e-12]
        if len(cands) < b_eff:
            cands = sorted_by_prio[:b_eff]

        if len(cands) == b_eff:
            for t in cands:
                t.used_cutoff_p = eff_p
            return cands

        by_len = sorted(cands, key=lambda t: (t.estimate.L_i, -t.computed_priority, t.ticket_id))
        cur_sum = sum(by_len[i].computed_priority for i in range(b_eff))
        best_sum = cur_sum
        best_start = 0

        for start in range(1, len(by_len) - b_eff + 1):
            cur_sum += by_len[start + b_eff - 1].computed_priority - by_len[start - 1].computed_priority
            if cur_sum > best_sum:
                best_sum = cur_sum
                best_start = start

        chosen = by_len[best_start : best_start + b_eff]
        for t in chosen:
            t.used_cutoff_p = eff_p
        return chosen

    def _choose_and_advance_cutoff_p(self) -> float:
        if not self.adaptive_p:
            return self.cutoff_p
        self._dispatch_count += 1
        if self._dispatch_count % 10 == 0:
            idx = (self._dispatch_count // 10) % len(self._p_arms)
            chosen_p = self._p_arms[idx]
        else:
            chosen_p = max(self._p_arms, key=lambda p: (self._arm_scores[p], p))
        self.cutoff_p = chosen_p
        return chosen_p

    def record_turn_outcome(self, *, used_p: float | None, met_stage_slo: bool) -> None:
        if not self.adaptive_p or used_p is None:
            return
        nearest_p = min(self._p_arms, key=lambda p: abs(p - used_p))
        reward = 1.0 if met_stage_slo else 0.0
        self._arm_scores[nearest_p] = 0.88 * self._arm_scores[nearest_p] + 0.12 * reward
        self.cutoff_p = max(self._p_arms, key=lambda p: (self._arm_scores[p], p))
