"""100% Literal Official-Source (`UIUC-MLSys/JITServe`) Pure-LLM Request Analyzer + SLO Tracker.

Aligned verbatim with `jitserve/request_analyzer/prediction.py` & `jitserve/scheduler/slo_tracker.py`:
  1. **Fixed `q = 0.95` QRF Quantile (`prediction.py:34`)**: Zero cross-turn `0.90 -> 0.65` relaxation!
  2. **Full `input_len` (`L_i`) Without Prefix-Cache Marginal Discount**: Official `JITServe` estimates
     prefill time and token gain from full `prompt_len` (`L_i`), with zero `0.85 * prev_prompt_tokens`
     Prefix-Cache subtraction!
  3. **Zero 6-Family Oracle & Zero External Sandbox Tool-Time `tool_s`**.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

from jitserve_ext.offline_calibration import LEAF_QUANTILES, make_qrf_feature_vector


def estimate_payload_input_tokens(payload: dict[str, Any]) -> int:
    tot_chars = 0
    msgs = payload.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            tot_chars += 16
            c = m.get("content")
            if isinstance(c, str):
                tot_chars += len(c)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        tot_chars += len(part["text"])
            tcs = m.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if isinstance(tc, dict):
                        fn = tc.get("function") or {}
                        tot_chars += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or "")) + 20
    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        for t in tools:
            tot_chars += len(json.dumps(t, ensure_ascii=False))
    return max(32, int(round(tot_chars / 3.55)) + 24)


@dataclass
class StageObservation:
    L_i: int
    L_o: int
    branch_k: int = 1


@dataclass
class TaskRuntimeProfile:
    run_task_id: str
    priority: str
    submitted_ns: int
    explicit_deadline_s: float | None
    logical_stage: int = 0
    active_stage_branches: int = 0
    active_stage_start_ns: int = 0
    last_prompt_tokens: int = 0
    last_output_tokens: int = 0
    attained_input_tokens: int = 0
    attained_output_tokens: int = 0
    history: list[StageObservation] = field(default_factory=list)


@dataclass
class RequestEstimate:
    request_pattern: str        # "type1_latency" | "type2_deadline" | "type3_compound" | "best_effort"
    stage_idx: int
    L_i: int
    L_i_marginal: int           # Equal to full `L_i` in literal official mode (zero prefix-cache discount!)
    len_rem_upper: float
    len_rem_median: float
    t_pf_s: float
    t_gen_upper_s: float
    t_gen_median_s: float
    rem_future_llm_s: float
    effective_deadline_s: float
    stage_subdeadline_s: float
    phi_stage: float
    phi_rem_share: float
    elapsed_s: float
    t_rem_s: float
    t_rem_workflow_s: float
    t_stream_rem_s: float
    omega_i_compute: float
    v_decode_cur: float
    ttft_slo_s: float
    tbt_slo_s: float
    is_branched: bool


class RequestAnalyzer:
    """Literal `UIUC-MLSys/JITServe` Request Analyzer (`fixed q = 0.95`, full `L_i`, clean SLO Tracker)."""

    def __init__(
        self,
        priors_path: Path | str | None = None,
        *,
        effective_batch_concurrency: float = 32.0,
        fixed_quantile: float = 0.95,
        ttft_slo_s: float = 2.0,
        tbt_slo_s: float = 0.10,
        default_stage_e2el_slo_s: float = 20.0,
        enable_slo_tracker: bool = True,
        disable_qrf: bool = False,
        disable_pattern_graph: bool = False,
    ) -> None:
        default_p = Path(__file__).resolve().parent / "priors_qwen36_vanilla.json"
        p = Path(priors_path) if priors_path else default_p
        if p.is_file():
            self.priors = json.loads(p.read_text(encoding="utf-8"))
        else:
            self.priors = {
                "leaf_quantiles_grid": LEAF_QUANTILES,
                "v_prefill_tok_s": 18000.0,
                "v_decode_solo_tok_s": 135.0,
                "qrf_trees": [],
                "pattern_graphs_global": [],
            }

        self.q_grid: list[float] = list(self.priors.get("leaf_quantiles_grid") or LEAF_QUANTILES)
        self.qrf_trees: list[dict[str, Any]] = list(self.priors.get("qrf_trees") or [])
        self.v_prefill: float = max(2000.0, float(self.priors.get("v_prefill_tok_s") or 18000.0))
        self.solo_decode: float = max(25.0, float(self.priors.get("v_decode_solo_tok_s") or 135.0))
        self.v_decode: float = max(16.0, self.solo_decode / (1.0 + 0.04 * max(0.0, effective_batch_concurrency - 1.0)))
        self.omega_i_compute: float = self.v_decode / self.v_prefill

        self.fixed_quantile = float(fixed_quantile)
        self.ttft_slo_s = float(ttft_slo_s)
        self.tbt_slo_s = float(tbt_slo_s)
        self.default_stage_e2el_slo_s = float(default_stage_e2el_slo_s)
        self.enable_slo_tracker = bool(enable_slo_tracker) and (not bool(disable_qrf))
        self.disable_qrf = bool(disable_qrf)
        self.disable_pattern_graph = bool(disable_pattern_graph)
        self._global_mean_lo: float = self._compute_holdout_global_mean_lo()

    def _compute_holdout_global_mean_lo(self) -> float:
        """Compute unconditioned Hold-Out training-set empirical mean output length for `jit_no_qrf` ablation."""
        if not self.qrf_trees:
            return 221.0
        tot_n = 0
        sum_exp = 0.0
        weights = (0.175, 0.150, 0.175, 0.125, 0.075, 0.050, 0.050, 0.050, 0.150)

        def _walk(node: dict[str, Any]) -> None:
            nonlocal tot_n, sum_exp
            if "leaf" in node:
                n = max(1, int(node.get("n") or 1))
                vec = node["leaf"]
                if len(vec) == len(weights):
                    est_m = sum(w * float(v) for w, v in zip(weights, vec))
                else:
                    est_m = float(vec[len(vec) // 2])
                tot_n += n
                sum_exp += n * est_m
            else:
                _walk(node["l"])
                _walk(node["r"])

        for t in self.qrf_trees:
            _walk(t)
        return max(16.0, sum_exp / float(tot_n)) if tot_n > 0 else 221.0

    def update_slo_tracker(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        forward_ns: int | None,
        first_byte_ns: int | None,
        end_ns: int | None,
        vllm_waiting_reqs: float = 0.0,
    ) -> None:
        if not self.enable_slo_tracker or not forward_ns or not end_ns or end_ns <= forward_ns:
            return
        engine_s = (end_ns - forward_ns) / 1e9
        if engine_s <= 0.02:
            return

        max_phys_dec = max(110.0, self.solo_decode * 1.08)
        has_true_stream = (
            first_byte_ns is not None
            and first_byte_ns >= forward_ns
            and ((end_ns - first_byte_ns) / 1e9) >= 0.08
            and (end_ns - first_byte_ns) >= 0.25 * (end_ns - forward_ns)
        )

        if has_true_stream and first_byte_ns is not None:
            decode_s = (end_ns - first_byte_ns) / 1e9
            if completion_tokens >= 8 and decode_s >= 0.08:
                obs_dec = min(max_phys_dec, max(10.0, float(max(1, completion_tokens - 1)) / decode_s))
                self.v_decode = 0.85 * self.v_decode + 0.15 * obs_dec
        elif vllm_waiting_reqs < 0.5:
            est_pf_s = float(max(0, prompt_tokens)) / self.v_prefill
            if completion_tokens >= 20 and engine_s > max(0.15, 2.0 * est_pf_s):
                decode_s = max(0.05, engine_s - est_pf_s)
                obs_dec = min(max_phys_dec, max(10.0, float(completion_tokens) / decode_s))
                self.v_decode = 0.88 * self.v_decode + 0.12 * obs_dec

        self.omega_i_compute = self.v_decode / self.v_prefill

    def _interp_leaf_quantile(self, q_vec: list[float], target_q: float) -> float:
        grid = self.q_grid
        if target_q <= grid[0]:
            return float(q_vec[0])
        if target_q >= grid[-1]:
            return float(q_vec[-1])
        for idx in range(len(grid) - 1):
            if grid[idx] <= target_q <= grid[idx + 1]:
                span = max(1e-6, grid[idx + 1] - grid[idx])
                w = (target_q - grid[idx]) / span
                return float(q_vec[idx] + w * (q_vec[idx + 1] - q_vec[idx]))
        return float(q_vec[-2])

    @staticmethod
    def _traverse_tree(node: dict[str, Any], x_vec: list[float]) -> list[float]:
        cur = node
        while "leaf" not in cur:
            if x_vec[cur["f"]] <= cur["t"]:
                cur = cur["l"]
            else:
                cur = cur["r"]
        return cur["leaf"]

    def predict_qrf_output_length(
        self,
        stage_idx: int,
        L_i: int,
        prev_out: int,
        cum_out: int,
        is_branched: bool,
    ) -> tuple[float, float]:
        if self.disable_qrf:
            return self._global_mean_lo, self._global_mean_lo

        # Official `jitserve/request_analyzer/prediction.py:34`: fixed `q = 0.95` across all stages!
        q_cur = self.fixed_quantile

        if not self.qrf_trees:
            return 260.0, 110.0

        x_vec = make_qrf_feature_vector(
            stage_idx=stage_idx,
            L_i=L_i,
            prev_L_o=prev_out,
            cum_L_o=cum_out,
            is_branched=is_branched,
        )
        upper_sum = 0.0
        med_sum = 0.0
        n_t = len(self.qrf_trees)
        for tree in self.qrf_trees:
            leaf_qs = self._traverse_tree(tree, x_vec)
            upper_sum += self._interp_leaf_quantile(leaf_qs, q_cur)
            med_sum += self._interp_leaf_quantile(leaf_qs, 0.50)

        return max(16.0, upper_sum / n_t), max(12.0, med_sum / n_t)

    def match_pattern_graph(
        self,
        prof: TaskRuntimeProfile,
        stage_idx: int,
        L_i: int,
        is_branched: bool,
    ) -> tuple[float, float, float, float, int]:
        if self.disable_pattern_graph:
            return 1.0, 1.0, 2.5, 0.0, max(1, stage_idx)

        medoids: list[dict[str, Any]] = list(self.priors.get("pattern_graphs_global") or [])
        if not medoids:
            tot_st = max(stage_idx, 4 if stage_idx >= 2 or is_branched else 1)
            est_llm_s = float(tot_st) * 2.5
            phi = min(1.0, max(0.10, stage_idx / float(tot_st)))
            phi_prev = 0.0 if stage_idx <= 1 else min(phi - 0.02, max(0.0, (stage_idx - 1) / float(tot_st)))
            phi_rem = 1.0 if stage_idx >= tot_st else min(1.0, max(0.08, (phi - phi_prev) / max(1e-4, 1.0 - phi_prev)))
            rem_future = max(0.0, (1.0 - phi) * est_llm_s)
            return phi, phi_rem, est_llm_s, rem_future, tot_st

        cands = [g for g in medoids if int(g.get("num_stages") or 1) >= stage_idx]
        if not cands:
            max_st = max(int(g.get("num_stages") or 1) for g in medoids)
            cands = [g for g in medoids if int(g.get("num_stages") or 1) == max_st]

        scored: list[tuple[float, dict[str, Any]]] = []
        hist = prof.history
        n_hist = len(hist)
        start_u = max(0, n_hist - 5)

        for g in cands:
            g_stages = g.get("stages") or []
            if not g_stages:
                continue
            dist2 = 0.0
            g_cur_idx = min(len(g_stages) - 1, stage_idx - 1)
            if (int(g_stages[g_cur_idx][2]) > 1) != is_branched:
                dist2 += 2.5

            for u in range(start_u, n_hist):
                obs = hist[u]
                gu = g_stages[min(len(g_stages) - 1, u)]
                d_li = (math.log1p(obs.L_i) - math.log1p(gu[0])) / 0.85
                d_lo = (math.log1p(obs.L_o) - math.log1p(gu[1])) / 0.95
                dist2 += 0.50 * (d_li * d_li) + 0.50 * (d_lo * d_lo)

            gu_cur = g_stages[g_cur_idx]
            d_cur_li = (math.log1p(L_i) - math.log1p(gu_cur[0])) / 0.75
            dist2 += 0.65 * (d_cur_li * d_cur_li)

            w_prior = math.sqrt(max(1.0, float(g.get("weight") or 1.0)))
            sim = w_prior * math.exp(-0.5 * min(40.0, dist2))
            scored.append((sim, g))

        scored.sort(key=lambda x: x[0], reverse=True)
        g_best = scored[0][1]
        g_tot_llm_s = max(0.05, float(g_best.get("total_llm_s") or 4.0))
        g_num_st = max(1, int(g_best.get("num_stages") or 1))
        g_stages = g_best["stages"]

        if stage_idx >= g_num_st:
            phi = 1.0
            phi_rem = 1.0
            rem_future_llm_s = 0.0
        else:
            mapped_idx = min(
                len(g_stages) - 1,
                int(round((stage_idx - 1) * (len(g_stages) - 1) / max(1, g_num_st - 1))),
            )
            cum_cur_llm_s = float(g_stages[mapped_idx][3])
            phi = min(1.0, max(0.05, cum_cur_llm_s / g_tot_llm_s))
            if stage_idx <= 1 or mapped_idx <= 0:
                phi_prev = 0.0
            else:
                mapped_prev = min(
                    mapped_idx - 1,
                    int(round((stage_idx - 2) * (len(g_stages) - 1) / max(1, g_num_st - 1))),
                )
                cum_prev_llm_s = float(g_stages[max(0, mapped_prev)][3])
                phi_prev = min(phi - 0.02, max(0.0, cum_prev_llm_s / g_tot_llm_s))
            phi_rem = min(1.0, max(0.05, (phi - phi_prev) / max(1e-4, 1.0 - phi_prev)))
            rem_future_llm_s = max(0.0, g_tot_llm_s - cum_cur_llm_s)

        return phi, phi_rem, g_tot_llm_s, rem_future_llm_s, g_num_st

    def analyze_request(
        self,
        prof: TaskRuntimeProfile,
        payload: dict[str, Any],
        headers_lower: dict[str, str],
        now_ns: int,
    ) -> RequestEstimate:
        is_branched = headers_lower.get("x-branch-idx", "").strip() != ""
        # Literal official JITServe: full `L_i` everywhere (zero `0.85 * prev` prefix-cache subtraction!)
        L_i = estimate_payload_input_tokens(payload)
        L_i_full = L_i

        stage_idx = max(1, prof.logical_stage)
        len_upper, len_med = self.predict_qrf_output_length(
            stage_idx=stage_idx,
            L_i=L_i_full,
            prev_out=prof.last_output_tokens,
            cum_out=prof.attained_output_tokens,
            is_branched=is_branched,
        )

        t_pf = float(L_i_full) / self.v_prefill
        t_dec_upper = len_upper / self.v_decode
        t_dec_med = len_med / self.v_decode
        t_gen_upper = max(0.05, t_pf + t_dec_upper)
        t_gen_med = max(0.04, t_pf + t_dec_med)

        phi_stage, phi_rem_share, _est_tot_llm_s, rem_future_llm_s, est_num_stages = self.match_pattern_graph(
            prof=prof,
            stage_idx=stage_idx,
            L_i=L_i_full,
            is_branched=is_branched,
        )

        if prof.priority != "urgent":
            req_pattern = "best_effort"
        elif (not is_branched) and prof.explicit_deadline_s is not None and 0.0 < prof.explicit_deadline_s <= 18.0:
            # P1-07 Fixed: Short-deadline (`<= 18s`) interactive C1 tasks stay `type1_latency` across Turn 1 and Turn 2+!
            req_pattern = "type1_latency"
        elif is_branched or stage_idx >= 2:
            req_pattern = "type3_compound"
        else:
            if prof.explicit_deadline_s is not None and prof.explicit_deadline_s > 0:
                if prof.explicit_deadline_s <= 18.0:
                    req_pattern = "type1_latency"
                elif est_num_stages >= 2:
                    req_pattern = "type3_compound"
                else:
                    req_pattern = "type2_deadline"
            else:
                req_pattern = "type1_latency" if est_num_stages <= 1 else "type3_compound"

        if prof.explicit_deadline_s is not None and prof.explicit_deadline_s > 0:
            eff_deadline_s = float(prof.explicit_deadline_s)
        elif prof.priority == "urgent":
            if req_pattern == "type1_latency":
                eff_deadline_s = self.ttft_slo_s + len_upper * self.tbt_slo_s
            else:
                eff_deadline_s = self.default_stage_e2el_slo_s * float(max(1, est_num_stages))
        else:
            eff_deadline_s = float("inf")

        if req_pattern == "type1_latency":
            phi_stage = 1.0
            phi_rem_share = 1.0
            rem_future_llm_s = 0.0

        stage_ref_ns = prof.active_stage_start_ns if (is_branched and prof.active_stage_start_ns > 0) else now_ns
        elapsed_s = max(0.0, (stage_ref_ns - prof.submitted_ns) / 1e9)
        t_rem_workflow_s = (eff_deadline_s - elapsed_s) if eff_deadline_s < float("inf") else float("inf")

        if req_pattern == "best_effort":
            stage_subdeadline_s = float("inf")
            t_stream_rem_s = float("inf")
            t_rem_s = float("inf")
        elif req_pattern == "type1_latency":
            t_stream_rem_s = self.ttft_slo_s + len_upper * self.tbt_slo_s
            t_rem_dyn = phi_rem_share * max(0.0, t_rem_workflow_s)
            t_rem_s = min(t_rem_dyn, t_stream_rem_s)
            stage_subdeadline_s = elapsed_s + max(0.0, t_rem_s)
        else:
            t_stream_rem_s = float("inf")
            t_rem_s = phi_rem_share * max(0.0, t_rem_workflow_s)
            stage_subdeadline_s = elapsed_s + t_rem_s

        return RequestEstimate(
            request_pattern=req_pattern,
            stage_idx=stage_idx,
            L_i=L_i_full,
            L_i_marginal=L_i_full,
            len_rem_upper=len_upper,
            len_rem_median=len_med,
            t_pf_s=t_pf,
            t_gen_upper_s=t_gen_upper,
            t_gen_median_s=t_gen_med,
            rem_future_llm_s=rem_future_llm_s,
            effective_deadline_s=eff_deadline_s,
            stage_subdeadline_s=stage_subdeadline_s,
            phi_stage=phi_stage,
            phi_rem_share=phi_rem_share,
            elapsed_s=elapsed_s,
            t_rem_s=t_rem_s,
            t_rem_workflow_s=t_rem_workflow_s,
            t_stream_rem_s=t_stream_rem_s,
            omega_i_compute=self.omega_i_compute,
            v_decode_cur=self.v_decode,
            ttft_slo_s=self.ttft_slo_s,
            tbt_slo_s=self.tbt_slo_s,
            is_branched=is_branched,
        )
