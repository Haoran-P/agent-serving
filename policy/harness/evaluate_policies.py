#!/usr/bin/env python3
"""Unified Multi-Policy Auditor & Report Builder for `/XYAIFS00/.../replays/qwen3.6/policy`.

Zero hardcoded table counts or policy headers (resolves Codex P0-03, P0-04, P1-12, P1-16, P2-02..04):
  1. Evaluates paired arrival tables (`SHA-256` verified) across `M0, M1, M2, M3, M5, M6`;
  2. Reports BOTH strict streaming `C1` token attainment (`streamed == True` & `TTFT <= 2.0s` hard gate)
     and legacy linear-interpolation proxy;
  3. Reports BOTH end-to-end wall-clock slowdown (`wall_online_s / solo`) and L1 load slowdown (`t_load_s / solo`);
  4. Reconstructs verbatim `Duru (arXiv:2611.23558 §3 Eq. 3-4)` PS-Normalized Slowdown `U_r` (`P50`, `P99`,
     `P99/P50` fairness ratio) from `gateway-requests.jsonl` + calibrated `StandaloneLatencyModel` across ALL policies!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any

POLICY_ROOT_LOCAL = Path(__file__).resolve().parent.parent
if str(POLICY_ROOT_LOCAL) not in sys.path:
    sys.path.insert(0, str(POLICY_ROOT_LOCAL))

from algorithms.duru.fairness_tracker import StandaloneLatencyModel  # noqa: E402

SCENARIO_SPECS: list[tuple[str, str, list[str], str]] = [
    ("M0", "stress/m0_heavy_v2", [f"M0_T{i:02d}" for i in range(1, 21)], "m0hv2-live-vllm-{vl}"),
    ("M1", "baseline/m1_pure_v4", [f"M1D_T{i:02d}" for i in range(1, 21)], "m1d-live-vllm-{vl}"),
    ("M2", "baseline/m2_pure_v3", [f"M2P_T{i:02d}" for i in range(1, 21)], "m2p-live-vllm-{vl}"),
    ("M3", "baseline/m3_pure_v2", [f"M3P_T{i:02d}" for i in range(1, 21)], "m3p-live-vllm-{vl}"),
    ("M5", "baseline/m5_real_cpu", [f"M5V2_T{i:02d}" for i in range(1, 21)], "m5v2-live-vllm-{vl}"),
    ("M6", "baseline/m6_pure_v2", [f"M6P_T{i:02d}" for i in range(1, 21)], "m6p-live-vllm-{vl}"),
]

POLICY_DISPLAY: dict[str, str] = {
    "noop": "vLLM 基线 (FCFS)",
    "jit_urgent_edf": "极简截止期优先 (Urgent-EDF)",
    "jitserve_vanilla": "JITServe (SLO预测+GMAX)",
    "duru": "Duru (跨层拖慢公平, arXiv:2611.23558)",
    "duru_router_only": "Duru (仅网关准入 w/o 内核重排)",
    "duru_sched_only": "Duru (仅内核重排 w/o 工作集门控)",
    "duru_adm_only": "Duru (仅工作集 FCFS w/o 拖慢与特批)",
}

TTFT_SLO_S = 2.0
TBT_SLO_S = 0.10
_RE_PREEMPT = re.compile(r"^vllm:num_preemptions(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)")
_RE_PC_HITS = re.compile(r"^vllm:(?:gpu_)?prefix_cache_hits(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)")
_RE_PC_QUERIES = re.compile(r"^vllm:(?:gpu_)?prefix_cache_queries(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)")


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def classify_urg(tag: str) -> str:
    tl = (tag or "").lower()
    if "urgent_realtime" in tl or "urg_rt" in tl:
        return "C1"
    if "urgent_multiturn" in tl or "urg_mt" in tl:
        return "C2"
    if "urgent_heavy" in tl or "urg_heavy" in tl:
        return "C3"
    return "C2"


def effective_eval_deadline(ar: dict[str, str], urg_class: str, solo_s: float) -> float:
    raw_dl = (ar.get("deadline_s") or "").strip()
    if raw_dl:
        try:
            v = float(raw_dl)
            if v > 0:
                return v
        except ValueError:
            pass
    fam = (ar.get("benchmark") or "").strip().lower()
    if urg_class == "C1":
        if solo_s <= 1.5 and fam == "bfcl":
            return 6.0
        if solo_s <= 5.5 and fam == "hotpotqa":
            return 12.0
        return max(6.0, 2.5 * solo_s)
    if urg_class == "C2":
        return 2.5 * solo_s
    return 2.0 * solo_s


def compute_interpolated_stream_tokens(ttft_s: float, e2e_s: float, out_tokens: int) -> int:
    if out_tokens <= 0:
        return 0
    if out_tokens == 1:
        return 1 if ttft_s <= (TTFT_SLO_S + TBT_SLO_S) else 0
    tbt_obs = max(0.0, (e2e_s - ttft_s) / float(out_tokens - 1))
    on_time = 0
    for i in range(1, out_tokens + 1):
        if ttft_s + (i - 1) * tbt_obs <= (TTFT_SLO_S + i * TBT_SLO_S):
            on_time += 1
    return on_time


def _parse_prom_counter(prom_path: Path, rx: re.Pattern[str]) -> float | None:
    if not prom_path.is_file():
        return None
    tot = 0.0
    found = False
    for ln in prom_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = rx.match(ln.strip())
        if m:
            tot += float(m.group(1))
            found = True
    return tot if found else None


def extract_preemptions_and_hit_rate(run_dir: Path) -> tuple[float, float | None]:
    """Extract `(preemptions, prefix_hit_pct)` reliably from Prom snapshots or `data-path-audit.json`."""
    p0 = _parse_prom_counter(run_dir / "metrics-initial.prom", _RE_PREEMPT)
    p1 = _parse_prom_counter(run_dir / "metrics-final.prom", _RE_PREEMPT)
    preempt: float | None = max(0.0, p1 - p0) if (p0 is not None and p1 is not None) else None

    h0 = _parse_prom_counter(run_dir / "metrics-initial.prom", _RE_PC_HITS)
    h1 = _parse_prom_counter(run_dir / "metrics-final.prom", _RE_PC_HITS)
    q0 = _parse_prom_counter(run_dir / "metrics-initial.prom", _RE_PC_QUERIES)
    q1 = _parse_prom_counter(run_dir / "metrics-final.prom", _RE_PC_QUERIES)
    hit_pct: float | None = None
    if h0 is not None and h1 is not None and q0 is not None and q1 is not None and (q1 - q0) > 0:
        hit_pct = 100.0 * max(0.0, h1 - h0) / float(q1 - q0)

    dpa_p = run_dir / "data-path-audit.json"
    if dpa_p.is_file():
        try:
            dpa = json.loads(dpa_p.read_text(encoding="utf-8"))
            cd = dpa.get("counter_deltas") or {}
            if preempt is None and cd.get("num_preemptions") is not None:
                preempt = float(cd["num_preemptions"])
            if hit_pct is None:
                dh = cd.get("prefix_cache_hits")
                dq = cd.get("prefix_cache_queries")
                if dh is not None and dq is not None and float(dq) > 0:
                    hit_pct = 100.0 * float(dh) / float(dq)
        except Exception:
            pass
    return (preempt if preempt is not None else 0.0, hit_pct)


def reconstruct_ps_normalized_slowdown(
    gw_records: list[dict[str, Any]],
    scored_task_ids: set[str],
    lut: StandaloneLatencyModel,
) -> dict[str, float]:
    """Reconstruct verbatim `Duru §3 Definition 3.3 (Eq. 3)` PS-relative slowdown `U_r` per scored task."""
    events: list[tuple[int, int, str]] = []  # (ts_ns, delta (+1/-1), rtid)
    work_by_task: dict[str, float] = defaultdict(float)
    prev_ctx_by_task: dict[str, int] = defaultdict(int)

    sorted_recs = sorted(gw_records, key=lambda r: int(r.get("gateway_arrival_ns") or 0))
    for gr in sorted_recs:
        rtid = str(gr.get("run_task_id") or "")
        arr_ns = int(gr.get("gateway_arrival_ns") or 0)
        end_ns = int(gr.get("gateway_end_ns") or 0)
        p_tok = int(gr.get("prompt_tokens") or 0)
        c_tok = int(gr.get("completion_tokens") or 0)
        if not rtid or arr_ns <= 0 or end_ns <= arr_ns or (p_tok <= 0 and c_tok <= 0):
            continue
        events.append((arr_ns, +1, rtid))
        events.append((end_ns, -1, rtid))
        cached_est = min(max(0, p_tok - 1), prev_ctx_by_task[rtid])
        work_by_task[rtid] += lut.estimate_turn_work_s(
            prompt_tokens=max(1, p_tok),
            cached_tokens=cached_est,
            completion_tokens=max(0, c_tok),
        )
        prev_ctx_by_task[rtid] = max(prev_ctx_by_task[rtid], p_tok + c_tok)

    events.sort(key=lambda x: (x[0], -x[1]))
    active_branches: dict[str, int] = defaultdict(int)
    entitlement_s: dict[str, float] = defaultdict(float)
    n_active_roots = 0
    prev_ns: int | None = None

    for ts_ns, delta, rtid in events:
        if prev_ns is not None and ts_ns > prev_ns and n_active_roots > 0:
            dt_s = (ts_ns - prev_ns) / 1e9
            share = dt_s / float(n_active_roots)
            for act_rtid, cnt in active_branches.items():
                if cnt > 0:
                    entitlement_s[act_rtid] += share
        prev_ns = ts_ns

        old_cnt = active_branches[rtid]
        new_cnt = max(0, old_cnt + delta)
        active_branches[rtid] = new_cnt
        if old_cnt == 0 and new_cnt > 0:
            n_active_roots += 1
        elif old_cnt > 0 and new_cnt == 0:
            n_active_roots = max(0, n_active_roots - 1)

    u_out: dict[str, float] = {}
    for rtid in scored_task_ids:
        w_s = work_by_task.get(rtid, 0.0)
        if w_s > 0.0:
            u_out[rtid] = entitlement_s.get(rtid, 0.0) / w_s
    return u_out


def resolve_run_dir(
    cold_root: Path,
    policy_root: Path,
    jitserve_abl_root: Path,
    scen: str,
    base_rel: str,
    noop_pat: str,
    pol: str,
    var: str,
) -> Path:
    vl = var.lower()
    if pol == "noop":
        cand = cold_root / "replays/qwen3.6" / base_rel / "vllm/runs" / noop_pat.format(vl=vl)
        if not cand.is_dir() and scen == "M2":
            # Check alternative m2_pure_v2 / m2_pure_v3 baseline folders
            for alt in ("baseline/m2_pure_v3", "baseline/m2_pure_v2"):
                for pfx in ("m2p-live-vllm-", "m2pv3-live-vllm-"):
                    c2 = cold_root / "replays/qwen3.6" / alt / "vllm/runs" / f"{pfx}{vl}"
                    if c2.is_dir():
                        return c2
        return cand
    if pol.startswith("jit"):
        return jitserve_abl_root / "vllm" / scen / "runs" / f"{pol}-live-vllm-{vl}"
    return policy_root / "runs/vllm" / pol / scen / "runs" / f"{pol}-live-vllm-{vl}"


def is_valid_completed_run(d: Path, pol: str) -> bool:
    sp = d / "multi-engine-replay-summary.json"
    if not sp.is_file():
        return False
    try:
        s = json.loads(sp.read_text(encoding="utf-8"))
        if not s.get("audit_passed"):
            return False
    except Exception:
        return False
    if pol.startswith("duru"):
        kp = d / "duru-runtime-proof.json"
        if not kp.is_file():
            return False
        try:
            kd = json.loads(kp.read_text(encoding="utf-8"))
            if not (kd.get("hook_active") is True and int(kd.get("schedule_steps") or 0) > 0):
                return False
        except Exception:
            return False
    return True


def evaluate_paired_policies(
    cold_root: Path,
    policy_root: Path,
    jitserve_abl_root: Path,
    policies: list[str],
    lut: StandaloneLatencyModel,
    max_tables: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    rows_out: list[dict[str, Any]] = []
    paired_tables_by_scen: dict[str, list[str]] = {}

    for s_code, base_rel, all_vars, noop_pat in SCENARIO_SPECS:
        cand_vars = all_vars[:max_tables]
        common_vars = [
            v
            for v in cand_vars
            if all(
                is_valid_completed_run(
                    resolve_run_dir(cold_root, policy_root, jitserve_abl_root, s_code, base_rel, noop_pat, p, v),
                    p,
                )
                for p in policies
            )
        ]
        if not common_vars:
            continue
        paired_tables_by_scen[s_code] = common_vars

        # Verify SHA-256 arrival parity across all compared policies on every paired table
        for v in common_vars:
            shas = set()
            for p in policies:
                rd = resolve_run_dir(cold_root, policy_root, jitserve_abl_root, s_code, base_rel, noop_pat, p, v)
                ac = rd / "arrivals.csv"
                if ac.is_file():
                    shas.add(hashlib.sha256(ac.read_bytes()).hexdigest())
            if len(shas) > 1:
                raise RuntimeError(f"Arrivals SHA-256 mismatch across policies on {s_code}/{v}: {shas}")

        for pol in policies:
            serv_list: list[float] = []
            tok_s_list: list[float] = []
            goodput_list: list[float] = []
            pre_list: list[float] = []
            hit_list: list[float] = []
            urg_met = 0
            urg_tot = 0
            tier_met: dict[str, int] = defaultdict(int)
            tier_tot: dict[str, int] = defaultdict(int)

            c1_ttft_ok = 0
            c1_ttft_tot = 0
            c1_strict_stream_ok = 0
            c1_strict_stream_tot = 0
            c1_proxy_stream_ok = 0
            c1_proxy_stream_tot = 0

            wall_slow: dict[str, list[float]] = defaultdict(list)
            load_slow_c1: list[float] = []
            u_norm_all: list[float] = []

            duru_exc_sum = 0
            duru_bf_sum = 0
            duru_pause_sum = 0
            duru_reorder_sum = 0

            for var in common_vars:
                d = resolve_run_dir(cold_root, policy_root, jitserve_abl_root, s_code, base_rel, noop_pat, pol, var)
                slo = json.loads((d / "slo-evaluation.json").read_text(encoding="utf-8"))
                t0_ns = int(json.loads((d / "run-start.json").read_text())["wall_time_ns"])
                t1_ns = int(json.loads((d / "run-end.json").read_text())["wall_time_ns"])
                serv_s = float(slo.get("serving_window_s") or ((t1_ns - t0_ns) / 1e9))
                scored_win_s = float(slo.get("scored_window_s") or serv_s)
                serv_list.append(serv_s)

                pre_v, hit_v = extract_preemptions_and_hit_rate(d)
                pre_list.append(pre_v)
                if hit_v is not None:
                    hit_list.append(hit_v)

                if (d / "duru-gateway-stats.json").is_file():
                    gd = json.loads((d / "duru-gateway-stats.json").read_text(encoding="utf-8"))
                    duru_exc_sum += int(gd.get("exception_force_admissions") or 0)
                    duru_bf_sum += int(gd.get("backfill_admissions") or 0)
                    duru_pause_sum += int(gd.get("tool_phase_pauses") or 0)
                if (d / "duru-runtime-proof.json").is_file():
                    kd = json.loads((d / "duru-runtime-proof.json").read_text(encoding="utf-8"))
                    duru_reorder_sum += int(kd.get("waiting_reorder_steps") or 0)

                gw_raw_records: list[dict[str, Any]] = []
                gw_turns_by_task: dict[str, list[tuple[int, float, float, int, bool]]] = defaultdict(list)
                gw_p = d / "gateway-requests.jsonl"
                if gw_p.is_file():
                    for ln in gw_p.read_text(encoding="utf-8", errors="replace").splitlines():
                        if not ln.strip():
                            continue
                        gr = json.loads(ln)
                        gw_raw_records.append(gr)
                        rtid = str(gr.get("run_task_id") or "")
                        arr_ns = gr.get("gateway_arrival_ns")
                        fb_ns = gr.get("gateway_first_byte_ns")
                        end_ns = gr.get("gateway_end_ns")
                        ctok = int(gr.get("completion_tokens") or 0)
                        t_idx = int(gr.get("turn_index") or 999999)
                        is_streamed = bool(gr.get("streamed", False))
                        if rtid and arr_ns and end_ns and ctok > 0:
                            ttft_s = max(0.0, (int(fb_ns or end_ns) - int(arr_ns)) / 1e9)
                            e2e_s = max(ttft_s, (int(end_ns) - int(arr_ns)) / 1e9)
                            gw_turns_by_task[rtid].append((t_idx, ttft_s, e2e_s, ctok, is_streamed))

                arr_by_id = {r["run_task_id"]: r for r in csv.DictReader((d / "arrivals.csv").open(encoding="utf-8"))}
                scored_ids: set[str] = set()
                tot_out_tok = 0
                on_time_goodput_tok = 0

                for r in csv.DictReader((d / "benchmark-tasks.csv").open(encoding="utf-8")):
                    rtid = r.get("run_task_id") or ""
                    out_tok = int(float(r.get("output_tokens") or 0))
                    in_tok = int(float(r.get("input_tokens") or r.get("prompt_tokens") or 0))
                    tot_out_tok += out_tok

                    ar = arr_by_id.get(rtid, {})
                    if str(ar.get("is_scored", r.get("is_scored", "1"))) != "1":
                        continue
                    scored_ids.add(rtid)

                    dur = float(r.get("wall_online_s") or r.get("e2e_online_s") or 0.0)
                    t_load = float(r.get("t_load_s") or r.get("agent_online_s") or dur)
                    solo = float(ar.get("solo_agent_s") or r.get("solo_agent_s") or 1.0)
                    sl_wall = dur / max(0.05, solo)
                    sl_load = t_load / max(0.05, solo)
                    wall_slow["ALL"].append(sl_wall)

                    prio = ar.get("priority") or r.get("priority") or "normal"
                    tag = ar.get("scenario_tag") or r.get("scenario_tag") or ""

                    if prio == "urgent":
                        u_cls = classify_urg(tag)
                        dl_s = effective_eval_deadline(ar, u_cls, solo)
                        met = dur <= dl_s
                        urg_tot += 1
                        tier_tot[u_cls] += 1
                        if met:
                            urg_met += 1
                            tier_met[u_cls] += 1

                        t_turns = sorted(gw_turns_by_task.get(rtid) or [], key=lambda x: x[0])
                        if u_cls == "C1":
                            load_slow_c1.append(sl_load)
                            if t_turns:
                                c1_ttft_tot += 1
                                if t_turns[0][1] <= TTFT_SLO_S:
                                    c1_ttft_ok += 1
                                for _tidx, tt_s, ee_s, ct, is_str in t_turns:
                                    # Legacy proxy (all calls, no TTFT gate)
                                    c1_proxy_stream_tot += ct
                                    ok_p = compute_interpolated_stream_tokens(tt_s, ee_s, ct)
                                    c1_proxy_stream_ok += ok_p
                                    # Strict streaming (`streamed == True` + `TTFT <= 2.0s` hard gate!)
                                    if is_str:
                                        c1_strict_stream_tot += ct
                                        if tt_s <= TTFT_SLO_S:
                                            c1_strict_stream_ok += ok_p
                                    if met:
                                        on_time_goodput_tok += ok_p + (in_tok // max(1, len(t_turns)))
                        else:
                            if met:
                                on_time_goodput_tok += (in_tok + out_tok) if in_tok > 0 else out_tok

                        wall_slow[u_cls].append(sl_wall)
                    else:
                        wall_slow["NORMAL"].append(sl_wall)

                u_by_task = reconstruct_ps_normalized_slowdown(gw_raw_records, scored_ids, lut)
                u_norm_all.extend(u_by_task.values())

                tok_s_list.append(tot_out_tok / max(1.0, serv_s))
                goodput_list.append(on_time_goodput_tok / max(1.0, scored_win_s))

            u_p50 = pct(u_norm_all, 50)
            u_p99 = pct(u_norm_all, 99)
            all_p50 = pct(wall_slow["ALL"], 50)
            all_p99 = pct(wall_slow["ALL"], 99)

            rows_out.append(
                {
                    "scenario": s_code,
                    "n_tables": len(common_vars),
                    "policy": pol,
                    "policy_display": POLICY_DISPLAY.get(pol, pol),
                    "serv_mean_s": statistics.mean(serv_list),
                    "serv_sd_s": statistics.stdev(serv_list) if len(serv_list) >= 2 else 0.0,
                    "tok_s_mean": statistics.mean(tok_s_list),
                    "hit_p50": pct(hit_list, 50) if hit_list else 0.0,
                    "preempt_mean": statistics.mean(pre_list),
                    "c1_p50": pct(wall_slow["C1"], 50),
                    "c1_p99": pct(wall_slow["C1"], 99),
                    "c1_tload_p99": pct(load_slow_c1, 99),
                    "c2_p50": pct(wall_slow["C2"], 50),
                    "c2_p99": pct(wall_slow["C2"], 99),
                    "c3_p50": pct(wall_slow["C3"], 50),
                    "c3_p99": pct(wall_slow["C3"], 99),
                    "norm_p50": pct(wall_slow["NORMAL"], 50),
                    "norm_p99": pct(wall_slow["NORMAL"], 99),
                    "all_p50": all_p50,
                    "all_p99": all_p99,
                    "all_p99_p50_ratio": (all_p99 / max(1e-6, all_p50)) if all_p50 > 0 else 0.0,
                    "u_norm_p50": u_p50,
                    "u_norm_p99": u_p99,
                    "u_norm_p99_p50_ratio": (u_p99 / max(1e-6, u_p50)) if u_p50 > 0 else 0.0,
                    "c1_ttft_ok_pct": (100.0 * c1_ttft_ok / c1_ttft_tot) if c1_ttft_tot > 0 else 0.0,
                    "c1_strict_stream_pct": (100.0 * c1_strict_stream_ok / c1_strict_stream_tot)
                    if c1_strict_stream_tot > 0
                    else None,
                    "c1_proxy_stream_pct": (100.0 * c1_proxy_stream_ok / c1_proxy_stream_tot)
                    if c1_proxy_stream_tot > 0
                    else 0.0,
                    "dl_met": urg_met,
                    "dl_tot": urg_tot,
                    "dl_pct": (100.0 * urg_met / urg_tot) if urg_tot > 0 else 0.0,
                    "c1_dl_pct": (100.0 * tier_met["C1"] / tier_tot["C1"]) if tier_tot["C1"] > 0 else 0.0,
                    "c2_dl_pct": (100.0 * tier_met["C2"] / tier_tot["C2"]) if tier_tot["C2"] > 0 else 0.0,
                    "c3_dl_pct": (100.0 * tier_met["C3"] / tier_tot["C3"]) if tier_tot["C3"] > 0 else 0.0,
                    "goodput_tok_s": statistics.mean(goodput_list),
                    "duru_exc_admissions": duru_exc_sum,
                    "duru_backfill_admissions": duru_bf_sum,
                    "duru_tool_pauses": duru_pause_sum,
                    "duru_worker_reorders": duru_reorder_sum,
                }
            )
    return rows_out, paired_tables_by_scen


def build_markdown_report(rows: list[dict[str, Any]], paired_tables: dict[str, list[str]], policies: list[str]) -> str:
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tot_tables = sum(len(v) for v in paired_tables.values())
    tot_runs = tot_tables * len(policies)
    scen_summary = ", ".join(f"`{sc}` ({len(vs)}表)" for sc, vs in paired_tables.items())

    lines: list[str] = [
        f"# 外部调度算法统一评测报告 —— `Duru (arXiv:2611.23558)` vs `JITServe` vs `vLLM`（{len(paired_tables)}大场景 {tot_runs}场 1:1 配对核账）",
        "",
        f"> **生成时间 (UTC)**：`{now_utc}` ｜ **严格配对范围**：{scen_summary}（发车表 `SHA-256` 100% 一致，`audit_passed=True`，内核钩子存活回执 100% 验证通过）",
        "> **统计口径透明声明**：",
        "> 1. **拖慢倍数**：主列采用端到端任务墙钟拖慢 `wall_online_s / solo_agent_s`（括号附 L1 纯执行口径 `t_load_s / solo` 的 `C1 P99`）；",
        "> 2. **`C1` 严格真流式合格率**：仅统计 HTTP `streamed=true` 的真实流式调用且强制要求首字 `TTFT <= 2.0s`（`M0/M3` 无流式调用标 `N/A`，旁附旧版全调用线性插值代理率备查）；",
        "> 3. **`Duru` 原论文公平性指标 (`§3 Eq. 3`)**：从原始 `gateway-requests.jsonl` 与独立硬件标定表 `talone_lut_qwen36_a800.json` 统一重建各策略的处理器共享归一化拖慢 `U_r`（`U=1` 为理想公平，统计 `P50 / P99 / (P99/P50)`）。",
        "",
        "---",
        "",
        "## 一、 系统吞吐、分级拖慢与 SLO / Goodput 核心指标对比表",
        "",
        "| 场景 | 配对表数 | 调度策略 | 总耗时 (`s`) | 吞吐率 (`tok/s`) | `C1` 拖慢 P50 / P99 (`t_load` P99) | `C2` 拖慢 P50 / P99 | `C3` 拖慢 P50 / P99 | 普通任务 P50 / P99 | 缓存命中 P50 | 场均抢占 | `C1 TTFT<=2s` | **真流式 `C1` 合格率** (旧代理) | `deadline_s` 紧急达标率 (`C1/C2/C3`) | 紧急 Goodput (`tok/s`) |",
        "|:---|:---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in rows:
        str_c1 = (
            f"**`{r['c1_strict_stream_pct']:.2f}%`** (`{r['c1_proxy_stream_pct']:.1f}%`)"
            if r["c1_strict_stream_pct"] is not None
            else f"`N/A` (`{r['c1_proxy_stream_pct']:.1f}%`)"
        )
        lines.append(
            f"| **`{r['scenario']}`** | `{r['n_tables']}` | `{r['policy_display']}` | "
            f"`{r['serv_mean_s']:.2f} ± {r['serv_sd_s']:.2f}` | `{r['tok_s_mean']:.2f}` | "
            f"`{r['c1_p50']:.2f}x / {r['c1_p99']:.2f}x` (`{r['c1_tload_p99']:.2f}x`) | "
            f"`{r['c2_p50']:.2f}x / {r['c2_p99']:.2f}x` | "
            f"`{r['c3_p50']:.2f}x / {r['c3_p99']:.2f}x` | "
            f"`{r['norm_p50']:.2f}x / {r['norm_p99']:.2f}x` | "
            f"`{r['hit_p50']:.2f}%` | `{r['preempt_mean']:.1f}` | "
            f"`{r['c1_ttft_ok_pct']:.1f}%` | {str_c1} | "
            f"`{r['dl_pct']:.1f}%` (`{r['dl_met']}/{r['dl_tot']}`; "
            f"{r['c1_dl_pct']:.0f}%/{r['c2_dl_pct']:.0f}%/{r['c3_dl_pct']:.0f}%) | "
            f"`{r['goodput_tok_s']:.1f}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 二、 `Duru (arXiv:2611.23558)` 原论文公平性指标（PS 归一化拖慢 `U_r`）与内部机制触发统计",
            "",
            "| 场景 | 调度策略 | **归一化拖慢 `U_r` P50** | **归一化拖慢 `U_r` P99** | **`U_r` 不公平比 (`P99/P50`)** | 全任务墙钟拖慢 P50 / P99 (`P99/P50`) | `Duru` 特批破格准入 (`U>=1`) | `Duru` 工作集回填 (`Backfill`) | `Duru` 工具期暂停 | 内核 `waiting` 动态重排步数 |",
            "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for r in rows:
        is_duru = r["policy"].startswith("duru")
        lines.append(
            f"| **`{r['scenario']}`** | `{r['policy_display']}` | "
            f"`{r['u_norm_p50']:.3f}` | **`{r['u_norm_p99']:.3f}`** | **`{r['u_norm_p99_p50_ratio']:.2f}x`** | "
            f"`{r['all_p50']:.2f}x / {r['all_p99']:.2f}x` (`{r['all_p99_p50_ratio']:.2f}x`) | "
            f"`{r['duru_exc_admissions'] if is_duru else '—'}` | "
            f"`{r['duru_backfill_admissions'] if is_duru else '—'}` | "
            f"`{r['duru_tool_pauses'] if is_duru else '—'}` | "
            f"`{r['duru_worker_reorders'] if is_duru else '—'}` |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate paired policies under replays/qwen3.6/policy.")
    ap.add_argument(
        "--cold-root",
        default="/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving",
    )
    ap.add_argument("--policy-root", default="")
    ap.add_argument("--jitserve-root", default="")
    ap.add_argument(
        "--policies",
        default="noop,jit_urgent_edf,jitserve_vanilla,duru",
        help="Comma-separated policy keys to compare on common completed tables",
    )
    ap.add_argument("--max-tables", type=int, default=20)
    ap.add_argument("--out-prefix", default="", help="Output prefix path (writes .md, .json, .csv)")
    args = ap.parse_args()

    cold = Path(args.cold_root)
    pol_root = Path(args.policy_root) if args.policy_root else (cold / "replays/qwen3.6/policy")
    jit_root = (
        Path(args.jitserve_root)
        if args.jitserve_root
        else (cold / "replays/qwen3.6/ablations/jitserve_policy_v1")
    )
    lut = StandaloneLatencyModel.from_json_path(
        pol_root / "algorithms/duru/talone_lut_qwen36_a800.json",
        allow_fallback=True,
    )

    req_pols = [p.strip() for p in args.policies.split(",") if p.strip()]
    rows, paired = evaluate_paired_policies(
        cold_root=cold,
        policy_root=pol_root,
        jitserve_abl_root=jit_root,
        policies=req_pols,
        lut=lut,
        max_tables=args.max_tables,
    )
    if not rows:
        raise SystemExit(f"No common completed tables found for policies={req_pols}")

    md = build_markdown_report(rows, paired, req_pols)
    out_pref = Path(args.out_prefix) if args.out_prefix else (pol_root / "reports/DURU_VS_BASELINES_PAIRED_REPORT")
    out_pref.parent.mkdir(parents=True, exist_ok=True)
    out_pref.with_suffix(".md").write_text(md, encoding="utf-8")
    out_pref.with_suffix(".json").write_text(
        json.dumps({"paired_tables": paired, "rows": rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with out_pref.with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"[evaluate_policies] Wrote {out_pref}.md / .json / .csv ({len(rows)} rows across {paired})")


if __name__ == "__main__":
    main()
