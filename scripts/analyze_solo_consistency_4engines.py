#!/usr/bin/env python3
"""Offline Macro + Dual-Track Latency + Micro-Level Consistency Analyzer for 4 Engines.

Reads `<out_root>/<engine>/{record_solo_summary.json, replay_non_moe_summary.json, replay_moe_summary.json}`
and `<out_root>/<engine>/record_solo/{meta_tokens/*.json.zst, moe_sidecar/*.moe.npy.zst}` for
`vllm`, `sglang`, `lmdeploy`, and `trtllm`, and emits:
  - `<out_root>/consistency_analysis.json`
  - `<out_root>/per_task_matrix.csv`
"""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import os
from pathlib import Path
import statistics
import subprocess
from typing import Any

import numpy as np

ENGINES = ("vllm", "sglang", "lmdeploy", "trtllm")
FAMILIES = ("bfcl", "hotpotqa", "tau", "tac", "sab", "swe")
BASE_DIR = os.environ.get(
    "BENCH_COLD_ROOT",
    "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving",
)
ZSTD_BIN = os.environ.get("ZSTD_BIN", f"{BASE_DIR}/packages/zstd")


def _zstd_read_bytes(path: Path) -> bytes:
    env = os.environ.copy()
    pkg_lib = f"{BASE_DIR}/packages/lib"
    mlib = "/HOME/hitsz_miaozhang/hitsz_miaozhang_1/miniforge3/lib"
    lib_dirs = [d for d in (pkg_lib, mlib) if os.path.isdir(d)]
    if lib_dirs:
        existing = env.get("LD_LIBRARY_PATH", "")
        prefix = ":".join(lib_dirs)
        env["LD_LIBRARY_PATH"] = f"{prefix}:{existing}" if existing else prefix
    return subprocess.check_output([ZSTD_BIN, "-dc", str(path)], env=env)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    tp = sum(1 for x, y in zip(a, b) if x and y)
    tn = sum(1 for x, y in zip(a, b) if (not x) and (not y))
    fp = sum(1 for x, y in zip(a, b) if (not x) and y)
    fn = sum(1 for x, y in zip(a, b) if x and (not y))
    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def _lcp_len(seq1: list[int], seq2: list[int]) -> int:
    m = min(len(seq1), len(seq2))
    for i in range(m):
        if seq1[i] != seq2[i]:
            return i
    return m


def _jaccard_topk_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized Top-K Jaccard overlap for arrays of shape `(N, L, K)` -> `(N, L)` float64."""
    if a.shape[0] == 0:
        return np.zeros((0, a.shape[1]), dtype=np.float64)
    # Match matrix: (N, L, K, K) -> count matches along last two axes
    matches = (a[:, :, :, None] == b[:, :, None, :]).any(axis=-1).sum(axis=-1)
    k = a.shape[-1]
    union = (2 * k) - matches
    return matches.astype(np.float64) / np.maximum(1, union).astype(np.float64)


def _load_turn0_micro(export_root: Path, slug: str) -> dict[str, Any] | None:
    meta_p = export_root / "meta_tokens" / f"{slug}.json.zst"
    moe_p = export_root / "moe_sidecar" / f"{slug}.moe.npy.zst"
    if not meta_p.is_file():
        return None
    try:
        meta = json.loads(_zstd_read_bytes(meta_p).decode("utf-8"))
        turns = meta.get("dag", {}).get("turns") or []
        if not turns:
            return None
        t0 = turns[0]
        x0 = [int(x) for x in (t0.get("prompt_token_ids") or [])]
        y0 = [int(x) for x in (t0.get("output_token_ids") or [])]
        raw_body = t0.get("raw_body")
        if isinstance(raw_body, str):
            try:
                raw_body = json.loads(raw_body)
            except Exception:
                raw_body = {}
        temp = None
        if isinstance(raw_body, dict):
            temp = raw_body.get("temperature")
        moe_meta = meta.get("moe_sidecar_meta") or {}
        valid_lens = moe_meta.get("turn_moe_valid_lens") or []
        valid_len_t0 = int(valid_lens[0]) if (valid_lens and valid_lens[0] is not None) else None
        raw_comp = t0.get("completion_tokens")
        exp_c = int(raw_comp) if raw_comp is not None else len(y0)
        raw_wsl = t0.get("worker_sampled_len")
        worker_sampled_len = int(raw_wsl) if raw_wsl is not None else len(y0)
        moe_t0 = None
        if moe_p.is_file():
            moe_arr = np.load(io.BytesIO(_zstd_read_bytes(moe_p)))
            t_idx = moe_meta.get("turn_moe_index") or []
            if t_idx:
                _, _, s_row, n_rows = t_idx[0]
                moe_t0 = moe_arr[int(s_row) : int(s_row) + int(n_rows)]
            else:
                moe_t0 = moe_arr
        return {
            "x0": x0,
            "y0": y0,
            "temperature": None if temp is None else float(temp),
            "moe_t0": moe_t0,
            "valid_len": valid_len_t0,
            "completion_tokens": exp_c,
            "worker_sampled_len": worker_sampled_len,
        }
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze 4-Engine Solo Consistency Results")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--roster", type=Path, required=True)
    args = ap.parse_args()

    out_root = args.out_root.resolve()
    roster = _load_json(args.roster)["tasks"]
    slugs = [t["slug"] for t in roster]
    slug_meta = {t["slug"]: t for t in roster}

    # Load all summaries
    live_by_eng: dict[str, dict[str, dict[str, Any]]] = {}
    rep_non_by_eng: dict[str, dict[str, dict[str, Any]]] = {}
    rep_moe_by_eng: dict[str, dict[str, dict[str, Any]]] = {}
    rep_audits: dict[str, dict[str, Any]] = {}

    for eng in ENGINES:
        live_p = out_root / eng / "record_solo_summary.json"
        non_p = out_root / eng / "replay_non_moe_summary.json"
        moe_p = out_root / eng / "replay_moe_summary.json"
        live_by_eng[eng] = (
            {r["slug"]: r for r in _load_json(live_p).get("tasks", [])} if live_p.is_file() else {}
        )
        if non_p.is_file():
            d = _load_json(non_p)
            rep_non_by_eng[eng] = {r["slug"]: r for r in d.get("tasks", [])}
            rep_audits.setdefault(eng, {})["replay_non_moe"] = d.get("audit", {})
        else:
            rep_non_by_eng[eng] = {}
        if moe_p.is_file():
            d = _load_json(moe_p)
            rep_moe_by_eng[eng] = {r["slug"]: r for r in d.get("tasks", [])}
            rep_audits.setdefault(eng, {})["replay_moe"] = d.get("audit", {})
        else:
            rep_moe_by_eng[eng] = {}

    # 1. Macro Correctness & Trajectory Stats (per engine, overall & per family)
    macro_per_engine: dict[str, Any] = {}
    for eng in ENGINES:
        recs = [live_by_eng[eng][s] for s in slugs if s in live_by_eng[eng]]
        fam_stats = {}
        for fam in FAMILIES:
            sub = [r for r in recs if r["benchmark"] == fam]
            if not sub:
                continue
            scores = [float(r["score"]) for r in sub if r.get("score") is not None]
            ag_s = [float(r["solo_agent_s"]) for r in sub if r.get("solo_agent_s") is not None]
            calls = [int(r["llm_calls"]) for r in sub if r.get("llm_calls") is not None]
            outs = [int(r["total_output_tokens"]) for r in sub if r.get("total_output_tokens") is not None]
            fam_stats[fam] = {
                "n": len(sub),
                "passed": sum(1 for r in sub if r.get("passed") is True),
                "pass_rate": round(sum(1 for r in sub if r.get("passed") is True) / len(sub), 4),
                "mean_score": round(statistics.fmean(scores), 4) if scores else None,
                "mean_agent_s": round(statistics.fmean(ag_s), 3) if ag_s else None,
                "sum_agent_s": round(sum(ag_s), 3) if ag_s else None,
                "mean_llm_calls": round(statistics.fmean(calls), 2) if calls else None,
                "mean_out_tokens": round(statistics.fmean(outs), 1) if outs else None,
            }
        all_scores = [float(r["score"]) for r in recs if r.get("score") is not None]
        all_ag = [float(r["solo_agent_s"]) for r in recs if r.get("solo_agent_s") is not None]
        macro_per_engine[eng] = {
            "n_completed": len(recs),
            "passed": sum(1 for r in recs if r.get("passed") is True),
            "pass_rate": round(sum(1 for r in recs if r.get("passed") is True) / max(1, len(recs)), 4),
            "mean_score": round(statistics.fmean(all_scores), 4) if all_scores else None,
            "sum_agent_s": round(sum(all_ag), 3) if all_ag else None,
            "by_family": fam_stats,
        }

    # 2. Pairwise & 4-Way Pass/Fail Agreement + Divergence Cases
    common_slugs = [s for s in slugs if all(s in live_by_eng[e] for e in ENGINES)]
    four_way_exact = 0
    divergent_cases: list[dict[str, Any]] = []
    for s in common_slugs:
        pvals = {e: bool(live_by_eng[e][s].get("passed")) for e in ENGINES}
        if len(set(pvals.values())) == 1:
            four_way_exact += 1
        else:
            divergent_cases.append(
                {
                    "slug": s,
                    "benchmark": slug_meta[s]["benchmark"],
                    "tier_baseline": slug_meta[s]["tier"],
                    "passed": pvals,
                    "scores": {e: live_by_eng[e][s].get("score") for e in ENGINES},
                    "llm_calls": {e: live_by_eng[e][s].get("llm_calls") for e in ENGINES},
                    "out_tokens": {e: live_by_eng[e][s].get("total_output_tokens") for e in ENGINES},
                    "agent_s": {e: live_by_eng[e][s].get("solo_agent_s") for e in ENGINES},
                }
            )

    pairwise_agreement: dict[str, Any] = {}
    for e1, e2 in itertools.combinations(ENGINES, 2):
        a = [bool(live_by_eng[e1][s].get("passed")) for s in common_slugs]
        b = [bool(live_by_eng[e2][s].get("passed")) for s in common_slugs]
        agree = sum(1 for x, y in zip(a, b) if x == y) / max(1, len(common_slugs))
        kappa = _cohen_kappa(a, b)
        pairwise_agreement[f"{e1}_vs_{e2}"] = {
            "n": len(common_slugs),
            "exact_agree_rate": round(agree, 4),
            "cohen_kappa": round(kappa, 4) if kappa is not None else None,
        }

    # 3. Dual-Track Latency & Calibration Ratio T_solo^(e) / T_solo^(vLLM)
    dual_track_latency: dict[str, Any] = {}
    for eng in ENGINES:
        track_stats: dict[str, Any] = {}
        for tname, src_map, key in (
            ("record_solo", live_by_eng, "solo_agent_s"),
            ("replay_non_moe", rep_non_by_eng, "replay_agent_s"),
            ("replay_moe", rep_moe_by_eng, "replay_agent_s"),
        ):
            ratios_all: list[float] = []
            by_fam: dict[str, Any] = {}
            tot_e = 0.0
            tot_v = 0.0
            ttfts: list[float] = []
            itls: list[float] = []
            for fam in FAMILIES:
                f_ratios: list[float] = []
                f_te = 0.0
                f_tv = 0.0
                for s in slugs:
                    if slug_meta[s]["benchmark"] != fam:
                        continue
                    re_ = src_map[eng].get(s)
                    rv_ = src_map["vllm"].get(s)
                    if not re_:
                        continue
                    if re_.get("mean_ttft_ms") is not None:
                        ttfts.append(float(re_["mean_ttft_ms"]))
                    if re_.get("mean_itl_ms") is not None:
                        itls.append(float(re_["mean_itl_ms"]))
                    if re_.get(key) is not None and rv_ and rv_.get(key) is not None and float(rv_[key]) > 0:
                        te = float(re_[key])
                        tv = float(rv_[key])
                        f_ratios.append(te / tv)
                        ratios_all.append(te / tv)
                        f_te += te
                        f_tv += tv
                        tot_e += te
                        tot_v += tv
                if f_ratios:
                    by_fam[fam] = {
                        "n": len(f_ratios),
                        "sum_s": round(f_te, 2),
                        "sum_ratio_vs_vllm": round(f_te / f_tv, 4),
                        "median_ratio_vs_vllm": round(statistics.median(f_ratios), 4),
                        "mean_ratio_vs_vllm": round(statistics.fmean(f_ratios), 4),
                    }
            track_stats[tname] = {
                "n": len(ratios_all),
                "total_s": round(tot_e, 2),
                "total_ratio_vs_vllm": round(tot_e / tot_v, 4) if tot_v > 0 else None,
                "median_ratio_vs_vllm": round(statistics.median(ratios_all), 4) if ratios_all else None,
                "mean_ratio_vs_vllm": round(statistics.fmean(ratios_all), 4) if ratios_all else None,
                "mean_ttft_ms": round(statistics.fmean(ttfts), 2) if ttfts else None,
                "mean_itl_ms": round(statistics.fmean(itls), 2) if itls else None,
                "by_family": by_fam,
            }
        # MoE Overhead: replay_moe / replay_non_moe
        moe_overheads = []
        for s in slugs:
            rn = rep_non_by_eng[eng].get(s)
            rm = rep_moe_by_eng[eng].get(s)
            if rn and rm and rn.get("replay_agent_s") and rm.get("replay_agent_s") and rn["replay_agent_s"] > 0:
                moe_overheads.append(float(rm["replay_agent_s"]) / float(rn["replay_agent_s"]))
        track_stats["moe_replay_vs_non_moe_median_ratio"] = (
            round(statistics.median(moe_overheads), 4) if moe_overheads else None
        )
        dual_track_latency[eng] = track_stats

    # 4. Micro-Level Consistency (Turn-0 X_0, Y_0 LCP, 40-Layer MoE Top-8 Jaccard)
    print("Loading Turn-0 micro token & MoE data across 4 engines ...", flush=True)
    micro_cache: dict[str, dict[str, dict[str, Any]]] = {e: {} for e in ENGINES}
    for eng in ENGINES:
        exp_root = out_root / eng / "record_solo"
        for s in common_slugs:
            m = _load_turn0_micro(exp_root, s)
            if m is not None:
                micro_cache[eng][s] = m

    micro_pairwise: dict[str, Any] = {}
    for e1, e2 in itertools.combinations(ENGINES, 2):
        x0_exact = 0
        x0_len_deltas: list[int] = []
        y0_stats = {"temp0": [], "temp_pos": [], "none": [], "all": []}
        prefill_jacc_layer_sum = np.zeros(40, dtype=np.float64)
        prefill_jacc_tok_cnt = 0
        decode_jacc_layer_sum = np.zeros(40, dtype=np.float64)
        decode_jacc_tok_cnt = 0
        n_pairs = 0

        for s in common_slugs:
            m1 = micro_cache[e1].get(s)
            m2 = micro_cache[e2].get(s)
            if not (m1 and m2):
                continue
            n_pairs += 1
            x1, y1, moe1 = m1["x0"], m1["y0"], m1["moe_t0"]
            x2, y2, moe2 = m2["x0"], m2["y0"], m2["moe_t0"]
            x_same = (x1 == x2)
            if x_same:
                x0_exact += 1
            x0_len_deltas.append(len(x2) - len(x1))

            lx = _lcp_len(x1, x2)
            ly = _lcp_len(y1, y2) if x_same else 0
            min_y = min(len(y1), len(y2))
            y_exact = bool(x_same and y1 == y2)
            y_ratio = (ly / min_y) if (x_same and min_y > 0) else 0.0
            t_val = m1["temperature"]
            bucket = "none" if t_val is None else ("temp0" if t_val == 0.0 else "temp_pos")
            if x_same:
                rec_y = (y_exact, ly, min_y, y_ratio)
                y0_stats[bucket].append(rec_y)
                y0_stats["all"].append(rec_y)

            if moe1 is not None and moe2 is not None and moe1.ndim == 3 and moe2.ndim == 3:
                def _eff_valid_rows(m: dict[str, Any], arr: np.ndarray, x: list[int], y: list[int]) -> int:
                    vlen = m.get("valid_len")
                    if vlen is not None:
                        return max(0, min(int(vlen), int(arr.shape[0])))
                    wsl = m.get("worker_sampled_len")
                    raw_y_len = int(wsl) if wsl is not None else len(y)
                    return max(0, min(len(x) + raw_y_len - 1, int(arr.shape[0])))

                lim1 = _eff_valid_rows(m1, moe1, x1, y1)
                lim2 = _eff_valid_rows(m2, moe2, x2, y2)
                # Prefill shared prefix Jaccard (excludes unforwarded last token when len(y) == 0)
                pf_n = min(lx, lim1, lim2)
                if pf_n > 0:
                    j_pf = _jaccard_topk_batch(moe1[:pf_n], moe2[:pf_n])
                    prefill_jacc_layer_sum += j_pf.sum(axis=0)
                    prefill_jacc_tok_cnt += pf_n
                # Decode shared prefix Jaccard (strictly when X_0 matches; excludes unforwarded last token)
                if x_same and ly > 0:
                    d_start = len(x1)
                    dec_n = min(ly, max(0, lim1 - d_start), max(0, lim2 - d_start))
                    if dec_n > 0:
                        j_dec = _jaccard_topk_batch(
                            moe1[d_start : d_start + dec_n],
                            moe2[d_start : d_start + dec_n],
                        )
                        decode_jacc_layer_sum += j_dec.sum(axis=0)
                        decode_jacc_tok_cnt += dec_n

        def _agg_y(lst: list[tuple[bool, int, int, float]]) -> dict[str, Any]:
            if not lst:
                return {"n": 0}
            return {
                "n": len(lst),
                "y0_exact_match_rate": round(sum(1 for x in lst if x[0]) / len(lst), 4),
                "mean_lcp_tokens": round(statistics.fmean(x[1] for x in lst), 2),
                "median_lcp_tokens": round(statistics.median(x[1] for x in lst), 2),
                "mean_lcp_ratio": round(statistics.fmean(x[3] for x in lst), 4),
                "median_lcp_ratio": round(statistics.median(x[3] for x in lst), 4),
            }

        pf_per_layer = (
            [round(float(x), 4) for x in (prefill_jacc_layer_sum / prefill_jacc_tok_cnt)]
            if prefill_jacc_tok_cnt > 0
            else []
        )
        dec_per_layer = (
            [round(float(x), 4) for x in (decode_jacc_layer_sum / decode_jacc_tok_cnt)]
            if decode_jacc_tok_cnt > 0
            else []
        )
        micro_pairwise[f"{e1}_vs_{e2}"] = {
            "n_tasks_compared": n_pairs,
            "x0_exact_match_rate": round(x0_exact / max(1, n_pairs), 4),
            "x0_len_delta_mean": round(statistics.fmean(x0_len_deltas), 2) if x0_len_deltas else None,
            "x0_len_delta_min_max": [min(x0_len_deltas), max(x0_len_deltas)] if x0_len_deltas else None,
            "y0_when_x0_exact": {k: _agg_y(v) for k, v in y0_stats.items()},
            "moe_top8_jaccard_prefill": {
                "tokens": prefill_jacc_tok_cnt,
                "mean_all_layers": round(float(np.mean(pf_per_layer)), 4) if pf_per_layer else None,
                "min_layer": round(float(np.min(pf_per_layer)), 4) if pf_per_layer else None,
                "max_layer": round(float(np.max(pf_per_layer)), 4) if pf_per_layer else None,
                "per_layer": pf_per_layer,
            },
            "moe_top8_jaccard_decode": {
                "tokens": decode_jacc_tok_cnt,
                "mean_all_layers": round(float(np.mean(dec_per_layer)), 4) if dec_per_layer else None,
                "min_layer": round(float(np.min(dec_per_layer)), 4) if dec_per_layer else None,
                "max_layer": round(float(np.max(dec_per_layer)), 4) if dec_per_layer else None,
                "per_layer": dec_per_layer,
            },
        }

    # 5. Export per-task CSV matrix
    csv_path = out_root / "per_task_matrix.csv"
    fieldnames = ["slug", "benchmark", "case_id", "tier_baseline"]
    for eng in ENGINES:
        fieldnames.extend(
            [
                f"{eng}_passed",
                f"{eng}_score",
                f"{eng}_live_s",
                f"{eng}_rep_non_s",
                f"{eng}_rep_moe_s",
                f"{eng}_calls",
                f"{eng}_out_tok",
            ]
        )
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for t in roster:
            s = t["slug"]
            row = {
                "slug": s,
                "benchmark": t["benchmark"],
                "case_id": t["case_id"],
                "tier_baseline": t["tier"],
            }
            for eng in ENGINES:
                rl = live_by_eng[eng].get(s, {})
                rn = rep_non_by_eng[eng].get(s, {})
                rm = rep_moe_by_eng[eng].get(s, {})
                row[f"{eng}_passed"] = rl.get("passed")
                row[f"{eng}_score"] = rl.get("score")
                row[f"{eng}_live_s"] = rl.get("solo_agent_s")
                row[f"{eng}_rep_non_s"] = rn.get("replay_agent_s")
                row[f"{eng}_rep_moe_s"] = rm.get("replay_agent_s")
                row[f"{eng}_calls"] = rl.get("llm_calls")
                row[f"{eng}_out_tok"] = rl.get("total_output_tokens")
            w.writerow(row)

    result = {
        "total_roster_tasks": len(roster),
        "common_4engine_tasks": len(common_slugs),
        "four_way_exact_pass_agreement_count": four_way_exact,
        "four_way_exact_pass_agreement_rate": round(four_way_exact / max(1, len(common_slugs)), 4),
        "macro_per_engine": macro_per_engine,
        "pairwise_pass_agreement": pairwise_agreement,
        "dual_track_latency": dual_track_latency,
        "replay_audits": rep_audits,
        "micro_pairwise": micro_pairwise,
        "divergent_cases_count": len(divergent_cases),
        "divergent_cases": divergent_cases,
    }
    out_json = out_root / "consistency_analysis.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved analysis JSON: {out_json}", flush=True)
    print(f"Saved per-task CSV : {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
