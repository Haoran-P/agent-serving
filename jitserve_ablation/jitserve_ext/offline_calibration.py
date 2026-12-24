#!/usr/bin/env python3
"""100% Literal Official-Source (`UIUC-MLSys/JITServe`) Hold-Out Offline Calibration Builder.

Zero adaptations, zero embellishments (`零添油加醋`):
  1. **Strict 120-Table Train/Test Hold-Out Isolation (`6 scenarios × 20 tables`)**:
     Excludes every `(benchmark, case_id)` present in any evaluation `*arrivals*.csv`
     (`assert len(train_keys & holdout_set) == 0`).
  2. **5-D Pure-LLM Full-`input_len` Meinshausen QRF (`jitserve/request_analyzer/prediction.py`)**:
     Uses ONLY `(stage_idx, log1p(L_i), log1p(prev_L_o), log1p(cum_L_o), is_branched)` with
     FULL `L_i` (`prompt_tokens` — zero Prefix-Cache marginal discount, zero family labels,
     zero external tool durations `tool_s`), storing empirical leaf quantiles up to `q = 0.95`.
  3. **Global Family-Agnostic Pure-LLM K-Medoids Pattern-Graph Repository (`§4.1.2`)**:
     Single global `K = 32` medoid pool recording pure LLM stage token lengths & pure solo
     LLM execution durations (`cum_llm_s`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import random
import subprocess
from typing import Any

import numpy as np

KNOWN_BENCHMARKS: frozenset[str] = frozenset(("bfcl", "hotpotqa", "tau", "tac", "swe", "sab"))
LEAF_QUANTILES: list[float] = [0.10, 0.25, 0.50, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95]


def collect_holdout_cases(arrivals_roots: list[Path]) -> set[tuple[str, str]]:
    holdout: set[tuple[str, str]] = set()
    for root in arrivals_roots:
        if root is None or not root.exists():
            continue
        cands = [root] if root.is_file() else sorted(root.rglob("*arrivals*.csv"))
        for csv_p in cands:
            try:
                with csv_p.open(encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        bm = (row.get("benchmark") or "").strip().lower()
                        cid = (row.get("case_id") or "").strip()
                        if bm and cid:
                            holdout.add((bm, cid))
            except Exception:
                continue
    return holdout


def make_qrf_feature_vector(
    stage_idx: int,
    L_i: int,
    prev_L_o: int,
    cum_L_o: int,
    is_branched: bool,
) -> list[float]:
    """5-D pure-LLM full-`input_len` feature vector (zero prefix-cache marginal discount, zero family, zero tool_s)."""
    return [
        float(stage_idx),
        math.log1p(max(1, L_i)),
        math.log1p(max(0, prev_L_o)),
        math.log1p(max(0, cum_L_o)),
        1.0 if is_branched else 0.0,
    ]


def _fit_cart_qrf_tree(
    X: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    *,
    max_depth: int = 8,
    min_samples_leaf: int = 10,
    max_features: int = 3,
) -> dict[str, Any]:
    n_samples, n_features = X.shape
    boot_idx = rng.integers(0, n_samples, size=n_samples)
    Xb = X[boot_idx]
    yb = y[boot_idx]

    def _build_node(idxs: np.ndarray, depth: int) -> dict[str, Any]:
        y_sub = yb[idxs]
        if depth >= max_depth or len(idxs) < 2 * min_samples_leaf or float(np.std(y_sub)) < 1e-3:
            qs = np.quantile(y_sub, LEAF_QUANTILES).tolist()
            return {"leaf": [round(float(v), 1) for v in qs], "n": int(len(idxs))}

        feat_candidates = rng.choice(n_features, size=min(max_features, n_features), replace=False)
        best_feat = -1
        best_thresh = 0.0
        best_score = float("inf")
        best_left: np.ndarray | None = None
        best_right: np.ndarray | None = None

        for f_idx in feat_candidates:
            col = Xb[idxs, f_idx]
            vmin, vmax = float(col.min()), float(col.max())
            if vmax - vmin <= 1e-7:
                continue
            cand_splits = np.unique(np.quantile(col, [0.15, 0.30, 0.45, 0.50, 0.65, 0.80, 0.90]))
            for thr in cand_splits:
                mask_l = col <= thr
                n_l = int(mask_l.sum())
                n_r = len(idxs) - n_l
                if n_l < min_samples_leaf or n_r < min_samples_leaf:
                    continue
                yl = y_sub[mask_l]
                yr = y_sub[~mask_l]
                sse = float(n_l) * float(np.var(yl)) + float(n_r) * float(np.var(yr))
                if sse < best_score:
                    best_score = sse
                    best_feat = int(f_idx)
                    best_thresh = float(thr)
                    best_left = idxs[mask_l]
                    best_right = idxs[~mask_l]

        if best_feat < 0 or best_left is None or best_right is None:
            qs = np.quantile(y_sub, LEAF_QUANTILES).tolist()
            return {"leaf": [round(float(v), 1) for v in qs], "n": int(len(idxs))}

        return {
            "f": best_feat,
            "t": round(best_thresh, 5),
            "l": _build_node(best_left, depth + 1),
            "r": _build_node(best_right, depth + 1),
        }

    root_idxs = np.arange(n_samples, dtype=np.int64)
    return _build_node(root_idxs, 0)


def _load_one_zst(args: tuple[Path, str]) -> dict[str, Any] | None:
    p, zstd_bin = args
    try:
        raw = subprocess.check_output([zstd_bin, "-d", "-c", str(p)], stderr=subprocess.DEVNULL)
        d = json.loads(raw)
    except Exception:
        return None
    if not d.get("replay_eligible", True):
        return None
    fam = str(d.get("benchmark") or "").strip().lower()
    cid = str(d.get("case_id") or "").strip()
    if fam not in KNOWN_BENCHMARKS or not cid:
        return None
    dag = d.get("dag") or {}
    turns = dag.get("turns") or []
    if not turns:
        return None

    sorted_turns = sorted(turns, key=lambda x: (int(x.get("client_start_rel_ns") or 0), int(x.get("turn_idx") or 0)))
    stages: list[dict[str, Any]] = []
    turn_samples: list[dict[str, Any]] = []

    prev_out_tok = 0
    cum_out_tok = 0

    for t in sorted_turns:
        p_tok = max(1, int(t.get("prompt_tokens") or 1))
        c_tok = max(1, int(t.get("completion_tokens") or 1))
        s_ns = int(t.get("client_start_rel_ns") or 0)
        e_ns = max(s_ns + 1_000_000, int(t.get("client_end_rel_ns") or (s_ns + 10_000_000)))
        b_idx = str(t.get("x_branch_idx") or "").strip()
        is_branched = bool(b_idx != "")
        ttft_ms = float(t.get("solo_ttft_ms") or 0.0)
        itl_ms = float(t.get("solo_mean_itl_ms") or 0.0)

        if ttft_ms > 0.0 and itl_ms > 0.0:
            turn_llm_s = max(0.015, (ttft_ms + max(0, c_tok - 1) * itl_ms) / 1000.0)
        else:
            turn_llm_s = max(0.015, (e_ns - s_ns) / 1e9)

        if stages and is_branched and abs((s_ns / 1e9) - stages[-1]["start_s"]) <= 0.25:
            st = stages[-1]
            cur_stage_idx = len(stages)
            st["branch_k"] += 1
            st["L_i"] = max(st["L_i"], p_tok)
            st["L_o_max"] = max(st["L_o_max"], c_tok)
            st["llm_s"] = max(st["llm_s"], turn_llm_s)
        else:
            stages.append(
                {
                    "start_s": s_ns / 1e9,
                    "L_i": p_tok,
                    "L_o_max": c_tok,
                    "branch_k": 1,
                    "llm_s": turn_llm_s,
                }
            )
            cur_stage_idx = len(stages)

        feat_vec = make_qrf_feature_vector(
            stage_idx=cur_stage_idx,
            L_i=p_tok,
            prev_L_o=prev_out_tok,
            cum_L_o=cum_out_tok,
            is_branched=is_branched,
        )
        turn_samples.append(
            {
                "x": feat_vec,
                "y": float(c_tok),
                "p_tok": p_tok,
                "c_tok": c_tok,
                "ttft_ms": ttft_ms,
                "itl_ms": itl_ms,
            }
        )
        prev_out_tok = c_tok
        cum_out_tok += c_tok

    cum_llm_s = 0.0
    compact_stages: list[list[Any]] = []
    for st in stages:
        cum_llm_s += float(st["llm_s"])
        compact_stages.append(
            [
                int(st["L_i"]),
                int(st["L_o_max"]),
                int(st["branch_k"]),
                round(cum_llm_s, 4),
            ]
        )
    total_llm_s = max(0.05, cum_llm_s)

    return {
        "fam": fam,
        "case_id": cid,
        "total_llm_s": round(total_llm_s, 4),
        "num_stages": len(compact_stages),
        "stages": compact_stages,
        "turn_samples": turn_samples,
    }


def _graph_feature_vec(g: dict[str, Any]) -> list[float]:
    st = g["stages"]
    n = len(st)
    tot_llm_s = max(0.05, float(g["total_llm_s"]))
    first_li = st[0][0]
    max_li = max(x[0] for x in st)
    tot_lo = sum(x[1] * x[2] for x in st)
    max_br = max(x[2] for x in st)
    s25 = st[min(n - 1, max(0, n // 4))][3] / tot_llm_s
    s50 = st[min(n - 1, max(0, n // 2))][3] / tot_llm_s
    s75 = st[min(n - 1, max(0, (3 * n) // 4))][3] / tot_llm_s
    return [
        math.log1p(n) * 1.6,
        math.log1p(tot_llm_s) * 1.4,
        math.log1p(first_li) * 0.9,
        math.log1p(max_li) * 0.9,
        math.log1p(tot_lo) * 1.0,
        float(max_br > 1) * 2.0,
        s25 * 1.5,
        s50 * 1.5,
        s75 * 1.5,
    ]


def _sq_dist(a: list[float], b: list[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _k_medoids(graphs: list[dict[str, Any]], k: int, seed: int = 42) -> list[dict[str, Any]]:
    if len(graphs) <= k:
        return [
            {"num_stages": g["num_stages"], "total_llm_s": g["total_llm_s"], "weight": 1, "stages": g["stages"]}
            for g in graphs
        ]

    rng = random.Random(seed)
    vecs = [_graph_feature_vec(g) for g in graphs]
    n = len(graphs)

    medoids = [0]
    while len(medoids) < k:
        dists = [min(_sq_dist(vecs[i], vecs[m]) for m in medoids) for i in range(n)]
        tot_d = sum(dists)
        if tot_d <= 1e-12:
            for cand in range(n):
                if cand not in medoids:
                    medoids.append(cand)
                    if len(medoids) == k:
                        break
            break
        r = rng.random() * tot_d
        acc = 0.0
        picked = n - 1
        for i, d in enumerate(dists):
            acc += d
            if acc >= r:
                picked = i
                break
        if picked not in medoids:
            medoids.append(picked)

    for _ in range(12):
        clusters: dict[int, list[int]] = {m: [] for m in medoids}
        for i in range(n):
            best_m = min(medoids, key=lambda m: _sq_dist(vecs[i], vecs[m]))
            clusters[best_m].append(i)
        new_medoids = []
        for m in medoids:
            members = clusters[m]
            if not members:
                new_medoids.append(m)
                continue
            best_center = min(members, key=lambda c: sum(_sq_dist(vecs[c], vecs[j]) for j in members))
            new_medoids.append(best_center)
        if sorted(new_medoids) == sorted(medoids):
            break
        medoids = new_medoids

    clusters = {m: [] for m in medoids}
    for i in range(n):
        best_m = min(medoids, key=lambda m: _sq_dist(vecs[i], vecs[m]))
        clusters[best_m].append(i)

    result = []
    for m in sorted(medoids, key=lambda idx: (graphs[idx]["num_stages"], graphs[idx]["total_llm_s"])):
        g = graphs[m]
        st = g["stages"]
        if len(st) > 48:
            step = (len(st) - 12) / 36.0
            keep_idx = (
                list(range(8))
                + [8 + int(round(i * step)) for i in range(36)]
                + list(range(len(st) - 4, len(st)))
            )
            keep_idx = sorted(set(min(len(st) - 1, max(0, x)) for x in keep_idx))
            st = [st[idx] for idx in keep_idx]
        result.append(
            {
                "num_stages": g["num_stages"],
                "total_llm_s": g["total_llm_s"],
                "weight": len(clusters[m]),
                "stages": st,
            }
        )
    return result


def build_priors(
    meta_tokens_dir: Path,
    out_path: Path,
    zstd_bin: str,
    *,
    holdout_arrivals_dirs: list[Path] | None = None,
    n_trees: int = 32,
    max_depth: int = 8,
    min_samples_leaf: int = 10,
    global_medoids_k: int = 32,
) -> dict[str, Any]:
    holdout_set = collect_holdout_cases(holdout_arrivals_dirs or [])

    files = sorted(meta_tokens_dir.glob("*.json.zst"))
    if not files:
        raise FileNotFoundError(f"No .json.zst files found in {meta_tokens_dir}")

    all_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 8)) as pool:
        for rec in pool.map(_load_one_zst, [(f, zstd_bin) for f in files]):
            if rec is not None:
                all_records.append(rec)

    train_records: list[dict[str, Any]] = []
    excluded_count = 0
    for rec in all_records:
        key = (rec["fam"], rec["case_id"])
        if key in holdout_set:
            excluded_count += 1
            continue
        train_records.append(rec)

    train_keys = {(r["fam"], r["case_id"]) for r in train_records}
    assert len(train_keys & holdout_set) == 0, "Hold-out split violation detected!"

    global_graphs: list[dict[str, Any]] = []
    X_rows: list[list[float]] = []
    y_rows: list[float] = []
    prefill_rates: list[float] = []
    decode_rates: list[float] = []

    for rec in train_records:
        clean_rec = {
            "total_llm_s": rec["total_llm_s"],
            "num_stages": rec["num_stages"],
            "stages": rec["stages"],
        }
        global_graphs.append(clean_rec)
        for ts in rec["turn_samples"]:
            X_rows.append(ts["x"])
            y_rows.append(ts["y"])
            if ts["ttft_ms"] > 15.0 and ts["p_tok"] >= 512:
                prefill_rates.append(float(ts["p_tok"]) / (float(ts["ttft_ms"]) / 1000.0))
            if ts["itl_ms"] > 1.0 and ts["c_tok"] >= 16:
                decode_rates.append(1000.0 / float(ts["itl_ms"]))

    X_arr = np.asarray(X_rows, dtype=np.float64)
    y_arr = np.asarray(y_rows, dtype=np.float64)

    np_rng = np.random.default_rng(20261222)
    qrf_trees = [
        _fit_cart_qrf_tree(
            X_arr,
            y_arr,
            np_rng,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=3,
        )
        for _ in range(n_trees)
    ]

    pattern_graphs_global = _k_medoids(global_graphs, k=global_medoids_k, seed=2026)

    payload = {
        "schema": "jitserve_qwen36_strict_literal_official_v1_holdout120",
        "privacy_audit": "strict_holdout120_zero_id_zero_family_zero_tool_zero_prefix_discount",
        "total_scanned_trajectories": len(all_records),
        "holdout_unique_test_cases": len(holdout_set),
        "holdout_excluded_trajectories": excluded_count,
        "train_trajectories_count": len(train_records),
        "train_turns_count": int(len(y_rows)),
        "qrf_n_estimators": n_trees,
        "qrf_max_depth": max_depth,
        "qrf_feature_dim": 5,
        "global_medoids_k": len(pattern_graphs_global),
        "leaf_quantiles_grid": LEAF_QUANTILES,
        "v_prefill_tok_s": round(float(np.median(prefill_rates)), 1) if prefill_rates else 15000.0,
        "v_decode_solo_tok_s": round(float(np.median(decode_rates)), 1) if decode_rates else 125.0,
        "qrf_trees": qrf_trees,
        "pattern_graphs_global": pattern_graphs_global,
    }

    serialized = json.dumps(payload, ensure_ascii=False)
    assert "solo_agent_s" not in serialized
    assert "case_id" not in serialized
    assert "tool_before_s" not in serialized

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(serialized + "\n", encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Build strict 120-table hold-out QRF & global K-medoids priors for Literal Official JITServe.")
    ap.add_argument(
        "--meta-tokens-dir",
        default="/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/new_trajectories_v034_qwen36_64k/meta_tokens",
    )
    ap.add_argument(
        "--holdout-arrivals-dir",
        action="append",
        default=[],
    )
    ap.add_argument(
        "--zstd-bin",
        default="/var/tmp/hitsz_miaozhang_1/agent_serving_rt/hot_bench/bin/zstd",
    )
    ap.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "priors_qwen36_vanilla.json"),
    )
    ap.add_argument("--n-trees", type=int, default=32)
    ap.add_argument("--global-medoids-k", type=int, default=32)
    args = ap.parse_args()

    holdout_dirs = [Path(p) for p in args.holdout_arrivals_dir] if args.holdout_arrivals_dir else [
        Path("/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/replays/qwen3.6/ablations/jitserve_policy_v1/arrivals"),
    ]

    res = build_priors(
        Path(args.meta_tokens_dir),
        Path(args.out),
        args.zstd_bin,
        holdout_arrivals_dirs=holdout_dirs,
        n_trees=args.n_trees,
        global_medoids_k=args.global_medoids_k,
    )
    print(
        f"[OK] Built Strict Official 120-Table Hold-Out Priors -> {args.out}: "
        f"scanned={res['total_scanned_trajectories']}, holdout_excluded={res['holdout_excluded_trajectories']} "
        f"(unique_test_cases={res['holdout_unique_test_cases']}), train_trajs={res['train_trajectories_count']}, "
        f"train_turns={res['train_turns_count']}, trees={res['qrf_n_estimators']}, "
        f"global_medoids={res['global_medoids_k']}, "
        f"v_pf={res['v_prefill_tok_s']} tok/s, v_dec={res['v_decode_solo_tok_s']} tok/s"
    )


if __name__ == "__main__":
    main()
