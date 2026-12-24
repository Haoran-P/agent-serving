#!/usr/bin/env python3
"""Sequential single-GPU M6 paired batch & arrival-density sweep.

Runs M6 (Branch Expansion & Convergence: 40% HotPotQA x LATS + 30% BFCL multi-turn +
20% SWE + 10% short BFCL, with non-replacement HotPotQA deck sampling, pre-t* LATS
branching shock wave, and paired U1-U4 probe batch across `none / normal / urgent`)
under `gpu_memory_utilization=0.95`, `max_num_seqs=48`, `max_num_batched_tokens=8192`.

Extracts:
  1. Scored-window single-step concurrent request width (`batch_width` peak & quantiles)
     and intra-task LATS MCTS concurrent fan-out width;
  2. Intra-task HotPotQA LATS Shared Prefix Cache Hit Rate & overall engine Prefix Cache Hit Rate;
  3. Request-level TTFT & ITL quantiles (overall and LATS-specific);
  4. Urgent Completion SLO attainment, Normal Goodput, and Paired U1-U4 Probe Batch comparison;
  5. Writes `bottleneck-analysis.json`, `sweep-summary.json`, `SWEEP_REPORT.md`, and `waveform.html`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.contracts import FILE_DATA_AUDIT_JSON, FILE_SLO_REPORT_JSON, atomic_write_json
from bench.harness.evaluator import _strip_worker_id, nearest_rank_quantile
from bench.harness.orchestrator import run_benchmark
from bench.harness.scenario_builder import VALID_BATCH_MODES, read_arrivals_csv
from scripts.run_m3_sweep import _dist, _read_jsonl, analyze_m3_run

SEC_NS = 1_000_000_000


def _is_probe_tag(scenario_tag: str) -> bool:
    return any(str(scenario_tag).endswith(f":{u}") for u in ("U1", "U2", "U3", "U4", "U5"))


def _parse_batch_modes(raw_modes: list[str]) -> list[str]:
    modes: list[str] = []
    for item in raw_modes:
        for part in str(item).split(","):
            m = part.strip().lower()
            if not m:
                continue
            if m not in VALID_BATCH_MODES:
                raise ValueError(f"Invalid batch_mode {m!r}; expected one of {VALID_BATCH_MODES}")
            if m not in modes:
                modes.append(m)
    if not modes:
        raise ValueError("At least one batch_mode must be provided")
    return modes


def analyze_m6_run(run_dir: Path, warmup_s: float = 60.0, scored_s: float = 240.0) -> dict[str, Any]:
    diag = analyze_m3_run(run_dir, warmup_s=warmup_s, scored_s=scored_s)
    run_cfg = json.loads((run_dir / "run-config.json").read_text(encoding="utf-8"))
    batch_mode = str(run_cfg.get("batch_mode") or "urgent")
    diag["batch_mode"] = batch_mode

    audit_path = run_dir / FILE_DATA_AUDIT_JSON
    audit_data = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
    diag["data_path_audit_checks"] = {
        "audit_passed": bool(audit_data.get("audit_passed", diag["audit_passed"])),
        "four_way_id_match_http200": audit_data.get("four_way_id_match_http200"),
        "privacy_boundary_verified": audit_data.get("privacy_boundary_verified"),
    }

    origin_ns = int(json.loads((run_dir / "run-start.json").read_text(encoding="utf-8"))["monotonic_ns"])
    s0 = origin_ns + int(round(warmup_s * SEC_NS))
    s1 = origin_ns + int(round((warmup_s + scored_s) * SEC_NS))

    # Arrival schedule inspection: HotPotQA non-replacement check & paired background SHA-256
    rows = read_arrivals_csv(run_dir / "arrivals.csv")
    row_by_tid = {r.run_task_id: r for r in rows}
    hp_case_ids = [r.case_id for r in rows if r.benchmark == "hotpotqa"]
    bg_sig_payload = json.dumps(
        [
            [r.offset_s, r.benchmark, r.case_id, r.priority, r.is_scored, round(r.solo_agent_s, 6), r.scenario_tag]
            for r in rows
            if not _is_probe_tag(r.scenario_tag)
        ],
        separators=(",", ":"),
    )
    bg_sha256 = hashlib.sha256(bg_sig_payload.encode("utf-8")).hexdigest()[:16]

    # Map request_id -> run_task_id -> benchmark
    gw_reqs = _read_jsonl(run_dir / "gateway-requests.jsonl")
    http_reqs = _read_jsonl(run_dir / "http-requests.jsonl")

    gw_by_rid: dict[str, dict[str, Any]] = {}
    for rec in gw_reqs:
        rid = str(rec.get("request_id") or "")
        if rid:
            gw_by_rid[rid] = rec

    http_by_rid: dict[str, dict[str, Any]] = {}
    for rec in http_reqs:
        rid = str(rec.get("request_id") or "")
        if rid:
            http_by_rid[rid] = rec

    known_req_ids: set[str] = set(gw_by_rid) | set(http_by_rid)

    def _tid_for_rid(rid: str) -> str:
        g = gw_by_rid.get(rid)
        if g and g.get("run_task_id"):
            return str(g["run_task_id"])
        h = http_by_rid.get(rid)
        if h and h.get("run_task_id"):
            return str(h["run_task_id"])
        return ""

    # TTFT & ITL inside scored window [s0, s1]
    ttft_ms_vals: list[float] = []
    itl_ms_vals: list[float] = []
    lats_ttft_ms_vals: list[float] = []
    lats_itl_ms_vals: list[float] = []
    scored_http200_rids: set[str] = set()
    all_http200_rids: set[str] = set()

    for r in http_reqs:
        if int(r.get("http_status") or 0) != 200:
            continue
        rid = str(r.get("request_id") or "")
        if rid:
            all_http200_rids.add(rid)
        tid = _tid_for_rid(rid)
        bench = row_by_tid[tid].benchmark if tid in row_by_tid else ""
        st_ns = int(r.get("server_arrival_ns") or r.get("start_ns") or 0)
        if s0 <= st_ns <= s1:
            if rid:
                scored_http200_rids.add(rid)
            m = r.get("metrics") or {}
            if m.get("time_to_first_token_ms") is not None:
                v_ttft = float(m["time_to_first_token_ms"])
                ttft_ms_vals.append(v_ttft)
                if bench == "hotpotqa":
                    lats_ttft_ms_vals.append(v_ttft)
            if m.get("mean_itl_ms") is not None and float(m["mean_itl_ms"]) > 0:
                v_itl = float(m["mean_itl_ms"])
                itl_ms_vals.append(v_itl)
                if bench == "hotpotqa":
                    lats_itl_ms_vals.append(v_itl)

    # Parse gpu-worker-steps.jsonl for:
    #   1) per-step batch_width inside [s0, s1]
    #   2) intra-task LATS concurrent branch width per step & per task
    #   3) exact per-request computed prefill tokens -> LATS Shared Prefix Cache Hit Rate
    step_batch_widths: list[float] = []
    lats_step_total_reqs: list[float] = []
    lats_step_max_intra_task: list[float] = []
    lats_task_peak_width: dict[str, int] = defaultdict(int)
    worker_prefill_by_rid: Counter[str] = Counter()

    worker_steps_path = run_dir / "gpu-worker-steps.jsonl"
    if worker_steps_path.is_file():
        with worker_steps_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                st = json.loads(line)
                at = int(st["at_ns"])
                t_map: dict[str, Any] = st.get("tokens_by_request") or {}
                p_map: dict[str, Any] = st.get("prefill_by_request") or {}
                if not t_map:
                    continue

                step_hp_counts: Counter[str] = Counter()
                for internal_id in t_map:
                    rid = _strip_worker_id(internal_id, known_req_ids)
                    p_tok = int(p_map.get(internal_id, 0))
                    if p_tok > 0:
                        worker_prefill_by_rid[rid] += p_tok
                    tid = _tid_for_rid(rid)
                    if tid in row_by_tid and row_by_tid[tid].benchmark == "hotpotqa":
                        step_hp_counts[tid] += 1

                for tid, cnt in step_hp_counts.items():
                    if cnt > lats_task_peak_width[tid]:
                        lats_task_peak_width[tid] = cnt

                if s0 <= at <= s1:
                    bw = float(len(t_map))
                    step_batch_widths.append(bw)
                    hp_tot = float(sum(step_hp_counts.values()))
                    lats_step_total_reqs.append(hp_tot)
                    if step_hp_counts:
                        lats_step_max_intra_task.append(float(max(step_hp_counts.values())))

    # Compute exact family-level Prefix Cache Hit Rate: 1 - (computed_prefill / prompt_tokens)
    def _prefix_stats_for_rids(rid_set: set[str], family_filter: str | None = None) -> dict[str, Any]:
        prompt_sum = 0
        computed_sum = 0
        req_cnt = 0
        for rid in rid_set:
            tid = _tid_for_rid(rid)
            bench = row_by_tid[tid].benchmark if tid in row_by_tid else ""
            if family_filter is not None and bench != family_filter:
                continue
            usage = (http_by_rid.get(rid) or {}).get("usage") or {}
            p_tok = int(usage.get("prompt_tokens") or 0)
            if p_tok <= 0:
                continue
            c_tok = min(p_tok, int(worker_prefill_by_rid.get(rid, 0)))
            prompt_sum += p_tok
            computed_sum += c_tok
            req_cnt += 1
        hit_rate = round((prompt_sum - computed_sum) / prompt_sum, 4) if prompt_sum > 0 else None
        return {
            "requests": req_cnt,
            "prompt_tokens": prompt_sum,
            "computed_prefill_tokens": computed_sum,
            "cached_tokens": prompt_sum - computed_sum,
            "prefix_cache_hit_rate": hit_rate,
        }

    lats_prefix_scored = _prefix_stats_for_rids(scored_http200_rids, family_filter="hotpotqa")
    lats_prefix_total = _prefix_stats_for_rids(all_http200_rids, family_filter="hotpotqa")
    by_family_prefix_scored = {
        fam: _prefix_stats_for_rids(scored_http200_rids, family_filter=fam)
        for fam in ("hotpotqa", "bfcl", "swe")
    }

    n_steps = max(1, len(step_batch_widths))
    per_lats_peaks = [float(v) for v in lats_task_peak_width.values()]

    diag["hotpotqa_arrivals"] = {
        "total": len(hp_case_ids),
        "distinct": len(set(hp_case_ids)),
        "duplicate_count": len(hp_case_ids) - len(set(hp_case_ids)),
        "bg_schedule_sha256": bg_sha256,
    }
    diag["branching_mechanics_scored_window"] = {
        "num_gpu_steps_scored": len(step_batch_widths),
        "batch_width": _dist(step_batch_widths),
        "batch_width_ge_16_frac": round(sum(1 for x in step_batch_widths if x >= 16.0) / n_steps, 4),
        "batch_width_ge_24_frac": round(sum(1 for x in step_batch_widths if x >= 24.0) / n_steps, 4),
        "batch_width_ge_32_frac": round(sum(1 for x in step_batch_widths if x >= 32.0) / n_steps, 4),
        "lats_concurrent_requests_per_step": _dist(lats_step_total_reqs),
        "lats_intra_task_width_active_steps": _dist(lats_step_max_intra_task),
        "per_lats_task_peak_concurrency": _dist(per_lats_peaks),
        "lats_prefix_cache_scored": lats_prefix_scored,
        "lats_prefix_cache_total": lats_prefix_total,
        "by_family_prefix_cache_scored": by_family_prefix_scored,
        "ttft_ms": _dist(ttft_ms_vals),
        "itl_ms": _dist(itl_ms_vals),
        "lats_ttft_ms": _dist(lats_ttft_ms_vals),
        "lats_itl_ms": _dist(lats_itl_ms_vals),
    }

    # Include Urgent P99 slowdown from slo-evaluation.json
    slo_raw = json.loads((run_dir / FILE_SLO_REPORT_JSON).read_text(encoding="utf-8"))
    diag["urgent_slo"]["slowdown"] = slo_raw["urgent"]["slowdown"]
    diag["by_benchmark"] = slo_raw.get("by_benchmark", {})

    atomic_write_json(run_dir / "bottleneck-analysis.json", diag)
    return diag


def build_m6_markdown(results: list[dict[str, Any]], sweep_root: Path) -> str:
    max_seqs_hdr = results[0].get("max_num_seqs", 48) if results else 48
    lines = [
        f"# M6 Branch Expansion & Convergence Sweep (`vLLM 0.34.0 Extensible KV`, `max_num_seqs={max_seqs_hdr}`)",
        "",
        "## 1. Branching Concurrency & Prefix Cache Reuse (Scored Window `[60s, 300s)`)",
        "",
        "| λ (题/min) | 批次模式 | 总题 / 计分题 | HotPot不重复 | Audit | 单步 `batch_width` (均值 / P95 / 峰值) | 单LATS树同拍并发峰值 (均值 / 峰值) | LATS前缀命中率 / 全局命中率 | TTFT P50/P95 (`ms`) | ITL P50/P95 (`ms`) | 活跃 KV 均值 / 峰值 | 抢占 |",
        "|---:|:---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in results:
        eg = d["engine_scored_window"]
        bm = d["branching_mechanics_scored_window"]
        hp_arr = d["hotpotqa_arrivals"]
        bw = bm["batch_width"]
        lp = bm["per_lats_task_peak_concurrency"]
        lats_hit = bm["lats_prefix_cache_scored"]["prefix_cache_hit_rate"]
        lats_hit_str = f"{lats_hit*100:.1f}%" if lats_hit is not None else "n/a"
        glob_hit = eg["prefix_cache_hit_rate_scored"]
        glob_hit_str = f"{glob_hit*100:.1f}%" if glob_hit is not None else "n/a"
        lines.append(
            f"| **{d['rate_per_min']:.0f}** | `{d['batch_mode']}` | `{d['total_tasks']}` / `{d['scored_tasks']}` | "
            f"`{hp_arr['distinct']}/{hp_arr['total']}` | "
            f"`{'PASS' if d['audit_passed'] else 'FAIL'}` | "
            f"`{bw['mean']:.1f}` / `{bw['p95']:.0f}` / `{bw['max']:.0f}` | "
            f"`{lp['mean']:.1f}` / `{lp['max']:.0f}` | "
            f"`{lats_hit_str}` / `{glob_hit_str}` | "
            f"`{bm['ttft_ms']['p50']:.0f}` / `{bm['ttft_ms']['p95']:.0f}` | "
            f"`{bm['itl_ms']['p50']:.1f}` / `{bm['itl_ms']['p95']:.1f}` | "
            f"`{eg['kv_cache_pct']['mean']:.1f}%` / `{eg['kv_cache_pct_full_run_max']:.1f}%` | "
            f"`{eg['num_preemptions_total']:.0f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Urgent Completion SLO & Normal Goodput (`is_scored == 1`)",
            "",
            "| λ (题/min) | 批次模式 | Urgent 通过 | SLO ≤1.5x | SLO ≤2.0x | SLO ≤3.0x | Urgent Slowdown (P50 / P95 / P99 / Max) | Normal Slowdown (P50 / P95) | Normal 稳态 Goodput (题/min) | 背景流指纹 |",
            "|---:|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for d in results:
        u = d["urgent_slo"]
        n = d["normal_goodput"]
        att = u["attainment_by_kappa"]
        usd = u["slowdown"]
        nsd = n["slowdown"]
        s15 = f"{(att.get('1.5') or 0)*100:.1f}%"
        s20 = f"{(att.get('2') or att.get('2.0') or 0)*100:.1f}%"
        s30 = f"{(att.get('3') or att.get('3.0') or 0)*100:.1f}%"
        up50 = usd.get("p50") or 0.0
        up95 = usd.get("p95") or 0.0
        up99 = usd.get("p99") or up95
        umax = usd.get("max") or 0.0
        np50 = nsd.get("p50") or 0.0
        np95 = nsd.get("p95") or 0.0
        sgp = n.get("scored_goodput_tasks_per_min") or 0.0
        fgp = n.get("goodput_tasks_per_min") or 0.0
        sha = d["hotpotqa_arrivals"]["bg_schedule_sha256"]
        lines.append(
            f"| **{d['rate_per_min']:.0f}** | `{d['batch_mode']}` | `{u['passed']}/{u['arrived']}` | `{s15}` | `{s20}` | `{s30}` | "
            f"`{up50:.2f}x` / `{up95:.2f}x` / `{up99:.2f}x` / `{umax:.2f}x` | "
            f"`{np50:.2f}x` / `{np95:.2f}x` | "
            f"`{sgp:.2f}` (全窗 `{fgp:.2f}`) | `{sha}` |"
        )

    probe_runs = [d for d in results if d.get("probe_batch_tasks")]
    if probe_runs:
        lines.extend(
            [
                "",
                "## 3. Common Probe Batch (`U1–U4`) Paired Comparison",
                "",
                "| λ (题/min) | 批次模式 | Probe Tag | Benchmark / Case | Priority | Solo (`s`) | $T_{\\text{load}}$ (`s`) | Slowdown | Passed |",
                "|---:|:---:|:---|:---|:---:|---:|---:|---:|:---:|",
            ]
        )
        for d in probe_runs:
            for p in d["probe_batch_tasks"]:
                sd_str = f"{p['slowdown']:.2f}x" if p.get("slowdown") is not None else "n/a"
                tl_str = f"{p['t_load_s']:.2f}" if p.get("t_load_s") is not None else "n/a"
                lines.append(
                    f"| **{d['rate_per_min']:.0f}** | `{d['batch_mode']}` | `{p['scenario_tag']}` | "
                    f"`{p['benchmark']}:{p['case_id']}` | `{str(p['priority']).upper()}` | "
                    f"`{p['solo_agent_s']:.2f}` | `{tl_str}` | `{sd_str}` | `{'YES' if p['passed'] else 'NO'}` |"
                )

    lines.append("")
    lines.append(f"Sweep root: `{sweep_root}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Run M6 paired batch & arrival-density sweep")
    ap.add_argument("--sweep-dir", type=Path, default=REPO_ROOT / "runs/m6-lam12-nscc-v1")
    ap.add_argument("--rates", type=float, nargs="+", default=[12.0])
    ap.add_argument("--batch-modes", nargs="+", default=["none,normal,urgent"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--duration-s", type=float, default=360.0)
    ap.add_argument("--warmup-s", type=float, default=60.0)
    ap.add_argument("--guard-s", type=float, default=60.0)
    ap.add_argument("--urgent-ratio", type=float, default=0.20)
    ap.add_argument("--policy", default="noop")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=48)
    ap.add_argument("--max-num-batched-tokens", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument("--prepare-workers", type=int, default=8)
    ap.add_argument("--grade-workers", type=int, default=8)
    ap.add_argument("--task-timeout-s", type=float, default=900.0)
    args = ap.parse_args()

    batch_modes = _parse_batch_modes(args.batch_modes)
    os.environ.setdefault("BENCH_WAIT_FOR_IDLE_GPU", "1")
    sweep_dir = args.sweep_dir.resolve()
    sweep_dir.mkdir(parents=True, exist_ok=True)
    progress_log = sweep_dir / "sweep-progress.jsonl"
    scored_s = args.duration_s - args.warmup_s - args.guard_s

    all_diags: list[dict[str, Any]] = []
    for rate in args.rates:
        rate_tag = f"lam{int(rate)}" if float(rate).is_integer() else f"lam{str(rate).replace('.', 'p')}"
        for bmode in batch_modes:
            tag = f"{rate_tag}_{bmode}"
            run_dir = sweep_dir / tag
            if (run_dir / FILE_SLO_REPORT_JSON).is_file():
                print(f"[SKIP] {tag} already completed at {run_dir}", flush=True)
                all_diags.append(analyze_m6_run(run_dir, warmup_s=args.warmup_s, scored_s=scored_s))
                continue

            if run_dir.exists():
                shutil.rmtree(run_dir)

            t0 = time.time()
            print(
                f"\n{'='*78}\n[START] M6 sweep {tag} (rate={rate}/min, batch_mode={bmode}, gpu={args.gpu if args.gpu is not None else 'auto-idle'}, util={args.gpu_memory_utilization}, max_seqs={args.max_num_seqs})\n{'='*78}",
                flush=True,
            )
            with progress_log.open("a", encoding="utf-8") as pf:
                pf.write(
                    json.dumps(
                        {
                            "event": "start",
                            "tag": tag,
                            "rate_per_min": rate,
                            "batch_mode": bmode,
                            "gpu_index": args.gpu,
                            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        }
                    )
                    + "\n"
                )

            run_benchmark(
                run_dir,
                scenario="M6",
                seed=args.seed,
                duration_s=args.duration_s,
                warmup_s=args.warmup_s,
                guard_s=args.guard_s,
                rate_per_min=rate,
                urgent_ratio=args.urgent_ratio,
                batch_mode=bmode,
                policy_spec=args.policy,
                gpu_index=args.gpu,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_num_seqs=args.max_num_seqs,
                max_num_batched_tokens=args.max_num_batched_tokens,
                prepare_workers=args.prepare_workers,
                grade_workers=args.grade_workers,
                task_timeout_s=args.task_timeout_s,
                cleanup_workspaces=True,
            )

            diag = analyze_m6_run(run_dir, warmup_s=args.warmup_s, scored_s=scored_s)
            all_diags.append(diag)
            elapsed = round(time.time() - t0, 2)
            bm = diag["branching_mechanics_scored_window"]
            eg = diag["engine_scored_window"]
            lats_hit = bm["lats_prefix_cache_scored"]["prefix_cache_hit_rate"]
            lats_hit_pct = round(lats_hit * 100.0, 2) if lats_hit is not None else None
            u_p95 = diag["urgent_slo"]["slowdown"].get("p95") or 0.0
            print(
                f"[DONE] {tag} in {elapsed}s | audit={diag['audit_passed']} | "
                f"batch_width_max={bm['batch_width']['max']:.0f} (p95={bm['batch_width']['p95']:.0f}) | "
                f"lats_prefix_hit={lats_hit_pct}% | KV_peak={eg['kv_cache_pct_full_run_max']:.1f}% | "
                f"Urgent_P95={u_p95:.2f}x",
                flush=True,
            )
            with progress_log.open("a", encoding="utf-8") as pf:
                pf.write(
                    json.dumps(
                        {
                            "event": "done",
                            "tag": tag,
                            "elapsed_s": elapsed,
                            "audit_passed": diag["audit_passed"],
                            "batch_width_max": bm["batch_width"]["max"],
                            "batch_width_p95": bm["batch_width"]["p95"],
                            "lats_prefix_hit_rate": lats_hit,
                            "kv_peak_pct": eg["kv_cache_pct_full_run_max"],
                            "preemptions": eg["num_preemptions_total"],
                            "urgent_p95_slowdown": u_p95,
                            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        }
                    )
                    + "\n"
                )

    # Copy primary waveform.html (prefer urgent batch_mode, else last completed) to sweep_dir/waveform.html
    preferred = [d for d in all_diags if d.get("batch_mode") == "urgent"] or all_diags
    if preferred:
        src_wf = Path(preferred[-1]["waveform_html"])
        if src_wf.is_file():
            shutil.copy2(src_wf, sweep_dir / "waveform.html")

    atomic_write_json(sweep_dir / "sweep-summary.json", {"runs": all_diags})
    report_md = build_m6_markdown(all_diags, sweep_dir)
    (sweep_dir / "SWEEP_REPORT.md").write_text(report_md, encoding="utf-8")
    print("\n" + report_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())