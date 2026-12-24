#!/usr/bin/env python3
"""Sequential single-GPU M1 arrival-density calibration sweep (lambda in {10, 14, 18} tasks/min).

Runs M1 (Large-Input Prefill Shock + Pre-t* Prefill Burst + Paired U1-U5 Probes, with non-repeating
BFCL long-context deck sampling) under `gpu_memory_utilization=0.95` and `max_num_seqs=48` (`NoOpPolicy`),
extracting Prefill vs Decode GPU step time split, TTFT distributions, KV occupancy & preemptions,
Prefix Cache hit rate, and Urgent Completion SLO / Normal Goodput.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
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

from bench.contracts import FILE_SLO_REPORT_JSON, atomic_write_json
from bench.harness.evaluator import nearest_rank_quantile
from bench.harness.orchestrator import run_benchmark
from scripts.calibrate_bfcl_long_context import _wait_for_stable_idle_gpu
from scripts.run_m3_sweep import _dist, _read_jsonl, analyze_m3_run

SEC_NS = 1_000_000_000


def analyze_m1_run(run_dir: Path, warmup_s: float = 60.0, scored_s: float = 240.0) -> dict[str, Any]:
    diag = analyze_m3_run(run_dir, warmup_s=warmup_s, scored_s=scored_s)
    origin_ns = int(json.loads((run_dir / "run-start.json").read_text(encoding="utf-8"))["monotonic_ns"])
    s0 = origin_ns + int(round(warmup_s * SEC_NS))
    s1 = origin_ns + int(round((warmup_s + scored_s) * SEC_NS))

    # Extract vLLM per-request TTFT & ITL (ms) inside scored window from http-requests.jsonl
    http_reqs = _read_jsonl(run_dir / "http-requests.jsonl")
    ttft_ms_vals: list[float] = []
    itl_ms_vals: list[float] = []
    for r in http_reqs:
        st_ns = int(r.get("server_arrival_ns") or r.get("start_ns") or 0)
        if s0 <= st_ns <= s1 and int(r.get("http_status") or 0) == 200:
            m = r.get("metrics") or {}
            if m.get("time_to_first_token_ms") is not None:
                ttft_ms_vals.append(float(m["time_to_first_token_ms"]))
            if m.get("mean_itl_ms") is not None and float(m["mean_itl_ms"]) > 0:
                itl_ms_vals.append(float(m["mean_itl_ms"]))

    # Extract true inter-step Prefill vs Pure-Decode GPU wall-time split & PDI Stall on co-batched Decodes
    decode_inter_ns = 0
    prefill_inter_ns = 0
    pure_decode_step_ms: list[float] = []
    mixed_pdi_step_ms: list[float] = []
    prev_at: int | None = None
    _ws_p = run_dir / "gpu-worker-steps.jsonl"
    with (_ws_p.open("r", encoding="utf-8") if _ws_p.is_file() else __import__("io").StringIO("")) as f:
        for line in f:
            if not line.strip():
                continue
            st = json.loads(line)
            at = int(st["at_ns"])
            t_map = st.get("tokens_by_request") or {}
            p_map = st.get("prefill_by_request") or {}
            p_sum = sum(int(v) for v in p_map.values())
            n_dec = sum(1 for rid in t_map if int(p_map.get(rid, 0)) == 0)
            if prev_at is not None and s0 <= at <= s1:
                dt = at - prev_at
                if 0 < dt <= 800_000_000:
                    if p_sum == 0:
                        decode_inter_ns += dt
                        if n_dec >= 1:
                            pure_decode_step_ms.append(dt / 1e6)
                    else:
                        prefill_inter_ns += dt
                        if n_dec >= 1:
                            mixed_pdi_step_ms.append(dt / 1e6)
            prev_at = at

    busy_ns = max(1, decode_inter_ns + prefill_inter_ns)
    pure_med = nearest_rank_quantile(pure_decode_step_ms, 0.50) or 0.0
    mixed_med = nearest_rank_quantile(mixed_pdi_step_ms, 0.50) or 0.0
    diag["prefill_mechanics_scored_window"] = {
        "gpu_busy_s": round((decode_inter_ns + prefill_inter_ns) / 1e9, 2),
        "mixed_prefill_time_s": round(prefill_inter_ns / 1e9, 2),
        "mixed_prefill_time_frac": round(prefill_inter_ns / busy_ns, 4),
        "pure_decode_time_s": round(decode_inter_ns / 1e9, 2),
        "pure_decode_time_frac": round(decode_inter_ns / busy_ns, 4),
        "pure_decode_step_ms": _dist(pure_decode_step_ms),
        "mixed_prefill_with_decode_step_ms": _dist(mixed_pdi_step_ms),
        "pdi_step_stall_ratio_p50": round(mixed_med / pure_med, 2) if pure_med > 0 else 0.0,
        "ttft_ms": _dist(ttft_ms_vals),
        "itl_ms": _dist(itl_ms_vals),
    }

    # Verify zero duplicate BFCL long_context case_ids in arrivals
    arr_lines = (run_dir / "arrivals.csv").read_text(encoding="utf-8").splitlines()[1:]
    bfcl_lc_ids = [line.split(",")[4] for line in arr_lines if "multi_turn_long_context_" in line]
    diag["bfcl_long_context_arrivals"] = {
        "total": len(bfcl_lc_ids),
        "distinct": len(set(bfcl_lc_ids)),
        "duplicate_count": len(bfcl_lc_ids) - len(set(bfcl_lc_ids)),
    }

    atomic_write_json(run_dir / "bottleneck-analysis.json", diag)
    return diag


def build_m1_markdown(results: list[dict[str, Any]], sweep_root: Path) -> str:
    max_seqs_hdr = results[0].get("max_num_seqs", 48) if results else 48
    lines = [
        f"# M1 Single-GPU Arrival Density Sweep (`vLLM 0.34.0 Extensible KV`, `max_num_seqs={max_seqs_hdr}`)",
        "",
        "## 1. Prefill Mechanics & KV Residency Comparison (Scored Window `[60s, 300s)`)",
        "",
        "| λ (题/min) | 总题数 / 计分题 | BFCL长题 (不重复/总数) | Audit | 新算 Prefill (`tok/s`) | 纯Decode步 → 混Prefill步 (`ms`, 拖慢倍数) | ITL P50/P95 (`ms`) | TTFT P50/P95 (`ms`) | 活跃 KV 均值 / 峰值 | 抢占次数 | Prefix 命中率 |",
        "|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in results:
        eg = d["engine_scored_window"]
        pm = d["prefill_mechanics_scored_window"]
        blc = d["bfcl_long_context_arrivals"]
        p_hit = f"{eg['prefix_cache_hit_rate_scored']*100:.1f}%" if eg["prefix_cache_hit_rate_scored"] is not None else "n/a"
        pd_ms = pm["pure_decode_step_ms"]["p50"]
        md_ms = pm["mixed_prefill_with_decode_step_ms"]["p50"]
        stall_x = pm["pdi_step_stall_ratio_p50"]
        lines.append(
            f"| **{d['rate_per_min']:.0f}** | `{d['total_tasks']}` / `{d['scored_tasks']}` | "
            f"`{blc['distinct']}/{blc['total']}` | "
            f"`{'PASS' if d['audit_passed'] else 'FAIL'}` | "
            f"`{eg['computed_prefill_tok_per_s_scored']:.1f}` | "
            f"`{pd_ms:.1f}` → `{md_ms:.1f}` (`{stall_x:.1f}x`) | "
            f"`{pm['itl_ms']['p50']:.1f}` / `{pm['itl_ms']['p95']:.1f}` | "
            f"`{pm['ttft_ms']['p50']:.0f}` / `{pm['ttft_ms']['p95']:.0f}` | "
            f"`{eg['kv_cache_pct']['mean']:.1f}%` / `{eg['kv_cache_pct_full_run_max']:.1f}%` | "
            f"`{eg['num_preemptions_total']:.0f}` | `{p_hit}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Urgent Completion SLO & Normal Goodput (`is_scored == 1`)",
            "",
            "| λ (题/min) | Urgent 通过 | SLO ≤1.5x | SLO ≤2.0x | SLO ≤3.0x | Urgent Slowdown (P50 / P95 / Max) | Normal Slowdown (P50 / P95) | Normal 稳态 Goodput (题/min) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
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
        lines.append(
            f"| **{d['rate_per_min']:.0f}** | `{u['passed']}/{u['arrived']}` | `{s15}` | `{s20}` | `{s30}` | "
            f"`{usd['p50']:.2f}x` / `{usd['p95']:.2f}x` / `{usd['max']:.2f}x` | "
            f"`{nsd['p50']:.2f}x` / `{nsd['p95']:.2f}x` | "
            f"`{n['scored_goodput_tasks_per_min']:.2f}` (全窗 `{n['goodput_tasks_per_min']:.2f}`) |"
        )

    lines.append("")
    lines.append(f"Sweep root: `{sweep_root}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Run M1 arrival-density calibration sweep")
    ap.add_argument("--sweep-dir", type=Path, default=REPO_ROOT / "runs/m1-pure-sweep-20261129")
    ap.add_argument("--rates", type=float, nargs="+", default=[8.0, 12.0, 16.0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--duration-s", type=float, default=360.0)
    ap.add_argument("--warmup-s", type=float, default=60.0)
    ap.add_argument("--guard-s", type=float, default=60.0)
    ap.add_argument("--urgent-ratio", type=float, default=0.20)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=48)
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument("--prepare-workers", type=int, default=8)
    ap.add_argument("--grade-workers", type=int, default=8)
    ap.add_argument("--task-timeout-s", type=float, default=900.0)
    args = ap.parse_args()

    os.environ.setdefault("TAC_MAX_LIVE_SLOTS", "48")
    os.environ.setdefault("BENCH_WAIT_FOR_IDLE_GPU", "1")
    sweep_dir = args.sweep_dir.resolve()
    sweep_dir.mkdir(parents=True, exist_ok=True)
    progress_log = sweep_dir / "sweep-progress.jsonl"

    all_diags: list[dict[str, Any]] = []
    for rate in args.rates:
        tag = f"lam{int(rate)}" if float(rate).is_integer() else f"lam{str(rate).replace('.', 'p')}"
        run_dir = sweep_dir / tag
        if (run_dir / FILE_SLO_REPORT_JSON).is_file():
            print(f"[SKIP] {tag} already completed at {run_dir}", flush=True)
            all_diags.append(
                analyze_m1_run(run_dir, warmup_s=args.warmup_s, scored_s=args.duration_s - args.warmup_s - args.guard_s)
            )
            continue

        if run_dir.exists():
            shutil.rmtree(run_dir)

        t0 = time.time()
        print(
            f"\n{'='*78}\n[START] M1 sweep {tag} (rate={rate}/min, gpu={args.gpu or 'auto-idle'}, util={args.gpu_memory_utilization}, max_seqs={args.max_num_seqs})\n{'='*78}",
            flush=True,
        )
        with progress_log.open("a", encoding="utf-8") as pf:
            pf.write(
                json.dumps(
                    {
                        "event": "start",
                        "tag": tag,
                        "rate_per_min": rate,
                        "gpu_index": args.gpu,
                        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    }
                )
                + "\n"
            )

        run_benchmark(
            run_dir,
            scenario="M1",
            seed=args.seed,
            duration_s=args.duration_s,
            warmup_s=args.warmup_s,
            guard_s=args.guard_s,
            rate_per_min=rate,
            urgent_ratio=args.urgent_ratio,
            batch_mode="urgent",
            policy_spec="noop",
            gpu_index=args.gpu,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            prepare_workers=args.prepare_workers,
            grade_workers=args.grade_workers,
            task_timeout_s=args.task_timeout_s,
            cleanup_workspaces=True,
        )

        diag = analyze_m1_run(
            run_dir,
            warmup_s=args.warmup_s,
            scored_s=args.duration_s - args.warmup_s - args.guard_s,
        )
        all_diags.append(diag)
        elapsed = round(time.time() - t0, 2)
        pm = diag["prefill_mechanics_scored_window"]
        eg = diag["engine_scored_window"]
        print(
            f"[DONE] {tag} in {elapsed}s | audit={diag['audit_passed']} | "
            f"prefill_tps={eg['computed_prefill_tok_per_s_scored']} (time={pm['mixed_prefill_time_frac']*100:.1f}%) | "
            f"KV_peak={eg['kv_cache_pct_full_run_max']:.1f}% | preempt={eg['num_preemptions_total']:.0f} | "
            f"Urgent_P95={diag['urgent_slo']['slowdown']['p95']:.2f}x",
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
                        "computed_prefill_tps": eg["computed_prefill_tok_per_s_scored"],
                        "prefill_time_frac": pm["mixed_prefill_time_frac"],
                        "kv_peak_pct": eg["kv_cache_pct_full_run_max"],
                        "preemptions": eg["num_preemptions_total"],
                        "urgent_p95_slowdown": diag["urgent_slo"]["slowdown"]["p95"],
                        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    }
                )
                + "\n"
            )

    atomic_write_json(sweep_dir / "sweep-summary.json", {"runs": all_diags})
    report_md = build_m1_markdown(all_diags, sweep_dir)
    (sweep_dir / "SWEEP_REPORT.md").write_text(report_md, encoding="utf-8")
    print("\n" + report_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
