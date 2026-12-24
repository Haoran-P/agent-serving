#!/usr/bin/env python3
"""Sequential single-GPU M3 arrival-density calibration sweep (lambda in {8, 12, 16} tasks/min).

Runs M3 under the 0.95 GPU memory utilization (~8.92 GiB / 381K-token KV pool) and max_num_seqs=24
baseline (`NoOpPolicy`), then extracts aligned hardware (NVML compute & HBM bandwidth), engine
(KV usage, 24-slot saturation, waiting queue, preemptions, prefix-cache hit rate), and completion
SLO / Goodput metrics across both the full serving window and the scored steady-state window [120s, 360s).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.contracts import FILE_SLO_REPORT_JSON, atomic_write_json
from bench.harness.adapters.base import compute_prometheus_deltas
from bench.harness.engine_manager import parse_vllm_kv_capacity, select_idle_gpu
from bench.harness.evaluator import nearest_rank_quantile
from bench.harness.orchestrator import run_benchmark

SEC_NS = 1_000_000_000
KV_GIB_RE = re.compile(r"Available KV cache memory:\s*([0-9.]+)\s*GiB")
KV_TOK_RE = re.compile(r"GPU KV cache size:\s*([0-9,]+)\s*tokens")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _dist(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mean": round(sum(vals) / len(vals), 4),
        "p50": round(nearest_rank_quantile(vals, 0.50) or 0.0, 4),
        "p90": round(nearest_rank_quantile(vals, 0.90) or 0.0, 4),
        "p95": round(nearest_rank_quantile(vals, 0.95) or 0.0, 4),
        "max": round(max(vals), 4),
    }


def analyze_m3_run(run_dir: Path, warmup_s: float = 120.0, scored_s: float = 240.0) -> dict[str, Any]:
    slo_path = run_dir / FILE_SLO_REPORT_JSON
    slo = json.loads(slo_path.read_text(encoding="utf-8"))
    run_start = json.loads((run_dir / "run-start.json").read_text(encoding="utf-8"))
    origin_ns = int(run_start["monotonic_ns"])
    scored_start_ns = origin_ns + int(round(warmup_s * SEC_NS))
    scored_end_ns = origin_ns + int(round((warmup_s + scored_s) * SEC_NS))

    # Parse KV pool capacity from run-device.json or vllm.log (supports vLLM 0.34.0 Extensible KV Cache)
    kv_gib: float | None = None
    kv_tokens: int | None = None
    dev_path = run_dir / "run-device.json"
    if dev_path.is_file():
        dev_info = json.loads(dev_path.read_text(encoding="utf-8"))
        if dev_info.get("kv_cache_gib") is not None:
            kv_gib = float(dev_info["kv_cache_gib"])
        if dev_info.get("kv_cache_tokens") is not None:
            kv_tokens = int(dev_info["kv_cache_tokens"])
    vllm_log = run_dir / "vllm.log"
    if (kv_gib is None or kv_tokens is None) and vllm_log.is_file():
        parsed_kv = parse_vllm_kv_capacity(vllm_log.read_text(encoding="utf-8", errors="replace"))
        if kv_gib is None:
            kv_gib = parsed_kv["kv_cache_gib"]
        if kv_tokens is None:
            kv_tokens = parsed_kv["kv_cache_tokens"]

    # 1. NVML Hardware Samples (kernel_active_pct, memory_active_pct, board_power_w)
    gpu_raw = [r for r in _read_jsonl(run_dir / "gpu-samples.jsonl") if r.get("type") == "sample"]
    gpu_scored = [
        r for r in gpu_raw if scored_start_ns <= int(r["monotonic_ns"]) <= scored_end_ns
    ] or gpu_raw

    kern_scored = [float(r["values"].get("kernel_active_pct", 0.0)) for r in gpu_scored]
    mem_scored = [float(r["values"].get("memory_active_pct", 0.0)) for r in gpu_scored]
    pwr_scored = [float(r["values"].get("board_power_w", 0.0)) for r in gpu_scored]

    # 2. vLLM Engine Samples (KV %, running vs 24 cap, waiting, preemptions, prefix hit rate)
    eng_raw = [
        r for r in _read_jsonl(run_dir / "engine-samples.jsonl")
        if isinstance(r, dict) and isinstance(r.get("values"), dict) and "at" in r
    ]
    eng_scored = [
        r for r in eng_raw if scored_start_ns <= int(r["at"]) <= scored_end_ns
    ] or eng_raw

    kv_pct_all = [
        float(r["values"]["kv_cache_usage_perc"]) * 100.0
        for r in eng_raw
        if r["values"].get("kv_cache_usage_perc") is not None
    ]
    kv_pct_scored = [
        float(r["values"]["kv_cache_usage_perc"]) * 100.0
        for r in eng_scored
        if r["values"].get("kv_cache_usage_perc") is not None
    ]
    run_scored = [
        float(r["values"]["num_requests_running"])
        for r in eng_scored
        if r["values"].get("num_requests_running") is not None
    ]
    wait_scored = [
        float(r["values"]["num_requests_waiting"])
        for r in eng_scored
        if r["values"].get("num_requests_waiting") is not None
    ]

    preempt_total: float | None = None
    prefix_hit_rate_total: float | None = None
    prefix_hit_rate_scored: float | None = None
    if eng_raw:
        deltas_all = compute_prometheus_deltas(eng_raw[0]["values"], eng_raw[-1]["values"])
        if "num_preemptions_total" in deltas_all:
            preempt_total = deltas_all["num_preemptions_total"]
        dq = deltas_all.get("prefix_cache_queries_total")
        dh = deltas_all.get("prefix_cache_hits_total")
        if dq is not None and dq > 0 and dh is not None:
            prefix_hit_rate_total = round(dh / dq, 4)
    if len(eng_scored) >= 2:
        deltas_sc_hdr = compute_prometheus_deltas(eng_scored[0]["values"], eng_scored[-1]["values"])
        dq_s = deltas_sc_hdr.get("prefix_cache_queries_total")
        dh_s = deltas_sc_hdr.get("prefix_cache_hits_total")
        if dq_s is not None and dq_s > 0 and dh_s is not None:
            prefix_hit_rate_scored = round(dh_s / dq_s, 4)

    n_eng_s = max(1, len(eng_scored))
    n_gpu_s = max(1, len(gpu_scored))

    # Tier breakdown for scored tasks
    scored_tasks = [t for t in slo["tasks"] if int(t.get("is_scored", 1)) == 1]
    tier_stats: dict[str, Any] = {}
    for tier_name, match_fn in (
        ("heavy", lambda tag: ":heavy_" in tag or tag.endswith(":U5")),
        ("med_long", lambda tag: ":med_" in tag or tag.endswith(":U3") or tag.endswith(":U4")),
        ("agile", lambda tag: ":agile_" in tag or tag.endswith(":U1") or tag.endswith(":U2")),
    ):
        sub = [t for t in scored_tasks if match_fn(str(t.get("scenario_tag", "")))]
        u_sd = [float(t["slowdown"]) for t in sub if t["priority"] == "urgent" and t["passed"] and t["slowdown"] is not None]
        n_sd = [float(t["slowdown"]) for t in sub if t["priority"] == "normal" and t["passed"] and t["slowdown"] is not None]
        tier_stats[tier_name] = {
            "count": len(sub),
            "urgent_count": sum(1 for t in sub if t["priority"] == "urgent"),
            "passed_count": sum(1 for t in sub if t["passed"]),
            "urgent_slowdown_p50": round(nearest_rank_quantile(u_sd, 0.50) or 0.0, 4),
            "urgent_slowdown_p95": round(nearest_rank_quantile(u_sd, 0.95) or 0.0, 4),
            "normal_slowdown_p50": round(nearest_rank_quantile(n_sd, 0.50) or 0.0, 4),
            "normal_slowdown_p95": round(nearest_rank_quantile(n_sd, 0.95) or 0.0, 4),
        }

    run_cfg = json.loads((run_dir / "run-config.json").read_text(encoding="utf-8"))
    max_seqs_cfg = int(run_cfg.get("max_num_seqs") or 48)
    gen_tps_scored: float | None = None
    pref_comp_tps_scored: float | None = None
    if len(eng_scored) >= 2:
        dt_s = max(1e-6, (int(eng_scored[-1]["at"]) - int(eng_scored[0]["at"])) / 1e9)
        deltas_sc = compute_prometheus_deltas(eng_scored[0]["values"], eng_scored[-1]["values"])
        if "generation_tokens_total" in deltas_sc:
            gen_tps_scored = round(deltas_sc["generation_tokens_total"] / dt_s, 2)
        if "prompt_tokens_local_compute_total" in deltas_sc:
            pref_comp_tps_scored = round(deltas_sc["prompt_tokens_local_compute_total"] / dt_s, 2)

    diag = {
        "run_dir": str(run_dir),
        "rate_per_min": float(run_cfg.get("rate_per_min") or 0.0),
        "max_num_seqs": max_seqs_cfg,
        "audit_passed": slo["audit_passed"],
        "serving_window_s": slo["serving_window_s"],
        "scored_window_s": slo["scored_window_s"],
        "total_tasks": slo["total_tasks"],
        "scored_tasks": slo["scored_tasks"],
        "total_passed_tasks": slo["total_passed_tasks"],
        "kv_pool_gib": kv_gib,
        "kv_pool_tokens": kv_tokens,
        "hardware_scored_window": {
            "kernel_active_pct": _dist(kern_scored),
            "kernel_ge_90_frac": round(sum(1 for x in kern_scored if x >= 90.0) / n_gpu_s, 4),
            "memory_active_pct": _dist(mem_scored),
            "memory_ge_60_frac": round(sum(1 for x in mem_scored if x >= 60.0) / n_gpu_s, 4),
            "board_power_w": _dist(pwr_scored),
        },
        "engine_scored_window": {
            "kv_cache_pct": _dist(kv_pct_scored),
            "kv_cache_pct_full_run_max": round(max(kv_pct_all), 4) if kv_pct_all else 0.0,
            "kv_ge_80_frac": round(sum(1 for x in kv_pct_scored if x >= 80.0) / n_eng_s, 4),
            "num_requests_running": _dist(run_scored),
            "at_max_num_seqs_frac": round(sum(1 for x in run_scored if x >= float(max_seqs_cfg)) / n_eng_s, 4),
            "ge_25_running_frac": round(sum(1 for x in run_scored if x >= 25.0) / n_eng_s, 4),
            "at_max_num_seqs_24_frac": round(sum(1 for x in run_scored if x >= 24.0) / n_eng_s, 4),
            "ge_20_running_frac": round(sum(1 for x in run_scored if x >= 20.0) / n_eng_s, 4),
            "num_requests_waiting": _dist(wait_scored),
            "waiting_gt_0_frac": round(sum(1 for x in wait_scored if x > 0.0) / n_eng_s, 4),
            "num_preemptions_total": preempt_total,
            "prefix_cache_hit_rate_scored": prefix_hit_rate_scored,
            "prefix_cache_hit_rate_total": prefix_hit_rate_total,
            "gen_tok_per_s_scored": gen_tps_scored,
            "computed_prefill_tok_per_s_scored": pref_comp_tps_scored,
        },
        "urgent_slo": {
            "arrived": slo["urgent"]["arrived_count"],
            "passed": slo["urgent"]["passed_count"],
            "attainment_by_kappa": slo["urgent"]["slo_attainment_by_kappa"],
            "slowdown": slo["urgent"]["slowdown"],
        },
        "normal_goodput": {
            "arrived": slo["normal"]["arrived_count"],
            "passed": slo["normal"]["passed_count"],
            "goodput_tasks_per_min": slo["normal"]["goodput_tasks_per_min"],
            "scored_goodput_tasks_per_min": slo["normal"].get("scored_goodput_tasks_per_min"),
            "slowdown": slo["normal"]["slowdown"],
        },
        "tier_breakdown": tier_stats,
        "probe_batch_tasks": slo.get("probe_batch_tasks", []),
        "waveform_html": str(run_dir / "waveform.html"),
    }
    atomic_write_json(run_dir / "bottleneck-analysis.json", diag)
    return diag


def build_sweep_markdown(results: list[dict[str, Any]], sweep_root: Path) -> str:
    max_seqs_hdr = results[0].get("max_num_seqs", 48) if results else 48
    lines = [
        f"# M3 Single-GPU Arrival Density Sweep (`vLLM 0.34.0 Extensible KV`, `max_num_seqs={max_seqs_hdr}`)",
        "",
        "## 1. Bottleneck Comparison (Scored Steady-State Window `[120s, 360s)`)",
        "",
        f"| λ (题/min) | 总题数 / 计分题 | Audit | 输出吞吐 (`gen_tok/s`) | 重算 Prefill (`tok/s`) | 运行槽均值 / 峰值 (`>24`占比 / 满`{max_seqs_hdr}`占比) | 等待队列>0占比 (峰值) | 活跃 KV 均值 / 峰值 | 抢占次数 | Prefix 命中率 |",
        "|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in results:
        eg = d["engine_scored_window"]
        p_hit = f"{eg['prefix_cache_hit_rate_scored']*100:.1f}%" if eg["prefix_cache_hit_rate_scored"] is not None else "n/a"
        gtps = f"{eg['gen_tok_per_s_scored']:.1f}" if eg.get("gen_tok_per_s_scored") is not None else "n/a"
        ptps = f"{eg['computed_prefill_tok_per_s_scored']:.1f}" if eg.get("computed_prefill_tok_per_s_scored") is not None else "n/a"
        pre_s = f"{eg['num_preemptions_total']:.0f}" if eg.get("num_preemptions_total") is not None else "n/a"
        lines.append(
            f"| **{d['rate_per_min']:.0f}** | `{d['total_tasks']}` / `{d['scored_tasks']}` | "
            f"`{'PASS' if d['audit_passed'] else 'FAIL'}` | "
            f"`{gtps}` | `{ptps}` | "
            f"`{eg['num_requests_running']['mean']:.1f}` / `{eg['num_requests_running']['max']:.0f}` (`{eg['ge_25_running_frac']*100:.1f}%` / `{eg['at_max_num_seqs_frac']*100:.1f}%`) | "
            f"`{eg['waiting_gt_0_frac']*100:.1f}%` (`{eg['num_requests_waiting']['max']:.0f}`) | "
            f"`{eg['kv_cache_pct']['mean']:.1f}%` / `{eg['kv_cache_pct_full_run_max']:.1f}%` | "
            f"`{pre_s}` | `{p_hit}` |"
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
    ap = argparse.ArgumentParser(description="Run M3 arrival-density calibration sweep")
    ap.add_argument(
        "--sweep-dir",
        type=Path,
        default=REPO_ROOT / "runs/m3-sweep-seqs48-20261129",
    )
    ap.add_argument("--rates", type=float, nargs="+", default=[8.0, 12.0, 16.0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--duration-s", type=float, default=420.0)
    ap.add_argument("--warmup-s", type=float, default=120.0)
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
    sweep_dir = args.sweep_dir.resolve()
    sweep_dir.mkdir(parents=True, exist_ok=True)
    progress_log = sweep_dir / "sweep-progress.jsonl"

    all_diags: list[dict[str, Any]] = []
    for rate in args.rates:
        tag = f"lam{int(rate)}" if float(rate).is_integer() else f"lam{str(rate).replace('.', 'p')}"
        run_dir = sweep_dir / tag
        slo_file = run_dir / FILE_SLO_REPORT_JSON

        if slo_file.is_file():
            print(f"[SKIP] {tag} already completed at {run_dir}", flush=True)
            diag = analyze_m3_run(run_dir, warmup_s=args.warmup_s, scored_s=args.duration_s - args.warmup_s - args.guard_s)
            all_diags.append(diag)
            continue

        chosen_gpu = args.gpu
        if chosen_gpu is None:
            gpu_info = select_idle_gpu(None, max_used_mib=500)
            chosen_gpu = int(gpu_info["gpu_index"])

        t0 = time.time()
        print(
            f"\n{'='*78}\n[START] M3 sweep {tag} (rate={rate}/min, gpu={chosen_gpu}, util={args.gpu_memory_utilization}, max_seqs={args.max_num_seqs})\n{'='*78}",
            flush=True,
        )
        with progress_log.open("a", encoding="utf-8") as pf:
            pf.write(
                json.dumps(
                    {
                        "event": "start",
                        "tag": tag,
                        "rate_per_min": rate,
                        "gpu_index": chosen_gpu,
                        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    }
                )
                + "\n"
            )

        run_benchmark(
            run_dir,
            scenario="M3",
            seed=args.seed,
            duration_s=args.duration_s,
            warmup_s=args.warmup_s,
            guard_s=args.guard_s,
            rate_per_min=rate,
            urgent_ratio=args.urgent_ratio,
            batch_mode="urgent",
            policy_spec="noop",
            gpu_index=chosen_gpu,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            prepare_workers=args.prepare_workers,
            grade_workers=args.grade_workers,
            task_timeout_s=args.task_timeout_s,
            cleanup_workspaces=True,
        )

        diag = analyze_m3_run(
            run_dir,
            warmup_s=args.warmup_s,
            scored_s=args.duration_s - args.warmup_s - args.guard_s,
        )
        all_diags.append(diag)
        elapsed = round(time.time() - t0, 2)
        _pre_s = f"{diag['engine_scored_window']['num_preemptions_total']:.0f}" if diag['engine_scored_window'].get('num_preemptions_total') is not None else "n/a"
        print(
            f"[DONE] {tag} in {elapsed}s | audit={diag['audit_passed']} | "
            f"KV_peak={diag['engine_scored_window']['kv_cache_pct_full_run_max']:.1f}% | "
            f"preempt={_pre_s} | "
            f"gen_tps={diag['engine_scored_window']['gen_tok_per_s_scored']} | "
            f"run_max={diag['engine_scored_window']['num_requests_running']['max']:.0f} (>24={diag['engine_scored_window']['ge_25_running_frac']*100:.1f}%) | "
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
                        "kv_peak_pct": diag["engine_scored_window"]["kv_cache_pct_full_run_max"],
                        "preemptions": diag["engine_scored_window"]["num_preemptions_total"],
                        "gen_tok_per_s_scored": diag["engine_scored_window"]["gen_tok_per_s_scored"],
                        "run_max": diag["engine_scored_window"]["num_requests_running"]["max"],
                        "ge_25_running_frac": diag["engine_scored_window"]["ge_25_running_frac"],
                        "at_max_slots_frac": diag["engine_scored_window"]["at_max_num_seqs_frac"],
                        "urgent_p95_slowdown": diag["urgent_slo"]["slowdown"]["p95"],
                        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    }
                )
                + "\n"
            )

    atomic_write_json(sweep_dir / "sweep-summary.json", {"runs": all_diags})
    report_md = build_sweep_markdown(all_diags, sweep_dir)
    (sweep_dir / "SWEEP_REPORT.md").write_text(report_md, encoding="utf-8")
    print("\n" + report_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
