#!/usr/bin/env python3
"""6-GPU Hardware & Co-Location Equivalence Canary Gate for vLLM 0.34.0 Parallel Solo Calibration.

Protocol:
  1. Single-GPU Baseline (`nscc3_solo_gpu0`):
     Runs 3 deterministic (`temperature=0`), low-CV anchor tasks (`N=2` cold-cache passes each)
     on `nscc3` GPU 0 (`taskset -c 0-5`) while GPUs 1, 2, 3 on `nscc3` are 100% idle (`0 MiB`).
  2. Simultaneous 6-GPU Execution (`nscc_gpu0`, `nscc2_gpu0`, and `nscc3_par_gpu0..3`):
     - On `nscc3`, all 4 GPUs are pinned to disjoint 6-core slices (`0-5`, `6-11`, `12-17`, `18-23`),
       stagger-booted so weight loading never overlaps, and synchronized on a 20ms barrier
       IMMEDIATELY before `plugin.run_online` on EVERY pass & task so all 4 GPUs execute the exact
       same forward passes simultaneously.
     - On `nscc` and `nscc2`, GPU 0 runs the exact same 3 anchor tasks (`N=2` cold-cache passes).
  3. Hard Equivalence Verification (`analyze` subcommand):
     - Asserts 100% task pass rate, 100% 4-way trace audit conservation, and 0 KV preemptions;
     - Quantifies intra-host 4-GPU simultaneous vs 1-GPU solo delta on `nscc3 GPU 0` (`solo_agent_s`,
       `median_ttft_ms`, `median_itl_ms`) and cross-node homogeneity across all 6 physical A800 GPUs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import socket
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.contracts import SOLO_PROFILES_PATH, atomic_write_json
from scripts.run_nscc_full_solo import (
    SUTController,
    aggregate_task_runs,
    build_full_roster,
    run_one_item,
    safe_slug,
    utc_now,
    wait_at_barrier,
)

ANCHOR_KEYS: tuple[tuple[str, str], ...] = (
    ("bfcl", "multi_turn_base_108"),
    ("bfcl", "multi_turn_long_context_52"),
    ("hotpotqa", "5a7bbb64554299042af8f7cc"),
)


def cmd_worker(args: argparse.Namespace) -> int:
    os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    os.environ["BENCH_WAIT_FOR_IDLE_GPU"] = "1"

    out_dir = Path(args.out_dir).resolve()
    workspaces_dir = out_dir / "workspaces"
    out_dir.mkdir(parents=True, exist_ok=True)
    workspaces_dir.mkdir(parents=True, exist_ok=True)

    full_roster, _ = build_full_roster(args.profiles_path)
    roster_map = {(it["benchmark"], it["case_id"]): it for it in full_roster}
    anchors = [roster_map[k] for k in ANCHOR_KEYS]

    tag = safe_slug(args.worker_tag)
    sut = SUTController(
        out_dir,
        args.gpu,
        gateway_port=args.gateway_port,
        vllm_port=args.vllm_port,
    )
    records: list[dict[str, Any]] = []
    barrier_waits: dict[str, float] = {}

    try:
        mgr = sut.ensure_ready()
        dev_info: dict[str, Any] = {}
        dev_json = mgr.run_dir / "run-device.json"
        if dev_json.is_file():
            dev_info = json.loads(dev_json.read_text(encoding="utf-8"))

        if args.barrier_dir is not None and args.barrier_count > 1:
            w_boot = wait_at_barrier(
                Path(args.barrier_dir).resolve(),
                "00_boot_ready",
                tag,
                args.barrier_count,
                timeout_s=600.0,
                poll_s=0.1,
            )
            barrier_waits["00_boot_ready"] = w_boot
            print(f"[{tag}] Passed boot_ready barrier (waited {w_boot:.2f}s)", flush=True)

        seq = 0
        for p_idx in range(1, args.passes + 1):
            for t_idx, item in enumerate(anchors):
                seq += 1
                step_label = f"fire_p{p_idx}_t{t_idx}_{item['benchmark']}"

                def _sync_before_online(_it: dict[str, Any], _p: int, _s: int, _lbl: str = step_label) -> None:
                    if args.barrier_dir is not None and args.barrier_count > 1:
                        w_s = wait_at_barrier(
                            Path(args.barrier_dir).resolve(),
                            _lbl,
                            tag,
                            args.barrier_count,
                            timeout_s=300.0,
                            poll_s=0.02,
                        )
                        barrier_waits[_lbl] = w_s

                rec = run_one_item(
                    item,
                    p_idx,
                    seq,
                    sut,
                    workspaces_dir,
                    pre_online_hook=_sync_before_online,
                )
                records.append(rec)
                print(
                    f"[{tag} | pass={p_idx} | {item['benchmark']}:{item['case_id']}] "
                    f"passed={rec['passed']} audit={(rec.get('trace_audit') or {}).get('audit_passed')} "
                    f"solo_s={rec['solo_agent_s']:.4f} ttft={((rec.get('trace_audit') or {}).get('median_ttft_ms'))} "
                    f"itl={((rec.get('trace_audit') or {}).get('median_itl_ms'))}",
                    flush=True,
                )
    finally:
        sut.stop()

    by_task: dict[str, dict[str, Any]] = {}
    for fam, cid in ANCHOR_KEYS:
        t_runs = [r for r in records if r["benchmark"] == fam and r["case_id"] == cid]
        agg = aggregate_task_runs(t_runs)
        by_task[f"{fam}:{cid}"] = agg

    total_solo_by_pass: list[float] = []
    for p_idx in range(1, args.passes + 1):
        p_runs = [r for r in records if int(r["pass_idx"]) == p_idx]
        total_solo_by_pass.append(round(sum(float(r["solo_agent_s"]) for r in p_runs), 6))

    itls = [
        float(r["trace_audit"]["median_itl_ms"])
        for r in records
        if (r.get("trace_audit") or {}).get("median_itl_ms") is not None
    ]
    ttfts = [
        float(r["trace_audit"]["median_ttft_ms"])
        for r in records
        if (r.get("trace_audit") or {}).get("median_ttft_ms") is not None
    ]

    result_doc = {
        "utc": utc_now(),
        "worker_tag": args.worker_tag,
        "hostname": socket.gethostname(),
        "gpu": args.gpu,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [],
        "passes": args.passes,
        "device_info": dev_info,
        "barrier_waits_s": barrier_waits,
        "all_passed": all(bool(r.get("passed")) for r in records),
        "all_audits_passed": all(bool((r.get("trace_audit") or {}).get("audit_passed")) for r in records),
        "max_preemptions": max((int(r.get("solo_preemptions") or 0) for r in records), default=0),
        "bundle_solo_s_mean": round(statistics.mean(total_solo_by_pass), 6) if total_solo_by_pass else 0.0,
        "bundle_solo_s_by_pass": total_solo_by_pass,
        "overall_median_itl_ms": round(statistics.median(itls), 4) if itls else None,
        "overall_median_ttft_ms": round(statistics.median(ttfts), 4) if ttfts else None,
        "tasks": by_task,
        "raw_records": records,
    }
    out_json = out_dir / "canary_result.json"
    atomic_write_json(out_json, result_doc)
    print(f"[{tag}] Saved canary result -> {out_json}", flush=True)
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    base_doc = json.loads(Path(args.solo_baseline).read_text(encoding="utf-8"))
    conc_docs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.concurrent]

    all_docs = [base_doc, *conc_docs]
    all_passed = all(d["all_passed"] for d in all_docs)
    all_audits = all(d["all_audits_passed"] for d in all_docs)
    max_preempt = max(int(d["max_preemptions"]) for d in all_docs)

    all_raw_records = [r for d in all_docs for r in (d.get("raw_records") or [])]
    if all_raw_records:
        n_total = len(all_raw_records)
        n_passed = sum(1 for r in all_raw_records if bool(r.get("passed")))
        n_audit_passed = sum(1 for r in all_raw_records if bool((r.get("trace_audit") or {}).get("audit_passed")))
    else:
        n_total = len(all_docs)
        n_passed = sum(1 for d in all_docs if bool(d.get("all_passed")))
        n_audit_passed = sum(1 for d in all_docs if bool(d.get("all_audits_passed")))
    pass_pct = (n_passed / n_total * 100.0) if n_total > 0 else 0.0
    audit_pct = (n_audit_passed / n_total * 100.0) if n_total > 0 else 0.0

    par_gpu0 = next((d for d in conc_docs if d["worker_tag"] == args.same_gpu_tag), conc_docs[0])
    base_bundle_s = float(base_doc["bundle_solo_s_mean"])
    par0_bundle_s = float(par_gpu0["bundle_solo_s_mean"])
    intra_bundle_delta_pct = round(((par0_bundle_s / base_bundle_s) - 1.0) * 100.0, 3)

    raw_base_itl = base_doc.get("overall_median_itl_ms")
    raw_par0_itl = par_gpu0.get("overall_median_itl_ms")
    base_itl = float(raw_base_itl) if raw_base_itl is not None else None
    par0_itl = float(raw_par0_itl) if raw_par0_itl is not None else None
    intra_itl_delta_pct: float | None = (
        round(((par0_itl / base_itl) - 1.0) * 100.0, 3)
        if (base_itl is not None and par0_itl is not None and base_itl > 0.0)
        else None
    )

    per_task_intra: dict[str, dict[str, float]] = {}
    for tkey in base_doc["tasks"]:
        b_s = float(base_doc["tasks"][tkey]["solo_agent_s"])
        p_s = float(par_gpu0["tasks"][tkey]["solo_agent_s"])
        per_task_intra[tkey] = {
            "solo_1gpu_s": b_s,
            "par_4gpu_s": p_s,
            "delta_pct": round(((p_s / b_s) - 1.0) * 100.0, 3),
        }

    nscc3_par_docs = [d for d in conc_docs if "nscc3" in d["worker_tag"]]
    nscc3_mean_deltas = [
        round(((float(d["bundle_solo_s_mean"]) / base_bundle_s) - 1.0) * 100.0, 3)
        for d in nscc3_par_docs
    ]
    max_abs_nscc3_delta_pct = max((abs(x) for x in nscc3_mean_deltas), default=abs(intra_bundle_delta_pct))

    gate_passed = (
        all_passed
        and all_audits
        and max_preempt == 0
        and abs(intra_bundle_delta_pct) <= args.max_intra_delta_pct
        and (intra_itl_delta_pct is not None and abs(intra_itl_delta_pct) <= args.max_intra_delta_pct)
        and max_abs_nscc3_delta_pct <= args.max_intra_delta_pct
    )

    lines = [
        "# 6×A800 并行 Solo 同构等价性门禁实测报告（Canary Equivalence Gate）",
        "",
        f"- **门禁结论**：`{'PASS' if gate_passed else 'FAIL'}`（阈值 `|Δ| <= {args.max_intra_delta_pct:.1f}%`）",
        f"- **任务满分通过率**：`{pass_pct:.1f}%` (`{n_passed}/{n_total}`, `all_passed={all_passed}`) | **四方数据通路守恒**：`{audit_pct:.1f}%` (`{n_audit_passed}/{n_total}`, `all_audits_passed={all_audits}`) | **KV 抢占数**：`{max_preempt}`",
        f"- **`nscc3 GPU 0` 同卡自对比（4 卡全并发 vs 1 卡独占）**：总在线耗时 `{par0_bundle_s:.3f}s` vs `{base_bundle_s:.3f}s`（**`{intra_bundle_delta_pct:+.2f}%`**），Decode 中位 `ITL` `{f'{par0_itl:.3f} ms' if par0_itl is not None else 'n/a'}` vs `{f'{base_itl:.3f} ms' if base_itl is not None else 'n/a'}`（**`{f'{intra_itl_delta_pct:+.2f}%' if intra_itl_delta_pct is not None else 'n/a'}`**）",
        f"- **`nscc3` 四卡并发各卡相对单卡基线最大偏差**：**`{max_abs_nscc3_delta_pct:.2f}%`**（各卡 `{nscc3_mean_deltas}`）",
        "",
        "## 各节点 / 各物理卡详细对比表（每卡独立冷缓存 `N=2` 轮均值/中位数）",
        "",
        "| 运行标识 | 宿主机 / GPU | 绑核范围 | 3 题总 `solo_agent_s` | 相对 `nscc3` 单卡基线 | `BFCL-base` (`5.3k`) | `BFCL-long` (`12.2k`) | `HotpotQA` (`SQLite`) | 中位 `TTFT` (ms) | 中位 `ITL` (ms) | 4-Way 审计 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for d in all_docs:
        b_s = float(d["bundle_solo_s_mean"])
        rel_pct = ((b_s / base_bundle_s) - 1.0) * 100.0
        cpus = d.get("cpu_affinity") or []
        cpu_str = f"{cpus[0]}-{cpus[-1]}" if cpus else "all"
        t1 = d["tasks"]["bfcl:multi_turn_base_108"]["solo_agent_s"]
        t2 = d["tasks"]["bfcl:multi_turn_long_context_52"]["solo_agent_s"]
        t3 = d["tasks"]["hotpotqa:5a7bbb64554299042af8f7cc"]["solo_agent_s"]
        ttft_str = f"{float(d['overall_median_ttft_ms']):.2f}" if d.get("overall_median_ttft_ms") is not None else "n/a"
        itl_str = f"{float(d['overall_median_itl_ms']):.3f}" if d.get("overall_median_itl_ms") is not None else "n/a"
        lines.append(
            f"| `{d['worker_tag']}` | `{d['hostname']}` GPU {d['gpu']} | `{cpu_str}` | "
            f"**{b_s:.3f}s** | `{rel_pct:+.2f}%` | {t1:.3f}s | {t2:.3f}s | {t3:.3f}s | "
            f"{ttft_str} | {itl_str} | "
            f"{'PASS' if d['all_audits_passed'] and d['all_passed'] else 'FAIL'} |"
        )

    summary = {
        "gate_passed": gate_passed,
        "threshold_pct": args.max_intra_delta_pct,
        "all_passed": all_passed,
        "all_audits_passed": all_audits,
        "n_total": n_total,
        "n_passed": n_passed,
        "n_audit_passed": n_audit_passed,
        "pass_rate_pct": round(pass_pct, 2),
        "audit_pass_rate_pct": round(audit_pct, 2),
        "max_preemptions": max_preempt,
        "nscc3_gpu0_solo_bundle_s": base_bundle_s,
        "nscc3_gpu0_4way_bundle_s": par0_bundle_s,
        "intra_gpu0_bundle_delta_pct": intra_bundle_delta_pct,
        "intra_gpu0_itl_delta_pct": intra_itl_delta_pct,
        "nscc3_4cards_deltas_pct": nscc3_mean_deltas,
        "max_abs_nscc3_delta_pct": max_abs_nscc3_delta_pct,
        "per_task_gpu0_4way_vs_1way": per_task_intra,
    }
    if args.out_json:
        atomic_write_json(Path(args.out_json), summary)
    if args.out_md:
        Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print("\n=== JSON GATE SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if gate_passed else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pw = sub.add_parser("worker")
    pw.add_argument("--out-dir", type=Path, required=True)
    pw.add_argument("--worker-tag", type=str, required=True)
    pw.add_argument("--gpu", type=int, required=True)
    pw.add_argument("--gateway-port", type=int, required=True)
    pw.add_argument("--vllm-port", type=int, required=True)
    pw.add_argument("--passes", type=int, default=2)
    pw.add_argument("--profiles-path", type=Path, default=SOLO_PROFILES_PATH)
    pw.add_argument("--barrier-dir", type=Path, default=None)
    pw.add_argument("--barrier-count", type=int, default=1)

    pa = sub.add_parser("analyze")
    pa.add_argument("--solo-baseline", type=Path, required=True)
    pa.add_argument("--concurrent", type=Path, nargs="+", required=True)
    pa.add_argument("--same-gpu-tag", type=str, default="nscc3_4way_gpu0")
    pa.add_argument("--max-intra-delta-pct", type=float, default=3.0)
    pa.add_argument("--out-json", type=Path, default=None)
    pa.add_argument("--out-md", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "worker":
        return cmd_worker(args)
    return cmd_analyze(args)


if __name__ == "__main__":
    raise SystemExit(main())
