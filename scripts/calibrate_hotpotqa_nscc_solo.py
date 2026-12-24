#!/usr/bin/env python3
"""Cold-Cache Solo Calibration for 12 HotPotQA LATS Tasks on NSCC-GZ A800 80GB.

Follows the exact 3-Layer SUT + 3-Tier Warmup + per-task `/reset_prefix_cache` + 4-Way Audit
protocol from `run_nscc_full_solo.py`, running Pass 1 on all 12 tasks and Pass 2..3 (N=3)
on solvable tasks, then writing `solo_profiles_6family_nscc_{native,aligned}.json`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.contracts import DEFAULT_MODEL_ID, atomic_write_json
from bench.harness.engine_manager import wait_for_idle_gpu
from scripts.run_nscc_full_solo import (
    FAMILY_TIMEOUT_S,
    SUTController,
    aggregate_task_runs,
    run_one_item,
)

FAMILY_TIMEOUT_S["hotpotqa"] = 600.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> int:
    os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    os.environ["BENCH_WAIT_FOR_IDLE_GPU"] = "1"
    rt_root = Path("/var/tmp/hitsz_miaozhang_1/agent_serving_rt")
    out_dir = rt_root / "runs/hotpotqa-nscc-solo-20261202"
    workspaces_dir = out_dir / "workspaces"
    out_dir.mkdir(parents=True, exist_ok=True)
    workspaces_dir.mkdir(parents=True, exist_ok=True)

    ref_summary_path = rt_root / "tmp/hotpotqa_src_patch/src_patch/penghaoran_calibration_summary.json"
    ref_summary = json.loads(ref_summary_path.read_text(encoding="utf-8"))
    orig_profiles: list[dict] = ref_summary["profiles"]

    sut = SUTController(out_dir, gpu_index=0)
    raw_by_cid: dict[str, list[dict]] = {str(p["task_id"]): [] for p in orig_profiles}
    seq_id = 0

    try:
        print(f"=== Pass 1: Cold-cache Solo survey across {len(orig_profiles)} HotPotQA tasks ===", flush=True)
        for p in orig_profiles:
            cid = str(p["task_id"])
            seq_id += 1
            item = {
                "batch_no": 7,
                "batch_name": "batch7_hotpotqa",
                "benchmark": "hotpotqa",
                "case_id": cid,
                "in_277_pool": True,
                "uses_shared_tac": False,
                "origin_solo_s": float(p.get("solo_agent_s") or 10.0),
                "origin_pass_rate": float(p.get("pass_rate") or 0.0),
                "tac_spec": None,
            }
            rec = run_one_item(item, pass_idx=1, seq_id=seq_id, sut=sut, workspaces_dir=workspaces_dir)
            raw_by_cid[cid].append(rec)
            print(
                f"  [P1 {seq_id:02d}/12] {cid}: status={rec['online_status']} passed={rec['passed']} "
                f"score={rec['score']} solo_s={rec['solo_agent_s']:.3f}s (orig={p['solo_agent_s']:.3f}s) "
                f"calls={rec['llm_calls']} audit={rec['trace_audit'].get('audit_passed')}",
                flush=True,
            )

        passing_cids = [
            str(p["task_id"])
            for p in orig_profiles
            if any(r.get("passed") is True for r in raw_by_cid[str(p["task_id"])])
        ]
        print(f"=== Passes 2 & 3: N=3 cold-cache repeats for {len(passing_cids)} passing tasks ===", flush=True)
        for pass_idx in (2, 3):
            for p in orig_profiles:
                cid = str(p["task_id"])
                if cid not in passing_cids:
                    continue
                seq_id += 1
                item = {
                    "batch_no": 7,
                    "batch_name": "batch7_hotpotqa",
                    "benchmark": "hotpotqa",
                    "case_id": cid,
                    "in_277_pool": True,
                    "uses_shared_tac": False,
                    "origin_solo_s": float(p.get("solo_agent_s") or 10.0),
                    "origin_pass_rate": float(p.get("pass_rate") or 0.0),
                    "tac_spec": None,
                }
                rec = run_one_item(item, pass_idx=pass_idx, seq_id=seq_id, sut=sut, workspaces_dir=workspaces_dir)
                raw_by_cid[cid].append(rec)
                print(
                    f"  [P{pass_idx} #{seq_id:02d}] {cid}: passed={rec['passed']} "
                    f"solo_s={rec['solo_agent_s']:.3f}s calls={rec['llm_calls']} "
                    f"audit={rec['trace_audit'].get('audit_passed')}",
                    flush=True,
                )
    finally:
        sut.stop()
        wait_for_idle_gpu(0, max_used_mib=600)

    # Aggregate & build 6-family NSCC native + aligned profile files
    hp_native_entries: list[dict] = []
    hp_aligned_entries: list[dict] = []
    ratios: list[float] = []
    cvs: list[float] = []

    for orig in orig_profiles:
        cid = str(orig["task_id"])
        runs = raw_by_cid[cid]
        agg = aggregate_task_runs(runs)
        orig_solo = float(orig.get("solo_agent_s") or 0.0)
        ratio = round(agg["solo_agent_s"] / orig_solo, 4) if orig_solo > 0 and agg["solo_agent_s"] > 0 else None
        if ratio is not None and float(orig.get("pass_rate") or 0.0) == 1.0 and agg["any_passed"]:
            ratios.append(ratio)
        if agg["num_runs"] >= 2 and agg["any_passed"]:
            cvs.append(agg["agent_s_cv"])

        base_entry = dict(orig)
        base_entry.update(
            {
                "num_runs": agg["num_runs"],
                "num_passed": agg["num_passed"],
                "solo_agent_s": agg["solo_agent_s"],
                "solo_e2e_s": agg["solo_e2e_s"],
                "agent_s_min": agg["agent_s_min"],
                "agent_s_max": agg["agent_s_max"],
                "agent_s_cv": agg["agent_s_cv"],
                "duration_tier": agg["duration_tier"],
                "llm_calls_median": agg["llm_calls_median"],
                "first_turn_prompt_tokens": agg["first_turn_prompt_tokens"],
                "max_prompt_tokens": agg["max_prompt_tokens"],
                "max_prompt_jump_tokens": agg["max_prompt_jump_tokens"],
                "total_input_tokens_median": agg["total_input_tokens_median"],
                "total_output_tokens_median": agg["total_output_tokens_median"],
                "tool_wait_s_median": agg["tool_wait_s_median"],
                "tool_wait_ratio_median": agg["tool_wait_ratio_median"],
                "peak_kv_cache_pct": agg["peak_kv_cache_pct"],
                "max_solo_preemptions": agg["max_solo_preemptions"],
                "origin_solo_agent_s": orig_solo,
                "nscc_vs_origin_ratio": ratio,
                "nscc_raw_pass_rate": agg["raw_pass_rate"],
            }
        )
        e_native = dict(base_entry)
        e_native["pass_rate"] = 1.0 if (agg["majority_passed"] if agg["num_runs"] >= 2 else agg["any_passed"]) else 0.0
        hp_native_entries.append(e_native)

        e_aligned = dict(base_entry)
        e_aligned["pass_rate"] = float(orig.get("pass_rate") or 0.0)
        hp_aligned_entries.append(e_aligned)

    now_iso = utc_now()
    data_dir = REPO_ROOT / "data"
    native_5_doc = json.loads((data_dir / "solo_profiles_5family_nscc_native.json").read_text(encoding="utf-8"))
    aligned_5_doc = json.loads((data_dir / "solo_profiles_5family_nscc_aligned.json").read_text(encoding="utf-8"))

    for src_doc, hp_list, out_name in [
        (native_5_doc, hp_native_entries, "solo_profiles_6family_nscc_native.json"),
        (aligned_5_doc, hp_aligned_entries, "solo_profiles_6family_nscc_aligned.json"),
    ]:
        kept = [p for p in src_doc["profiles"] if p.get("benchmark") != "hotpotqa"]
        merged = kept + hp_list
        out_doc = {
            **src_doc,
            "model": DEFAULT_MODEL_ID,
            "families": sorted({str(p["benchmark"]) for p in merged}),
            "updated_utc": now_iso,
            "num_profiles": len(merged),
            "total_profiles": len(merged),
            "profiles": merged,
        }
        atomic_write_json(data_dir / out_name, out_doc)

    all_runs = [r for arr in raw_by_cid.values() for r in arr]
    summary_report = {
        "calibrated_utc": now_iso,
        "total_tasks": len(orig_profiles),
        "total_runs_executed": len(all_runs),
        "all_4way_audits_passed": all(bool((r.get("trace_audit") or {}).get("audit_passed")) for r in all_runs),
        "max_preemptions": max(int(r.get("solo_preemptions") or 0) for r in all_runs),
        "nscc_solvable_count": sum(1 for e in hp_native_entries if e["pass_rate"] == 1.0),
        "origin_solvable_count": sum(1 for e in orig_profiles if float(e.get("pass_rate") or 0.0) == 1.0),
        "nscc_vs_origin_ratio_median": round(statistics.median(ratios), 4) if ratios else None,
        "multi_run_cv_median": round(statistics.median(cvs), 6) if cvs else None,
        "profiles": hp_native_entries,
    }
    atomic_write_json(out_dir / "hotpotqa_nscc_solo_summary.json", summary_report)
    print("=== HOTPOTQA NSCC SOLO CALIBRATION SUMMARY ===", flush=True)
    print(json.dumps(summary_report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
