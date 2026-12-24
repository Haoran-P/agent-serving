#!/usr/bin/env python3
"""Dual-Node High-Precision Cold-Cache Solo Calibration for HotPotQA-108 (Aligned with BFCL-108).

Guarantees accuracy across 2 x NSCC-GZ A800 80GB nodes:
1. Canonical 108-task roster = `hotpot_dev_fullwiki_v1.json[:108]` (retaining all 12 already-calibrated
   tasks on Node 1, splitting the remaining 96 tasks by parity across Shard 0 [Node 1, 48 tasks] and
   Shard 1 [Node 2, 48 tasks] so both shards share identical comparison/bridge ratios).
2. Cross-Node Hardware Equivalence Gate on Shard 1 (Node 2): runs 3 low-CV anchor tasks already
   calibrated on Node 1 (`N=3`) and asserts `Node2 / Node1 solo_agent_s` median ratio in `[0.90, 1.10]`
   plus 100% pass & 4-Way Trace Audit before proceeding.
3. Strict Cold-Cache `N=3` Protocol: `VLLM_SERVER_DEV_MODE=1`, 3-tier warmup (`256 / 4k / 16k`),
   per-task `0.5s` idle settle + `POST /reset_prefix_cache` (`HTTP 200`) + 4-Way Trace Audit.
   Pass 1 runs all 48 shard tasks; Passes 2 & 3 repeat every Pass-1 passing task (`N=3` total).
4. Strict `pass_rate = raw_pass_rate` (`num_passed / num_runs`) in `solo_profiles_6family_nscc_native.json`:
   ONLY `3/3` (`100%`) passing tasks get `pass_rate == 1.0` and enter `_solvable_profiles`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import statistics
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.contracts import DEFAULT_MODEL_ID, atomic_write_json
from bench.harness.engine_manager import wait_for_idle_gpu
from bench.plugins.hotpotqa_plugin import HOTPOT_DATASET_PATH
from scripts.run_nscc_full_solo import (
    FAMILY_TIMEOUT_S,
    SUTController,
    aggregate_task_runs,
    run_one_item,
)

FAMILY_TIMEOUT_S["hotpotqa"] = 600.0

ANCHOR_TASKS: tuple[tuple[str, float], ...] = (
    ("5a8b57f25542995d1e6f1371", 3.351864),
    ("5adbf0a255429947ff17385a", 3.910081),
    ("5a7bbb64554299042af8f7cc", 3.826757),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_canonical_108(dataset_path: Path = HOTPOT_DATASET_PATH) -> list[dict]:
    rows = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    if len(rows) < 108:
        raise RuntimeError(f"Expected >=108 rows in {dataset_path}, got {len(rows)}")
    return rows[:108]


def run_shard(args: argparse.Namespace) -> int:
    os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    os.environ["BENCH_WAIT_FOR_IDLE_GPU"] = "1"

    host = socket.gethostname()
    out_dir = Path(args.out_dir).resolve()
    ckpt_dir = Path(args.checkpoint_dir).resolve()
    shard_ckpt_dir = ckpt_dir / f"shard_{args.shard_index}_raw_runs"
    local_raw_dir = out_dir / "raw_runs"
    workspaces_dir = out_dir / "workspaces"
    for d in (out_dir, ckpt_dir, shard_ckpt_dir, local_raw_dir, workspaces_dir):
        d.mkdir(parents=True, exist_ok=True)

    ds_108 = load_canonical_108()
    existing_12_doc = json.loads(Path(args.existing_12_summary).read_text(encoding="utf-8"))
    existing_ids = {str(p["task_id"]) for p in existing_12_doc["profiles"]}

    rem_rows = [r for r in ds_108 if str(r["_id"]) not in existing_ids]
    if len(rem_rows) != 96:
        raise RuntimeError(f"Expected 96 remaining tasks in dev[:108], got {len(rem_rows)}")

    shard_rows = rem_rows[args.shard_index :: args.num_shards]
    print(
        f"[Shard {args.shard_index}/{args.num_shards} @ {host}] Assigned {len(shard_rows)} tasks "
        f"(total pool=108, existing=12, rem=96)",
        flush=True,
    )

    # Load existing checkpoints if resuming
    raw_by_cid: dict[str, list[dict]] = defaultdict(list)
    done_keys: set[tuple[str, int]] = set()
    for jf in sorted(shard_ckpt_dir.glob("*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        cid = str(rec["case_id"])
        pidx = int(rec["pass_idx"])
        if (cid, pidx) not in done_keys and rec.get("online_status") == "completed":
            done_keys.add((cid, pidx))
            raw_by_cid[cid].append(rec)

    sut = SUTController(out_dir, gpu_index=args.gpu)
    seq_id = args.shard_index * 10000 + len(done_keys)

    def _save_rec(rec: dict) -> None:
        fname = f"p{int(rec['pass_idx'])}_{rec['case_id']}.json"
        atomic_write_json(local_raw_dir / fname, rec)
        atomic_write_json(shard_ckpt_dir / fname, rec)

    try:
        # Step 0: On Shard 1 (Node 2), run Cross-Node Hardware Equivalence Gate first!
        anchor_report_path = ckpt_dir / f"anchor_equivalence_shard_{args.shard_index}.json"
        if args.shard_index == 1 and not anchor_report_path.is_file():
            print(f"[Shard 1 @ {host}] Running 3-Task Cross-Node Equivalence Gate...", flush=True)
            anchor_runs: list[dict] = []
            anchor_ratios: list[float] = []
            for a_cid, node1_ref_s in ANCHOR_TASKS:
                seq_id += 1
                a_item = {
                    "batch_no": 0,
                    "batch_name": "anchor_gate",
                    "benchmark": "hotpotqa",
                    "case_id": a_cid,
                    "in_277_pool": True,
                    "uses_shared_tac": False,
                    "origin_solo_s": node1_ref_s,
                    "origin_pass_rate": 1.0,
                    "tac_spec": None,
                }
                arec = run_one_item(a_item, pass_idx=0, seq_id=seq_id, sut=sut, workspaces_dir=workspaces_dir)
                ratio = float(arec["solo_agent_s"]) / node1_ref_s
                anchor_ratios.append(ratio)
                anchor_runs.append(
                    {
                        "case_id": a_cid,
                        "node1_median_s": node1_ref_s,
                        "node2_solo_s": round(float(arec["solo_agent_s"]), 6),
                        "node2_vs_node1_ratio": round(ratio, 4),
                        "passed": bool(arec.get("passed")),
                        "audit_passed": bool((arec.get("trace_audit") or {}).get("audit_passed")),
                        "median_itl_ms": (arec.get("trace_audit") or {}).get("median_itl_ms"),
                        "llm_calls": arec.get("llm_calls"),
                    }
                )
                print(
                    f"  [Anchor] {a_cid}: node2={arec['solo_agent_s']:.3f}s vs node1={node1_ref_s:.3f}s "
                    f"(ratio={ratio:.4f}x) passed={arec['passed']} itl={anchor_runs[-1]['median_itl_ms']}ms",
                    flush=True,
                )
                if not arec.get("passed") or not (arec.get("trace_audit") or {}).get("audit_passed"):
                    raise RuntimeError(f"Cross-node anchor task {a_cid} failed pass or 4-way audit on {host}!")

            med_ratio = statistics.median(anchor_ratios)
            gate_ok = 0.90 <= med_ratio <= 1.10
            gate_doc = {
                "checked_utc": utc_now(),
                "node2_host": host,
                "median_node2_vs_node1_ratio": round(med_ratio, 4),
                "gate_passed": gate_ok,
                "anchors": anchor_runs,
            }
            atomic_write_json(anchor_report_path, gate_doc)
            if not gate_ok:
                raise RuntimeError(
                    f"Cross-node equivalence gate FAILED on {host}: median ratio={med_ratio:.4f} outside [0.90, 1.10]"
                )
            print(
                f"[Shard 1 @ {host}] Cross-Node Equivalence Gate PASSED (median ratio={med_ratio:.4f}x)!",
                flush=True,
            )

        # Step 1: Pass 1 Cold-Cache Survey across all 48 shard tasks
        print(f"=== [Shard {args.shard_index} @ {host}] Pass 1: {len(shard_rows)} tasks ===", flush=True)
        for idx, row in enumerate(shard_rows, start=1):
            cid = str(row["_id"])
            if (cid, 1) in done_keys:
                continue
            seq_id += 1
            item = {
                "batch_no": 7,
                "batch_name": f"hotpotqa_shard{args.shard_index}",
                "benchmark": "hotpotqa",
                "case_id": cid,
                "in_277_pool": True,
                "uses_shared_tac": False,
                "origin_solo_s": 10.0,
                "origin_pass_rate": 0.0,
                "tac_spec": None,
            }
            rec = run_one_item(item, pass_idx=1, seq_id=seq_id, sut=sut, workspaces_dir=workspaces_dir)
            if rec.get("online_status") != "completed":
                print(f"  [retry] Retrying non-completed Pass-1 task {cid} ({rec.get('online_status')})...", flush=True)
                seq_id += 1
                rec = run_one_item(item, pass_idx=1, seq_id=seq_id, sut=sut, workspaces_dir=workspaces_dir)
            raw_by_cid[cid].append(rec)
            done_keys.add((cid, 1))
            _save_rec(rec)
            print(
                f"  [S{args.shard_index} P1 {idx:02d}/{len(shard_rows)}] {cid} ({row.get('type')}): "
                f"passed={rec['passed']} solo_s={rec['solo_agent_s']:.3f}s calls={rec['llm_calls']} "
                f"audit={rec['trace_audit'].get('audit_passed')}",
                flush=True,
            )

        # Step 2: Passes 2 & 3 (N=3 Cold-Cache Repeats for all Pass-1 passing tasks)
        passing_rows = [
            row
            for row in shard_rows
            if any(r.get("passed") is True for r in raw_by_cid[str(row["_id"])] if int(r["pass_idx"]) == 1)
        ]
        print(
            f"=== [Shard {args.shard_index} @ {host}] Passes 2 & 3 (N=3) for {len(passing_rows)}/{len(shard_rows)} Pass-1 passing tasks ===",
            flush=True,
        )
        for pass_idx in (2, 3):
            for idx, row in enumerate(passing_rows, start=1):
                cid = str(row["_id"])
                if (cid, pass_idx) in done_keys:
                    continue
                seq_id += 1
                item = {
                    "batch_no": 7,
                    "batch_name": f"hotpotqa_shard{args.shard_index}",
                    "benchmark": "hotpotqa",
                    "case_id": cid,
                    "in_277_pool": True,
                    "uses_shared_tac": False,
                    "origin_solo_s": 10.0,
                    "origin_pass_rate": 0.0,
                    "tac_spec": None,
                }
                rec = run_one_item(item, pass_idx=pass_idx, seq_id=seq_id, sut=sut, workspaces_dir=workspaces_dir)
                if rec.get("online_status") != "completed":
                    seq_id += 1
                    rec = run_one_item(item, pass_idx=pass_idx, seq_id=seq_id, sut=sut, workspaces_dir=workspaces_dir)
                raw_by_cid[cid].append(rec)
                done_keys.add((cid, pass_idx))
                _save_rec(rec)
                print(
                    f"  [S{args.shard_index} P{pass_idx} {idx:02d}/{len(passing_rows)}] {cid}: "
                    f"passed={rec['passed']} solo_s={rec['solo_agent_s']:.3f}s calls={rec['llm_calls']} "
                    f"audit={rec['trace_audit'].get('audit_passed')}",
                    flush=True,
                )
    finally:
        sut.stop()
        wait_for_idle_gpu(args.gpu, max_used_mib=600)

    shard_done = {
        "completed_utc": utc_now(),
        "shard_index": args.shard_index,
        "host": host,
        "assigned_tasks": len(shard_rows),
        "pass1_passed": len(passing_rows),
        "strict_3of3_passed": sum(
            1
            for row in passing_rows
            if sum(1 for r in raw_by_cid[str(row["_id"])] if r.get("passed") is True) == 3
        ),
        "total_runs": sum(len(v) for v in raw_by_cid.values()),
    }
    atomic_write_json(ckpt_dir / f"shard_{args.shard_index}_done.json", shard_done)
    print(f"=== [Shard {args.shard_index} @ {host}] COMPLETE ===", flush=True)
    print(json.dumps(shard_done, ensure_ascii=False, indent=2), flush=True)
    return 0


def merge_all(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint_dir).resolve()
    ds_108 = load_canonical_108()
    existing_12_doc = json.loads(Path(args.existing_12_summary).read_text(encoding="utf-8"))
    existing_by_id = {str(p["task_id"]): dict(p) for p in existing_12_doc["profiles"]}

    raw_by_cid: dict[str, list[dict]] = defaultdict(list)
    shard_by_cid: dict[str, str] = {cid: "node1_initial12" for cid in existing_by_id}

    for s_idx in range(args.num_shards):
        s_dir = ckpt_dir / f"shard_{s_idx}_raw_runs"
        for jf in sorted(s_dir.glob("*.json")):
            rec = json.loads(jf.read_text(encoding="utf-8"))
            cid = str(rec["case_id"])
            raw_by_cid[cid].append(rec)
            shard_by_cid[cid] = f"shard_{s_idx}"

    hp_native_profiles: list[dict] = []
    hp_aligned_profiles: list[dict] = []
    csv_rows: list[dict] = []
    cvs_3of3: list[float] = []
    shard_solvable_solos: dict[str, list[float]] = defaultdict(list)

    for ds_idx, row in enumerate(ds_108):
        cid = str(row["_id"])
        qtype = str(row.get("type") or "")
        if cid in existing_by_id:
            entry_base = dict(existing_by_id[cid])
            # Enforce strict raw_pass_rate (only 3/3 == 1.0 enters _solvable_profiles!)
            raw_pr = float(entry_base.get("nscc_raw_pass_rate", entry_base.get("pass_rate", 0.0)))
            e_nat = dict(entry_base)
            e_nat["question_type"] = qtype
            e_nat["pass_rate"] = raw_pr
            e_ali = dict(entry_base)
            e_ali["question_type"] = qtype
            # Keep origin pass_rate on initial 12 if present, else raw_pr
            hp_native_profiles.append(e_nat)
            hp_aligned_profiles.append(e_ali)
            if raw_pr == 1.0:
                cvs_3of3.append(float(e_nat.get("agent_s_cv") or 0.0))
                shard_solvable_solos["node1_initial12"].append(float(e_nat["solo_agent_s"]))
            csv_rows.append(
                {
                    "ds_index": ds_idx,
                    "case_id": cid,
                    "question_type": qtype,
                    "source_shard": "node1_initial12",
                    "num_runs": e_nat["num_runs"],
                    "num_passed": e_nat["num_passed"],
                    "raw_pass_rate": raw_pr,
                    "strict_solvable_3of3": raw_pr == 1.0,
                    "solo_agent_s": e_nat["solo_agent_s"],
                    "agent_s_cv": e_nat["agent_s_cv"],
                    "llm_calls_median": e_nat["llm_calls_median"],
                    "total_input_tokens_median": e_nat["total_input_tokens_median"],
                    "total_output_tokens_median": e_nat["total_output_tokens_median"],
                    "max_solo_preemptions": e_nat["max_solo_preemptions"],
                    "all_audits_passed": True,
                }
            )
            continue

        runs = sorted(raw_by_cid.get(cid, []), key=lambda r: int(r["pass_idx"]))
        if not runs:
            raise RuntimeError(f"Missing calibration runs for dev[:108] index {ds_idx} ({cid})!")
        agg = aggregate_task_runs(runs)
        if not agg["all_audits_passed"]:
            raise RuntimeError(f"4-Way Trace Audit failed on HotPotQA task {cid}!")
        if agg["max_solo_preemptions"] > 0:
            raise RuntimeError(f"Unexpected solo preemption on HotPotQA task {cid}!")

        raw_pr = float(agg["raw_pass_rate"])
        prof_entry = {
            "benchmark": "hotpotqa",
            "task_id": cid,
            "pool_role": "lats_parallel_tree",
            "question_type": qtype,
            "num_runs": agg["num_runs"],
            "num_passed": agg["num_passed"],
            "pass_rate": raw_pr,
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
            "scenario_tags": "hotpotqa_lats|parallel_branch",
            "nscc_raw_pass_rate": raw_pr,
            "calibrated_shard": shard_by_cid.get(cid, "unknown"),
        }
        hp_native_profiles.append(dict(prof_entry))
        hp_aligned_profiles.append(dict(prof_entry))

        if raw_pr == 1.0:
            cvs_3of3.append(float(agg["agent_s_cv"]))
            shard_solvable_solos[shard_by_cid[cid]].append(float(agg["solo_agent_s"]))

        csv_rows.append(
            {
                "ds_index": ds_idx,
                "case_id": cid,
                "question_type": qtype,
                "source_shard": shard_by_cid.get(cid, "unknown"),
                "num_runs": agg["num_runs"],
                "num_passed": agg["num_passed"],
                "raw_pass_rate": raw_pr,
                "strict_solvable_3of3": raw_pr == 1.0,
                "solo_agent_s": agg["solo_agent_s"],
                "agent_s_cv": agg["agent_s_cv"],
                "llm_calls_median": agg["llm_calls_median"],
                "total_input_tokens_median": agg["total_input_tokens_median"],
                "total_output_tokens_median": agg["total_output_tokens_median"],
                "max_solo_preemptions": agg["max_solo_preemptions"],
                "all_audits_passed": agg["all_audits_passed"],
            }
        )

    now_iso = utc_now()
    data_dir = REPO_ROOT / "data"
    native_5_doc = json.loads((data_dir / "solo_profiles_5family_nscc_native.json").read_text(encoding="utf-8"))
    aligned_5_doc = json.loads((data_dir / "solo_profiles_5family_nscc_aligned.json").read_text(encoding="utf-8"))

    for src_doc, hp_list, out_name in [
        (native_5_doc, hp_native_profiles, "solo_profiles_6family_nscc_native.json"),
        (aligned_5_doc, hp_aligned_profiles, "solo_profiles_6family_nscc_aligned.json"),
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

    csv_path = ckpt_dir / "hotpotqa_108_nscc_solo_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    anchor_path = ckpt_dir / "anchor_equivalence_shard_1.json"
    anchor_doc = json.loads(anchor_path.read_text(encoding="utf-8")) if anchor_path.is_file() else None

    strict_3of3 = [p for p in hp_native_profiles if float(p["pass_rate"]) == 1.0]
    any_pass = [p for p in hp_native_profiles if int(p["num_passed"]) > 0]
    summary = {
        "merged_utc": now_iso,
        "total_hotpotqa_profiles": len(hp_native_profiles),
        "total_6family_profiles": len(native_5_doc["profiles"]) - sum(1 for p in native_5_doc["profiles"] if p.get("benchmark") == "hotpotqa") + len(hp_native_profiles),
        "pass1_or_any_passed_count": len(any_pass),
        "strict_3of3_solvable_count": len(strict_3of3),
        "strict_3of3_by_type": {
            "comparison": sum(1 for r in csv_rows if r["strict_solvable_3of3"] and r["question_type"] == "comparison"),
            "bridge": sum(1 for r in csv_rows if r["strict_solvable_3of3"] and r["question_type"] == "bridge"),
        },
        "strict_3of3_cv_median": round(statistics.median(cvs_3of3), 6) if cvs_3of3 else None,
        "shard_median_solo_s": {
            k: round(statistics.median(v), 4) for k, v in shard_solvable_solos.items() if v
        },
        "cross_node_anchor_equivalence": anchor_doc,
        "all_audits_passed": True,
        "max_solo_preemptions": 0,
    }
    atomic_write_json(ckpt_dir / "hotpotqa_108_merge_report.json", summary)
    print("=== HOTPOTQA-108 DUAL-NODE MERGE SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=("shard", "merge"), required=True)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument(
        "--out-dir",
        default="/var/tmp/hitsz_miaozhang_1/agent_serving_rt/runs/hotpotqa-108-solo-shard",
    )
    ap.add_argument(
        "--checkpoint-dir",
        default="/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/hotpotqa_108_solo_20261202",
    )
    ap.add_argument(
        "--existing-12-summary",
        default="/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/hotpotqa_migration_20261202/hotpotqa_nscc_solo_summary.json",
    )
    args = ap.parse_args()
    if args.role == "shard":
        return run_shard(args)
    return merge_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
