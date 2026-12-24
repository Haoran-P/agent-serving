#!/usr/bin/env python3
"""Serial cold-cache Solo calibration for all 24 uncalibrated Qwen-passing SAB tasks (fixed 11 turns).

Separates execution strictly across two sequential single-GPU phases so at most 1 idle GPU is used:
1. Phase A (Online Serving): Boots 3-Layer SUT (`SABPlugin` -> `Gateway` (`NoOpPolicy`) -> `vLLM` at
   `gpu_memory_utilization=0.95`, `max_num_seqs=48`, `VLLM_SERVER_DEV_MODE=1`), calls
   `POST /reset_prefix_cache` (HTTP 200) before EVERY task for a 100% cold KV cache, executes fixed
   11 turns (`1 initial + 10 revisions`), and stops SUT (`mgr.stop_all()`).
2. Phase B (Offline Grading & Cleanup): Grades deterministic tasks via `official_grade` and visual
   tasks via the offline multimodal `TACJudgeServer` (`Qwen3.6-35B-A3B` with vision tower enabled),
   cleans up sandbox `rootfs`, stops `TACJudgeServer`, and merges results into
   `data/solo_profiles_5family.json`.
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
from urllib.request import ProxyHandler, Request, build_opener

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.contracts import (
    DEFAULT_MODEL_ID,
    ROUTE_TASK_END,
    ROUTE_TASK_START,
    SOLO_PROFILES_PATH,
    TaskEndPayload,
    TaskStartPayload,
    atomic_write_json,
)
from bench.harness.engine_manager import EngineManager, wait_for_idle_gpu
from bench.plugins.sab_plugin import SABPlugin

OPENER = build_opener(ProxyHandler({}))

# 24 Qwen-passing SAB candidates not yet passing in solo_profiles_5family.json (ordered fast -> heavy;
# sab:3, 11, 53, 58 are already calibrated with pass_rate=1.0; sab:41 excluded due to 23.5K input).
CANDIDATE_SAB_IDS: list[str] = [
    "20",
    "6",
    "57",
    "94",
    "91",
    "66",
    "92",
    "93",
    "54",
    "88",
    "27",
    "50",
    "73",
    "49",
    "90",
    "17",
    "32",
    "80",
    "33",
    "84",
    "83",
    "46",
    "79",
    "76",
]


def _http_post(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 30.0) -> tuple[int, str]:
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = Request(url, data=body, headers=headers, method="POST")
    with OPENER.open(req, timeout=timeout_s) as resp:
        return int(resp.status), resp.read().decode("utf-8", errors="replace")


def build_sab_profile_from_record(rec: dict[str, Any]) -> dict[str, Any]:
    solo_s = float(rec["solo_agent_s"])
    tier = "short" if solo_s < 15.0 else ("medium" if solo_s < 150.0 else "long")
    wait_ratio = float(rec["tool_wait_ratio"])
    tags = ["M2_decode"]
    if wait_ratio >= 0.15:
        tags.append("M4_wait")
    if solo_s < 150.0:
        tags.append("U_candidate_medium")
    return {
        "benchmark": "sab",
        "task_id": str(rec["case_id"]),
        "case_id": str(rec["case_id"]),
        "grading_mode": rec.get("grading_mode", "unknown"),
        "pool_role": "core_solvable",
        "num_runs": 1,
        "num_passed": 1 if rec["passed"] else 0,
        "pass_rate": 1.0 if rec["passed"] else 0.0,
        "solo_agent_s": round(solo_s, 6),
        "solo_e2e_s": round(float(rec["solo_e2e_s"]), 6),
        "agent_s_min": round(solo_s, 6),
        "agent_s_max": round(solo_s, 6),
        "agent_s_cv": 0.0,
        "duration_tier": tier,
        "llm_calls_median": int(rec["llm_calls"]),
        "first_turn_prompt_tokens": int(rec["first_turn_prompt_tokens"]),
        "max_prompt_tokens": int(rec["max_prompt_tokens"]),
        "max_prompt_jump_tokens": int(rec["max_prompt_jump_tokens"]),
        "total_input_tokens_median": int(rec["total_input_tokens"]),
        "total_output_tokens_median": int(rec["total_output_tokens"]),
        "tool_wait_s_median": round(float(rec["tool_wait_s"]), 6),
        "tool_wait_ratio_median": round(wait_ratio, 6),
        "peak_kv_cache_pct": round(float(rec.get("peak_kv_cache_pct", 0.0)), 4),
        "max_solo_preemptions": 0,
        "scenario_tags": "|".join(tags),
    }


def merge_into_solo_profiles(profiles_path: Path, records_dir: Path) -> dict[str, Any]:
    raw = json.loads(profiles_path.read_text(encoding="utf-8"))
    is_dict_root = isinstance(raw, dict)
    profs: list[dict[str, Any]] = list(raw["profiles"] if is_dict_root else raw)
    by_key = {(str(p["benchmark"]), str(p.get("task_id") or p.get("case_id"))): p for p in profs}

    added = 0
    updated = 0
    newly_passed = 0
    for rec_file in sorted(records_dir.glob("*.json"), key=lambda p: int(p.stem)):
        rec = json.loads(rec_file.read_text(encoding="utf-8"))
        if rec.get("online_status") != "completed" or float(rec.get("solo_agent_s", 0.0)) <= 0.0:
            continue
        if rec.get("grade_status") != "graded":
            continue
        prof = build_sab_profile_from_record(rec)
        key = ("sab", prof["task_id"])
        prev = by_key.get(key)
        if prev is None:
            added += 1
        else:
            updated += 1
        if prof["pass_rate"] == 1.0 and (prev is None or float(prev.get("pass_rate") or 0.0) == 0.0):
            newly_passed += 1
        by_key[key] = prof

    merged_list = sorted(
        by_key.values(),
        key=lambda p: (str(p["benchmark"]), str(p.get("task_id") or p.get("case_id"))),
    )
    backup_path = profiles_path.with_name("solo_profiles_5family.pre_sab_expand.json")
    if not backup_path.exists():
        shutil.copy2(profiles_path, backup_path)

    if is_dict_root:
        out_obj = dict(raw)
        out_obj["profiles"] = merged_list
        out_obj["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        out_obj["num_profiles"] = len(merged_list)
        out_obj["total_profiles"] = len(merged_list)
    else:
        out_obj = merged_list

    atomic_write_json(profiles_path, out_obj)
    total_sab_solvable = sum(
        1 for p in merged_list if p["benchmark"] == "sab" and float(p.get("pass_rate") or 0.0) > 0.0
    )
    return {
        "total_profiles": len(merged_list),
        "added_sab_profiles": added,
        "updated_sab_profiles": updated,
        "newly_passed_sab_tasks": newly_passed,
        "total_sab_solvable": total_sab_solvable,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate 24 Qwen-passing SAB tasks (fixed 11 turns)")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/sab-solo-expand-20261130")
    ap.add_argument("--profiles-path", type=Path, default=SOLO_PROFILES_PATH)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=48)
    ap.add_argument("--task-timeout-s", type=float, default=900.0)
    ap.add_argument("--ids", nargs="*", default=None, help="Optional subset of SAB task IDs")
    args = ap.parse_args()

    os.environ["BENCH_WAIT_FOR_IDLE_GPU"] = "1"
    os.environ["VLLM_SERVER_DEV_MODE"] = "1"

    out_dir = args.out_dir.resolve()
    online_dir = out_dir / "online_records"
    records_dir = out_dir / "records"
    workspaces_dir = out_dir / "workspaces"
    engine_dir = out_dir / f"engine_{int(time.time())}"
    online_dir.mkdir(parents=True, exist_ok=True)
    records_dir.mkdir(parents=True, exist_ok=True)
    workspaces_dir.mkdir(parents=True, exist_ok=True)

    target_ids = [str(int(x)) for x in args.ids] if args.ids else list(CANDIDATE_SAB_IDS)
    pending_online = [
        cid
        for cid in target_ids
        if not (records_dir / f"{cid}.json").is_file()
        and not (
            (online_dir / f"{cid}.json").is_file()
            and (workspaces_dir / f"seq_{int(cid):04d}" / "online-result.json").is_file()
        )
    ]
    print(
        f"Target SAB candidates: {len(target_ids)} | Pending Phase A (online): {len(pending_online)}",
        flush=True,
    )

    plugin = SABPlugin()

    # ========================================================================
    # Phase A: Online Cold-Cache Solo Execution (Single GPU)
    # ========================================================================
    if pending_online:
        gpu_info = wait_for_idle_gpu(args.gpu, max_used_mib=500)
        chosen_gpu = int(gpu_info["gpu_index"])
        print(
            f"[Phase A] Booting 3-Layer SUT on GPU {chosen_gpu} "
            f"(util={args.gpu_memory_utilization}, max_seqs={args.max_num_seqs})...",
            flush=True,
        )
        mgr = EngineManager(
            engine_dir,
            gpu_index=chosen_gpu,
            policy_spec="noop",
            max_model_len=32768,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            allow_port_fallback=True,
        )
        try:
            mgr.start_all()
            st_w, _ = _http_post(
                f"{mgr.vllm_url}/v1/chat/completions",
                {
                    "model": DEFAULT_MODEL_ID,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout_s=60.0,
            )
            if st_w != 200:
                raise RuntimeError(f"Warmup failed with HTTP {st_w}")
            st_r, _ = _http_post(f"{mgr.vllm_url}/reset_prefix_cache", None, timeout_s=15.0)
            if st_r != 200:
                raise RuntimeError(f"POST /reset_prefix_cache failed with HTTP {st_r}")
            print(
                f"[Phase A] SUT ready ({mgr.gateway_url} -> {mgr.vllm_url}); "
                "/reset_prefix_cache verified HTTP 200.",
                flush=True,
            )

            for idx, cid in enumerate(pending_online, start=1):
                st_rst, _ = _http_post(f"{mgr.vllm_url}/reset_prefix_cache", None, timeout_s=15.0)
                if st_rst != 200:
                    raise RuntimeError(f"reset_prefix_cache before sab:{cid} failed: HTTP {st_rst}")

                run_tid = f"seq_{int(cid):04d}"
                wdir = workspaces_dir / run_tid
                if wdir.exists():
                    plugin.cleanup(cid, wdir)
                    shutil.rmtree(wdir, ignore_errors=True)
                wdir.mkdir(parents=True, exist_ok=True)

                e2e_t0 = time.monotonic_ns()
                prep_meta = plugin.prepare(cid, wdir)
                sub_ns = time.monotonic_ns()
                _http_post(
                    f"{mgr.gateway_url}{ROUTE_TASK_START}",
                    TaskStartPayload(run_task_id=run_tid, priority="normal", submitted_ns=sub_ns).to_dict(),
                    timeout_s=15.0,
                )
                on_res = plugin.run_online(
                    run_task_id=run_tid,
                    case_id=cid,
                    priority="normal",
                    workdir=wdir,
                    gateway_url=mgr.gateway_url,
                    timeout_s=float(args.task_timeout_s),
                )
                _http_post(
                    f"{mgr.gateway_url}{ROUTE_TASK_END}",
                    TaskEndPayload(
                        run_task_id=run_tid,
                        finished_ns=time.monotonic_ns(),
                        status=on_res.status if on_res.status in ("completed", "error", "timeout") else "completed",
                    ).to_dict(),
                    timeout_s=15.0,
                )
                e2e_online_t1 = time.monotonic_ns()

                reqs = [r for r in on_res.requests if r.role == "agent"]
                ins = [int(r.input_tokens) for r in reqs]
                outs = [int(r.output_tokens) for r in reqs]
                jumps = [ins[0]] + [max(0, ins[i] - ins[i - 1]) for i in range(1, len(ins))] if ins else [0]
                solo_agent_s = max(1e-6, (on_res.agent_end_ns - on_res.agent_start_ns) / 1e9)
                solo_e2e_s = max(solo_agent_s, (e2e_online_t1 - e2e_t0) / 1e9)
                tool_wait_s = sum(max(0, (t.end_ns or t.start_ns) - t.start_ns) for t in on_res.tools) / 1e9
                tool_wait_ratio = min(1.0, tool_wait_s / solo_agent_s)

                online_rec = {
                    "case_id": cid,
                    "run_task_id": run_tid,
                    "grading_mode": prep_meta.get("grading_mode", "unknown"),
                    "online_status": on_res.status,
                    "online_error": on_res.error,
                    "solo_agent_s": round(solo_agent_s, 6),
                    "solo_e2e_s": round(solo_e2e_s, 6),
                    "llm_calls": len(reqs),
                    "first_turn_prompt_tokens": ins[0] if ins else 0,
                    "max_prompt_tokens": max(ins) if ins else 0,
                    "max_prompt_jump_tokens": max(jumps) if jumps else 0,
                    "total_input_tokens": sum(ins),
                    "total_output_tokens": sum(outs),
                    "tool_wait_s": round(tool_wait_s, 6),
                    "tool_wait_ratio": round(tool_wait_ratio, 6),
                    "peak_kv_cache_pct": round((max(ins) / float((json.loads((mgr.run_dir / "run-device.json").read_text(encoding="utf-8")).get("kv_cache_tokens") if (mgr.run_dir / "run-device.json").is_file() else None) or 500000.0)) * 100.0, 4) if ins else 0.0,
                }
                atomic_write_json(online_dir / f"{cid}.json", online_rec)
                print(
                    f"[Phase A {idx:02d}/{len(pending_online):02d}] sab:{cid:>3s} ({online_rec['grading_mode']:19s}) | "
                    f"status={on_res.status:9s} | solo={solo_agent_s:6.1f}s (wait={tool_wait_s:5.1f}s) | "
                    f"calls={len(reqs):2d} | max_in={online_rec['max_prompt_tokens']:5d} | "
                    f"tot_out={online_rec['total_output_tokens']:5d}",
                    flush=True,
                )
        finally:
            print("[Phase A] Stopping SUT and releasing GPU before Stage 3 offline grading...", flush=True)
            mgr.stop_all()

    # ========================================================================
    # Phase B: Offline Stage 3 Grading (Deterministic + Multimodal Vision)
    # ========================================================================
    pending_grade = [
        cid
        for cid in target_ids
        if not (records_dir / f"{cid}.json").is_file() and (online_dir / f"{cid}.json").is_file()
    ]
    print(f"[Phase B] Pending offline grading: {len(pending_grade)}", flush=True)
    if pending_grade:
        try:
            for idx, cid in enumerate(pending_grade, start=1):
                online_rec = json.loads((online_dir / f"{cid}.json").read_text(encoding="utf-8"))
                run_tid = str(online_rec["run_task_id"])
                wdir = workspaces_dir / run_tid

                gr_res = plugin.grade(run_tid, cid, wdir)
                if gr_res.grade_status == "graded":
                    plugin.cleanup(cid, wdir)
                    shutil.rmtree(wdir, ignore_errors=True)

                rec = {
                    **online_rec,
                    "grade_status": gr_res.grade_status,
                    "passed": bool(gr_res.passed),
                    "score": gr_res.score,
                    "grade_error": gr_res.error,
                    "judge_detail": (gr_res.details or {}).get("judge_detail"),
                    "visual_parts": (gr_res.details or {}).get("visual_parts"),
                }
                atomic_write_json(records_dir / f"{cid}.json", rec)
                print(
                    f"[Phase B {idx:02d}/{len(pending_grade):02d}] sab:{cid:>3s} | "
                    f"grade_status={gr_res.grade_status:6s} | passed={str(gr_res.passed):5s} | "
                    f"detail={str(rec.get('judge_detail') or gr_res.error)[:90]}",
                    flush=True,
                )
        finally:
            td_info = plugin.teardown_run()
            print(f"[Phase B] Plugin teardown complete: {td_info}", flush=True)

    summary = merge_into_solo_profiles(args.profiles_path, records_dir)
    done_recs = [json.loads(p.read_text()) for p in sorted(records_dir.glob("*.json"), key=lambda p: int(p.stem))]
    summary["calibrated_records"] = len(done_recs)
    summary["calibrated_passed_ids"] = [r["case_id"] for r in done_recs if r.get("passed")]
    summary["calibrated_failed_ids"] = [r["case_id"] for r in done_recs if not r.get("passed")]
    atomic_write_json(out_dir / "calibration-summary.json", summary)
    print("\nSAB Solo calibration merge summary:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
