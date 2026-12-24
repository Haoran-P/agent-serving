#!/usr/bin/env python3
"""Serial cold-cache Solo calibration for all 68 remaining passed BFCL V4 `multi_turn_long_context` tasks.

Uses `VLLM_SERVER_DEV_MODE=1` + `POST /reset_prefix_cache` between every task so each Solo calibration
starts from a 100% cold KV cache while running through the exact 3-Layer stack (`BFCLPlugin` ->
`Gateway` (`NoOpPolicy`) -> `vLLM` at `gpu_memory_utilization=0.95`, `max_num_seqs=48`).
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
from bench.harness.engine_manager import EngineManager, query_gpus, select_idle_gpu
from bench.plugins.bfcl_plugin import BFCLPlugin

OPENER = build_opener(ProxyHandler({}))
BFCL_SCORE_JSON = Path(
    "/root/phr/outputs/m0-smoke/bfcl/full-v4-qwen36/score/Qwen3.6-35B-A3B-FC/multi_turn/BFCL_v4_multi_turn_long_context_score.json"
)
BFCL_RESULT_JSON = Path(
    "/root/phr/outputs/m0-smoke/bfcl/full-v4-qwen36/result/Qwen3.6-35B-A3B-FC/multi_turn/BFCL_v4_multi_turn_long_context_result.json"
)


def _wait_for_stable_idle_gpu(preferred_gpu: int | None = None, max_used_mib: int = 500) -> int:
    """Wait until at least one A800 GPU stays <= max_used_mib across two checks 10s apart."""
    logged_wait = False
    while True:
        gpus1 = query_gpus()
        idle1 = [
            idx
            for idx, info in sorted(gpus1.items())
            if (preferred_gpu is None or idx == preferred_gpu) and int(info["memory_used_mib"]) <= max_used_mib
        ]
        if idle1:
            candidate = idle1[0]
            time.sleep(10.0)
            gpus2 = query_gpus()
            if candidate in gpus2 and int(gpus2[candidate]["memory_used_mib"]) <= max_used_mib:
                return candidate
        if not logged_wait:
            used_str = ", ".join(f"GPU{k}:{v['memory_used_mib']}MiB" for k, v in sorted(gpus1.items()))
            print(f"[WAIT] All GPUs currently in use ({used_str}); waiting politely for an idle GPU <= {max_used_mib} MiB...", flush=True)
            logged_wait = True
        time.sleep(15.0)


def _http_post(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 30.0) -> tuple[int, str]:
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = Request(url, data=body, headers=headers, method="POST")
    with OPENER.open(req, timeout=timeout_s) as resp:
        return int(resp.status), resp.read().decode("utf-8", errors="replace")


def discover_missing_passed_bfcl_long_ids(profiles_path: Path) -> list[str]:
    raw = json.loads(profiles_path.read_text(encoding="utf-8"))
    profs = raw["profiles"] if isinstance(raw, dict) else raw
    existing = {str(p.get("task_id") or p.get("case_id")) for p in profs if p.get("benchmark") == "bfcl"}

    score_lines = [json.loads(line) for line in BFCL_SCORE_JSON.read_text(encoding="utf-8").splitlines() if line.strip()]
    failed_ids = {str(x["id"]) for x in score_lines[1:] if not x.get("valid", False)}
    result_ids = [
        str(json.loads(line)["id"])
        for line in BFCL_RESULT_JSON.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    candidates = [cid for cid in result_ids if cid not in failed_ids and cid not in existing]
    candidates.sort(key=lambda s: int(s.rsplit("_", 1)[1]))
    return candidates


def build_profile_from_record(rec: dict[str, Any]) -> dict[str, Any]:
    solo_s = float(rec["solo_agent_s"])
    tier = "short" if solo_s < 15.0 else ("medium" if solo_s < 45.0 else "long")
    return {
        "benchmark": "bfcl",
        "task_id": rec["case_id"],
        "case_id": rec["case_id"],
        "pool_role": "long_context_32k_safe",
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
        "tool_wait_ratio_median": round(float(rec["tool_wait_ratio"]), 6),
        "peak_kv_cache_pct": round(float(rec.get("peak_kv_cache_pct", 0.0)), 4),
        "max_solo_preemptions": 0,
        "scenario_tags": "M1_prefill|M3_kv|M5_short|U_candidate_short",
    }


def merge_into_solo_profiles(profiles_path: Path, records_dir: Path) -> dict[str, Any]:
    raw = json.loads(profiles_path.read_text(encoding="utf-8"))
    is_dict_root = isinstance(raw, dict)
    profs: list[dict[str, Any]] = list(raw["profiles"] if is_dict_root else raw)
    by_key = {(str(p["benchmark"]), str(p.get("task_id") or p.get("case_id"))): p for p in profs}

    added = 0
    added_passed = 0
    for rec_file in sorted(records_dir.glob("*.json"), key=lambda p: int(p.stem.rsplit("_", 1)[1])):
        rec = json.loads(rec_file.read_text(encoding="utf-8"))
        if rec.get("online_status") != "completed" or float(rec.get("solo_agent_s", 0.0)) <= 0.0:
            continue
        prof = build_profile_from_record(rec)
        key = ("bfcl", prof["task_id"])
        if key not in by_key:
            added += 1
            if prof["pass_rate"] == 1.0:
                added_passed += 1
        by_key[key] = prof

    merged_list = sorted(by_key.values(), key=lambda p: (str(p["benchmark"]), str(p.get("task_id") or p.get("case_id"))))
    backup_path = profiles_path.with_name("solo_profiles_5family.pre_bfcl_expand.json")
    if not backup_path.exists():
        shutil.copy2(profiles_path, backup_path)

    if is_dict_root:
        out_obj = dict(raw)
        out_obj["profiles"] = merged_list
        out_obj["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        out_obj["num_profiles"] = len(merged_list)
    else:
        out_obj = merged_list

    atomic_write_json(profiles_path, out_obj)
    total_bfcl_lc_solv = sum(
        1
        for p in merged_list
        if p["benchmark"] == "bfcl"
        and p.get("pool_role") == "long_context_32k_safe"
        and float(p.get("pass_rate", 0.0)) == 1.0
    )
    return {
        "total_profiles": len(merged_list),
        "added_profiles": added,
        "added_passed": added_passed,
        "total_bfcl_long_context_solvable": total_bfcl_lc_solv,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate remaining passed BFCL multi_turn_long_context tasks")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/bfcl-long-solo-20261129")
    ap.add_argument("--profiles-path", type=Path, default=SOLO_PROFILES_PATH)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=48)
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    records_dir = out_dir / "records"
    workspaces_dir = out_dir / "workspaces"
    engine_dir = out_dir / f"engine_{int(time.time())}"
    records_dir.mkdir(parents=True, exist_ok=True)
    workspaces_dir.mkdir(parents=True, exist_ok=True)

    candidates = discover_missing_passed_bfcl_long_ids(args.profiles_path)
    pending = [cid for cid in candidates if not (records_dir / f"{cid}.json").is_file()]
    print(f"Total missing BFCL long_context candidates: {len(candidates)} | Pending: {len(pending)}", flush=True)

    if pending:
        os.environ["VLLM_SERVER_DEV_MODE"] = "1"
        chosen_gpu = _wait_for_stable_idle_gpu(args.gpu, max_used_mib=500)
        print(f"Booting single-GPU 3-Layer SUT on GPU {chosen_gpu} (util={args.gpu_memory_utilization}, max_seqs={args.max_num_seqs})...", flush=True)

        mgr = EngineManager(
            engine_dir,
            gpu_index=chosen_gpu,
            policy_spec="noop",
            max_model_len=32768,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            allow_port_fallback=True,
        )
        plugin = BFCLPlugin()
        try:
            mgr.start_all()
            # Warmup Triton kernels once, then verify /reset_prefix_cache HTTP 200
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
            print(f"SUT ready ({mgr.gateway_url} -> {mgr.vllm_url}); /reset_prefix_cache verified HTTP 200.", flush=True)

            for idx, cid in enumerate(pending, start=1):
                st_rst, _ = _http_post(f"{mgr.vllm_url}/reset_prefix_cache", None, timeout_s=15.0)
                if st_rst != 200:
                    raise RuntimeError(f"reset_prefix_cache before {cid} failed: HTTP {st_rst}")

                run_tid = f"solo_{idx:04d}"
                wdir = workspaces_dir / cid
                if wdir.exists():
                    shutil.rmtree(wdir)
                wdir.mkdir(parents=True, exist_ok=True)

                e2e_t0 = time.monotonic_ns()
                plugin.prepare(cid, wdir)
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
                    timeout_s=300.0,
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
                gr_res = plugin.grade(run_tid, cid, wdir)
                e2e_t1 = time.monotonic_ns()
                plugin.cleanup(cid, wdir)
                shutil.rmtree(wdir, ignore_errors=True)

                reqs = [r for r in on_res.requests if r.role == "agent"]
                ins = [int(r.input_tokens) for r in reqs]
                outs = [int(r.output_tokens) for r in reqs]
                jumps = [ins[0]] + [max(0, ins[i] - ins[i - 1]) for i in range(1, len(ins))] if ins else [0]
                solo_agent_s = max(1e-6, (on_res.agent_end_ns - on_res.agent_start_ns) / 1e9)
                solo_e2e_s = max(solo_agent_s, (e2e_t1 - e2e_t0) / 1e9)
                tool_wait_s = sum(max(0, t.end_ns - t.start_ns) for t in on_res.tools) / 1e9
                tool_wait_ratio = min(1.0, tool_wait_s / solo_agent_s)

                rec = {
                    "case_id": cid,
                    "online_status": on_res.status,
                    "passed": bool(gr_res.passed),
                    "score": gr_res.score,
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
                atomic_write_json(records_dir / f"{cid}.json", rec)
                if idx % 5 == 0 or idx == len(pending):
                    done_recs = [json.loads(p.read_text()) for p in records_dir.glob("*.json")]
                    pass_cnt = sum(1 for r in done_recs if r.get("passed"))
                    print(
                        f"[{idx:02d}/{len(pending):02d}] {cid:32s} solo={solo_agent_s:6.2f}s calls={len(reqs):2d} "
                        f"t1={rec['first_turn_prompt_tokens']:5d} max_in={rec['max_prompt_tokens']:6d} passed={rec['passed']} "
                        f"(cum_passed={pass_cnt}/{len(done_recs)})",
                        flush=True,
                    )
        finally:
            mgr.stop_all()

    summary = merge_into_solo_profiles(args.profiles_path, records_dir)
    atomic_write_json(out_dir / "calibration-summary.json", summary)
    print("\nCalibration merge summary:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
