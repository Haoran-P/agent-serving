#!/usr/bin/env python3
"""Resumable single-GPU resident 64k cold-cache solo trajectory collector for Qwen4-35B-A3B (vLLM 0.35).

Design highlights:
  - Leaves Qwen3.6-35B-A3B defaults and trajectories 100% untouched; runs Qwen4-35B-A3B via isolated
    `vllm-qwen4` overlay env (`vLLM 0.35`, PLE CPU offload, BF16 QSA indexer on A800, eager Lustre load).
  - Sets `BENCH_MODEL_ID` BEFORE importing `bench.plugins` so all 6 families (`bfcl`, `tau`, `hotpotqa`,
    `tac`, `sab`, `swe`) request `Qwen4-35B-A3B` cleanly.
  - Uses DeepSeek API offline judge (`.secrets/deepseek_judge.json`) for TAC/SAB LLM-judged tasks.
  - Supports `--phase {smoke6|smoke7|sample50|non_tac|tac_isolated|tac_shared|tac_all|all}`,
    `--families`, `--shard-index/--num-shards` for multi-node parallel collection, `--export-only`,
    and exports BOTH `solo_profiles_6family_nscc_qwen4.json` and `all_646_solo_64k_summary.csv`
    (compatible with `bench.replay.scenario_v2.load_trajectory_catalog` and `run_multi_engine_scenario_replay.py`).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback
from typing import Any

# Pre-extract --model-id BEFORE importing bench.contracts / bench.plugins so DEFAULT_MODEL_ID propagates everywhere.
def _preparse_model_id(argv: list[str]) -> str:
    for i, tok in enumerate(argv):
        if tok == "--model-id" and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--model-id="):
            return tok.split("=", 1)[1]
    return os.environ.get("BENCH_MODEL_ID", "Qwen4-35B-A3B")


if __name__ == "__main__":
    os.environ["BENCH_MODEL_ID"] = _preparse_model_id(sys.argv[1:])

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.contracts import (
    DEFAULT_MAX_MODEL_LEN,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_VLLM_HTTP_JSONL,
    FILE_VLLM_WORKER_JSONL,
    ROUTE_TASK_END,
    TaskEndPayload,
    TaskStartPayload,
)
from bench.harness.engine_manager import EngineManager, wait_for_idle_gpu
from bench.model_profile import (
    DEFAULT_QWEN4_MODEL_ID,
    DEFAULT_QWEN4_MODEL_PATH,
    resolve_model_profile,
)
from bench.replay.roster_646 import SMOKE7_KEYS, build_roster_646
from bench.replay.trajectory_loader import audit_single_task_traces, package_and_save_task_trajectory
from scripts.run_nscc_full_solo import grade_with_retry, http_post_json, read_jsonl_slice

SEC_NS = 1_000_000_000

DEFAULT_EXPORT_ROOT = Path(
    "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/trajectories_v035_qwen4_64k"
)
DEFAULT_SHM_WORK_DIR = Path("/dev/shm/qwen4_solo_rec")

SMOKE6_KEYS: tuple[tuple[str, str], ...] = (
    ("hotpotqa", "5a7bbb64554299042af8f7cc"),
    ("bfcl", "multi_turn_base_108"),
    ("tau", "17"),
    ("tac", "ds-sql-exercise"),
    ("sab", "92"),
    ("swe", "django__django-11049"),
)

FAMILY_TIMEOUT_S: dict[str, float] = {
    "bfcl": 600.0,
    "tau": 600.0,
    "hotpotqa": 600.0,
    "sab": 900.0,
    "swe": 1200.0,
    "tac": 1200.0,
}

SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "slug",
    "batch_name",
    "benchmark",
    "case_id",
    "pool_role",
    "is_expanded",
    "uses_shared_tac",
    "tier",
    "replay_eligible",
    "online_status",
    "grade_status",
    "passed",
    "score",
    "solo_agent_s",
    "wall_online_s",
    "prepare_s",
    "grade_s",
    "llm_calls",
    "tool_calls",
    "first_turn_prompt_tokens",
    "max_prompt_tokens",
    "total_input_tokens",
    "total_output_tokens",
    "tool_wait_s",
    "peak_kv_cache_pct",
    "solo_preemptions",
    "meta_zst_bytes",
    "moe_zst_bytes",
    "error",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def select_sample50_items(roster: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically select 50 isolated stratified tasks covering all 6 families.

    Quotas (50 total, all `uses_shared_tac == False`):
      - bfcl     : 12 (5 multi_turn_short_med + 5 long_context_32k_safe + 2 single_turn_short)
      - hotpotqa : 10 (lats_parallel_tree)
      - tau      :  8 (core_candidate)
      - tac      :  8 (isolated: ds-sql-exercise + finance-invoice-matching + 3 LLM-judged + 3 deterministic)
      - sab      :  6 (core_solvable)
      - swe      :  6 (core_solvable)
    """
    by_key = {(r["benchmark"], r["case_id"]): r for r in roster}
    chosen: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _add(item: dict[str, Any]) -> bool:
        k = (item["benchmark"], item["case_id"])
        if k in seen:
            return False
        seen.add(k)
        chosen.append(item)
        return True

    def _sort_key(it: dict[str, Any]) -> tuple[int, float, str]:
        passed_pref = 0 if (it.get("origin_pass_rate") or 0.0) > 0.0 else 1
        solo_s = float(it.get("origin_solo_s") or 9999.0)
        return (passed_pref, solo_s, str(it["case_id"]))

    def _pick_from(cands: list[dict[str, Any]], quota: int) -> None:
        added = 0
        for it in sorted(cands, key=_sort_key):
            if added >= quota:
                break
            if _add(it):
                added += 1

    # Always anchor on SMOKE7 keys first (all 7 are isolated and cover all 6 families)
    for k in SMOKE7_KEYS:
        if k in by_key:
            _add(by_key[k])

    def _count(fam: str, role: str | None = None) -> int:
        return sum(
            1
            for it in chosen
            if it["benchmark"] == fam and (role is None or it.get("pool_role") == role)
        )

    # 1. BFCL: 12 total (5 multi_turn_short_med, 5 long_context_32k_safe, 2 single_turn_short)
    bfcl_iso = [r for r in roster if r["benchmark"] == "bfcl"]
    for role, target in (
        ("multi_turn_short_med", 5),
        ("long_context_32k_safe", 5),
        ("single_turn_short", 2),
    ):
        need = max(0, target - _count("bfcl", role))
        _pick_from([r for r in bfcl_iso if r.get("pool_role") == role], need)

    # 2. HotpotQA: 10 total
    hp_iso = [r for r in roster if r["benchmark"] == "hotpotqa"]
    _pick_from(hp_iso, max(0, 10 - _count("hotpotqa")))

    # 3. Tau: 8 total
    tau_iso = [r for r in roster if r["benchmark"] == "tau"]
    _pick_from(tau_iso, max(0, 8 - _count("tau")))

    # 4. TAC: 8 isolated total (exercise both deterministic & DeepSeek API text-judged tasks)
    tac_iso = [r for r in roster if r["benchmark"] == "tac" and not r.get("uses_shared_tac")]
    tac_llm_text = [
        r
        for r in tac_iso
        if (r.get("tac_spec") or {}).get("needs_llm_judge")
        and not (r.get("tac_spec") or {}).get("needs_vision_judge")
    ]
    tac_det = [
        r
        for r in tac_iso
        if not (r.get("tac_spec") or {}).get("needs_llm_judge")
        and not (r.get("tac_spec") or {}).get("needs_vision_judge")
    ]
    _pick_from(tac_llm_text, 3)
    _pick_from(tac_det, max(0, 8 - _count("tac")))
    if _count("tac") < 8:
        _pick_from(tac_iso, 8 - _count("tac"))

    # 5. SAB: 6 total
    sab_iso = [r for r in roster if r["benchmark"] == "sab"]
    _pick_from(sab_iso, max(0, 6 - _count("sab")))

    # 6. SWE: 6 total
    swe_iso = [r for r in roster if r["benchmark"] == "swe"]
    _pick_from(swe_iso, max(0, 6 - _count("swe")))

    # Deterministic family-grouped order (fast -> heavy)
    fam_order = {"hotpotqa": 0, "bfcl": 1, "tau": 2, "tac": 3, "sab": 4, "swe": 5}
    chosen.sort(key=lambda r: (fam_order.get(r["benchmark"], 9), float(r.get("origin_solo_s") or 9999.0), r["case_id"]))
    return chosen


def select_phase_items(
    roster: list[dict[str, Any]],
    phase: str,
) -> list[dict[str, Any]]:
    by_key = {(r["benchmark"], r["case_id"]): r for r in roster}
    if phase == "smoke6":
        return [by_key[k] for k in SMOKE6_KEYS if k in by_key]
    if phase == "smoke7":
        return [by_key[k] for k in SMOKE7_KEYS if k in by_key]
    if phase == "sample50":
        return select_sample50_items(roster)

    non_tac = [r for r in roster if r["benchmark"] != "tac"]
    tac_iso = [r for r in roster if r["benchmark"] == "tac" and not r.get("uses_shared_tac")]
    tac_shr = [r for r in roster if r["benchmark"] == "tac" and r.get("uses_shared_tac")]

    if phase == "non_tac":
        return non_tac
    if phase == "tac_isolated":
        return tac_iso
    if phase == "tac_shared":
        return tac_shr
    if phase == "tac_all":
        return tac_iso + tac_shr
    if phase == "all":
        return non_tac + tac_iso + tac_shr
    raise ValueError(f"Unsupported phase: {phase!r}")


def _load_task_record(export_root: Path, slug: str) -> dict[str, Any] | None:
    """Load persisted task metadata written by `package_and_save_task_trajectory` or failure handler."""
    for cand in (
        export_root / "raw_runs" / f"{slug}__pass1.json",
        export_root / "status" / f"{slug}.json",
    ):
        if cand.is_file():
            try:
                doc = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    return doc
            except Exception:
                continue
    return None


def is_slug_completed(export_root: Path, slug: str) -> bool:
    meta_p = export_root / "meta_tokens" / f"{slug}.json.zst"
    moe_p = export_root / "moe_sidecar" / f"{slug}.moe.npy.zst"
    if not (meta_p.is_file() and moe_p.is_file()):
        return False
    st = _load_task_record(export_root, slug)
    return bool(st and st.get("replay_eligible", False))


def _send_solo_ipc_cmd(trace_dir: Path, payload: dict[str, Any], timeout_s: float = 180.0) -> dict[str, Any]:
    ipc_dir = trace_dir / "ipc"
    ipc_dir.mkdir(parents=True, exist_ok=True)
    req_file = ipc_dir / "cmd_req.json"
    ack_file = ipc_dir / "cmd_ack.json"
    cmd_id = f"{time.monotonic_ns()}_{os.getpid()}"
    req = dict(payload, cmd_id=cmd_id)
    if ack_file.exists():
        ack_file.unlink(missing_ok=True)
    tmp_req = ipc_dir / ".cmd_req.tmp"
    tmp_req.write_text(json.dumps(req), encoding="utf-8")
    tmp_req.replace(req_file)

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if ack_file.is_file():
            try:
                ack = json.loads(ack_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                time.sleep(0.03)
                continue
            if ack.get("cmd_id") == cmd_id or not ack.get("ok", True):
                ack_file.unlink(missing_ok=True)
                if not ack.get("ok", False):
                    raise RuntimeError(f"Solo IPC command {payload.get('action')} failed: {ack}")
                return ack
        time.sleep(0.03)
    raise TimeoutError(f"Timed out ({timeout_s}s) waiting for solo IPC ack for {payload}")


def export_profiles_and_summary_csv(
    export_root: Path,
    roster: list[dict[str, Any]],
    *,
    model_id: str,
    engine: str,
) -> tuple[Path, Path]:
    """Export both `solo_profiles_6family_nscc_qwen4.json` and `all_646_solo_64k_summary.csv`."""
    profiles: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for item in roster:
        slug = item["slug"]
        st = _load_task_record(export_root, slug)
        if st is None:
            continue

        meta_p = export_root / "meta_tokens" / f"{slug}.json.zst"
        moe_p = export_root / "moe_sidecar" / f"{slug}.moe.npy.zst"
        meta_bytes = meta_p.stat().st_size if meta_p.is_file() else 0
        moe_bytes = moe_p.stat().st_size if moe_p.is_file() else 0

        eligible = bool(st.get("replay_eligible", False))
        passed = bool(st.get("passed", False))
        solo_s = float(st.get("solo_agent_s") or 0.0)
        tier = str(st.get("tier") or ("S" if (eligible and passed) else ("F_valid" if eligible else "invalid")))

        csv_rows.append(
            {
                "slug": slug,
                "batch_name": item.get("batch_name", ""),
                "benchmark": item["benchmark"],
                "case_id": item["case_id"],
                "pool_role": item.get("pool_role", ""),
                "is_expanded": bool(item.get("is_expanded", False)),
                "uses_shared_tac": bool(item.get("uses_shared_tac", False)),
                "tier": tier,
                "replay_eligible": eligible,
                "online_status": st.get("online_status", "completed" if eligible else "error"),
                "grade_status": st.get("grade_status", "graded" if eligible else "error"),
                "passed": passed,
                "score": st.get("score", ""),
                "solo_agent_s": round(solo_s, 6),
                "wall_online_s": round(float(st.get("wall_online_s") or solo_s), 6),
                "prepare_s": round(float(st.get("prepare_s") or 0.0), 4),
                "grade_s": round(float(st.get("grade_s") or 0.0), 4),
                "llm_calls": int(st.get("llm_calls") or st.get("num_turns") or st.get("num_requests") or 0),
                "tool_calls": int(st.get("tool_calls") or 0),
                "first_turn_prompt_tokens": int(st.get("first_turn_prompt_tokens") or 0),
                "max_prompt_tokens": int(st.get("max_prompt_tokens") or 0),
                "total_input_tokens": int(st.get("total_input_tokens") or 0),
                "total_output_tokens": int(st.get("total_output_tokens") or 0),
                "tool_wait_s": round(float(st.get("tool_wait_s") or 0.0), 6),
                "peak_kv_cache_pct": round(float(st.get("peak_kv_cache_pct") or 0.0), 4),
                "solo_preemptions": int(st.get("solo_preemptions") or 0),
                "meta_zst_bytes": meta_bytes,
                "moe_zst_bytes": moe_bytes,
                "error": st.get("error") or "",
            }
        )

        if not eligible:
            continue

        profiles.append(
            {
                "benchmark": item["benchmark"],
                "task_id": item["case_id"],
                "case_id": item["case_id"],
                "slug": slug,
                "pool_role": item.get("pool_role", ""),
                "in_277_pool": bool(item.get("in_277_pool", False)),
                "in_385_pool": bool(item.get("in_385_pool", False)),
                "in_450_pool": bool(item.get("in_450_pool", False)),
                "uses_shared_tac": bool(item.get("uses_shared_tac", False)),
                "solo_agent_s": round(solo_s, 6),
                "pass_rate": 1.0 if passed else 0.0,
                "passed": passed,
                "score": st.get("score"),
                "num_requests": int(st.get("llm_calls") or st.get("num_turns") or st.get("num_requests") or 0),
                "online_status": st.get("online_status", "completed"),
            }
        )

    out_doc = {
        "schema_version": "solo_profiles_v1_qwen4_nscc",
        "generated_at_utc": utc_now(),
        "model_id": model_id,
        "engine": engine,
        "tp_size": 1,
        "num_profiles": len(profiles),
        "profiles": profiles,
    }
    prof_path = export_root / "solo_profiles_6family_nscc_qwen4.json"
    uniq = f"{socket.gethostname()}.{os.getpid()}"
    tmp_prof = export_root / f".solo_profiles_6family_nscc_qwen4.json.{uniq}.tmp"
    tmp_prof.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_prof.replace(prof_path)

    csv_path = export_root / "all_646_solo_64k_summary.csv"
    tmp_csv = export_root / f".all_646_solo_64k_summary.csv.{uniq}.tmp"
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(SUMMARY_CSV_COLUMNS))
        w.writeheader()
        for row in csv_rows:
            w.writerow(row)
    tmp_csv.replace(csv_path)
    return prof_path, csv_path


def freeze_corpus(export_root: Path) -> Path:
    sums_lines: list[str] = []
    for p in sorted(export_root.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        rel = p.relative_to(export_root).as_posix()
        sums_lines.append(f"{h.hexdigest()}  {rel}")
    sums_path = export_root / "SHA256SUMS"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    subprocess.run(["chmod", "-R", "a-w", str(export_root)], check=True)
    return sums_path


def _start_resident_engine(
    *,
    engine: str,
    sut_dir: Path,
    trace_dir: Path,
    gpu_index: int,
    model_path: Path,
    model_id: str,
    max_model_len: int,
    max_num_seqs: int,
    gpu_mem_util: float | None,
    startup_timeout_s: float,
) -> EngineManager:
    from bench.probes.vllm_runtime import apply_nonintrusive_64k_runtime_patches

    apply_nonintrusive_64k_runtime_patches(max_model_len)
    os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    os.environ["MOE_PROBE_MODE"] = "record_solo"
    os.environ["MOE_TRACE_DIR"] = str(trace_dir)
    os.environ["MOE_MAX_ROWS"] = str(max_model_len)
    trace_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(sut_dir, ignore_errors=True)

    g_info = wait_for_idle_gpu(gpu_index, max_used_mib=1024)
    eff_g0 = int(g_info["gpu_index"])
    base_port = 18500 + eff_g0 * 100

    mgr = EngineManager(
        sut_dir,
        engine=engine,
        gpu_index=eff_g0,
        tp_size=1,
        model_path=model_path,
        model_id=model_id,
        gateway_port=base_port + 10,
        vllm_port=base_port + 20,
        policy_spec="noop",
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_mem_util,
        startup_timeout_s=startup_timeout_s,
    )
    mgr.start_all()
    return mgr


def _grade_with_fallback(plugin: Any, run_tid: str, fam: str, cid: str, wdir: Path) -> tuple[Any, float]:
    """Run Stage 3 offline grading, converting uncaught exceptions into `GradeResult(grade_status='error')`
    so valid Stage 2 online trajectories are still packaged (matching `run_nscc_full_solo.py`)."""
    t_gr0_ns = time.monotonic_ns()
    try:
        gres = grade_with_retry(plugin, run_tid, cid, wdir)
    except Exception as g_exc:
        from bench.contracts import GradeResult

        gres = GradeResult(
            run_task_id=run_tid,
            benchmark=fam,
            case_id=cid,
            grade_status="error",
            score=None,
            passed=False,
            grade_start_ns=t_gr0_ns,
            grade_end_ns=time.monotonic_ns(),
            error=f"{type(g_exc).__name__}: {g_exc}",
        )
    return gres, max(0.0, (time.monotonic_ns() - t_gr0_ns) / SEC_NS)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Collect cold-cache solo 64k trajectories for Qwen4-35B-A3B (vLLM 0.35)")
    ap.add_argument("--engine", default="vllm", choices=["vllm"])
    ap.add_argument("--model-path", type=Path, default=DEFAULT_QWEN4_MODEL_PATH)
    ap.add_argument("--model-id", default=DEFAULT_QWEN4_MODEL_ID)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument("--startup-timeout-s", type=float, default=1200.0)
    ap.add_argument(
        "--phase",
        default="sample50",
        choices=["smoke6", "smoke7", "sample50", "non_tac", "tac_isolated", "tac_shared", "tac_all", "all"],
    )
    ap.add_argument("--families", default=None, help="Optional comma-separated family filter (e.g. bfcl,hotpotqa,tau)")
    ap.add_argument("--slugs", default=None, help="Optional comma-separated slug filter (e.g. sab__44,tac__sde-create-new-characters)")
    ap.add_argument("--shard-index", type=int, default=0, help="0-based shard index for parallel multi-node collection")
    ap.add_argument("--num-shards", type=int, default=1, help="Total number of parallel shards")
    ap.add_argument("--export-root", type=Path, default=DEFAULT_EXPORT_ROOT)
    ap.add_argument("--shm-work-dir", type=Path, default=DEFAULT_SHM_WORK_DIR)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--max-restarts", type=int, default=5)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--export-only", action="store_true", help="Aggregate existing status files into JSON+CSV without running GPU")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--force-freeze", action="store_true", help="Allow --freeze even when fewer than len(roster) tasks are completed")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ["BENCH_MODEL_ID"] = str(args.model_id)
    if os.environ.get("TAC_JUDGE_PROVIDER") == "local_qwen":
        os.environ.pop("TAC_JUDGE_PROVIDER", None)

    profile = resolve_model_profile(args.model_path)
    profile.validate_engine(args.engine)

    roster, _ = build_roster_646()
    phase_items = select_phase_items(roster, args.phase)

    if args.families:
        allowed_fams = {x.strip().lower() for x in args.families.split(",") if x.strip()}
        phase_items = [it for it in phase_items if it["benchmark"].lower() in allowed_fams]

    if args.slugs:
        allowed_slugs = {x.strip() for x in args.slugs.split(",") if x.strip()}
        phase_items = [it for it in phase_items if it["slug"] in allowed_slugs]

    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"Invalid shard-index={args.shard_index} / num-shards={args.num_shards}")
    if args.num_shards > 1:
        phase_items = [it for i, it in enumerate(phase_items) if i % args.num_shards == args.shard_index]

    from bench.plugins._tac_judge import resolve_judge_config

    judge_cfg = resolve_judge_config(needs_llm_judge=True)
    judge_summary = {"base_url": judge_cfg.get("base_url"), "model": judge_cfg.get("model"), "has_api_key": bool(judge_cfg.get("api_key") and judge_cfg.get("api_key") != "EMPTY")}

    if args.export_only:
        args.export_root.mkdir(parents=True, exist_ok=True)
        prof_path, csv_path = export_profiles_and_summary_csv(
            args.export_root, roster, model_id=args.model_id, engine=args.engine
        )
        print(json.dumps({"export_only": True, "profiles_json": str(prof_path), "summary_csv": str(csv_path)}, indent=2), flush=True)
        if args.freeze:
            done_all = sum(1 for it in roster if is_slug_completed(args.export_root, it["slug"]))
            if done_all != len(roster) and not args.force_freeze:
                raise RuntimeError(
                    f"Refusing to freeze {args.export_root}: only {done_all}/{len(roster)} tasks are replay_eligible! "
                    "Pass --force-freeze to override."
                )
            sums = freeze_corpus(args.export_root)
            print(f"[collect_qwen4_solo] Froze corpus -> {sums}", flush=True)
        return 0

    already_done = [it for it in phase_items if is_slug_completed(args.export_root, it["slug"])]
    pending: list[dict[str, Any]] = []
    skipped_failed = 0
    for it in phase_items:
        if is_slug_completed(args.export_root, it["slug"]):
            continue
        if _load_task_record(args.export_root, it["slug"]) is not None and not args.retry_failed:
            skipped_failed += 1
            continue
        pending.append(it)
    if args.max_tasks > 0:
        pending = pending[: args.max_tasks]

    plan_summary = {
        "started_at_utc": utc_now(),
        "engine": args.engine,
        "model_id": args.model_id,
        "model_path": str(args.model_path),
        "model_profile": profile.to_dict(),
        "judge": judge_summary,
        "gpu": args.gpu,
        "phase": args.phase,
        "shard": f"{args.shard_index}/{args.num_shards}",
        "phase_total": len(phase_items),
        "already_completed": len(already_done),
        "skipped_previous_failures": skipped_failed,
        "pending_to_run": len(pending),
        "export_root": str(args.export_root),
        "shm_work_dir": str(args.shm_work_dir),
    }
    print(json.dumps(plan_summary, indent=2, ensure_ascii=False), flush=True)

    if args.dry_run:
        return 0

    from bench.plugins import get_plugin

    for sub in ("meta_tokens", "moe_sidecar", "raw_runs", "status"):
        (args.export_root / sub).mkdir(parents=True, exist_ok=True)
    args.shm_work_dir.mkdir(parents=True, exist_ok=True)

    if pending:
        rec_root = args.shm_work_dir / f"rec_{args.engine}_{args.phase}_s{args.shard_index}"
        trace_dir = rec_root / "probe_trace"
        sut_dir = rec_root / "sut"
        restarts = 0
        mgr: EngineManager | None = None

        def _ensure_engine() -> EngineManager:
            nonlocal mgr
            if mgr is None:
                mgr = _start_resident_engine(
                    engine=args.engine,
                    sut_dir=sut_dir,
                    trace_dir=trace_dir,
                    gpu_index=args.gpu,
                    model_path=args.model_path,
                    model_id=args.model_id,
                    max_model_len=args.max_model_len,
                    max_num_seqs=args.max_num_seqs,
                    gpu_mem_util=args.gpu_memory_utilization,
                    startup_timeout_s=args.startup_timeout_s,
                )
            return mgr

        def _teardown_engine() -> None:
            nonlocal mgr
            if mgr is not None:
                try:
                    _send_solo_ipc_cmd(trace_dir, {"action": "stop_watcher"}, timeout_s=5.0)
                except Exception:
                    pass
                try:
                    mgr.stop_all()
                finally:
                    mgr = None
                    os.environ["MOE_PROBE_MODE"] = "off"

        idx = 0
        try:
            while idx < len(pending):
                item = pending[idx]
                fam = item["benchmark"]
                cid = item["case_id"]
                slug = item["slug"]
                run_tid = f"q4rec_s{args.shard_index}_{idx + 1:04d}"
                wdir = rec_root / "workspaces" / slug
                flush_dir = rec_root / "flushed" / slug
                shutil.rmtree(wdir, ignore_errors=True)
                shutil.rmtree(flush_dir, ignore_errors=True)

                print(
                    f"[{utc_now()}] ({idx + 1}/{len(pending)}) START {slug} "
                    f"(batch={item['batch_name']} shared_tac={item['uses_shared_tac']})",
                    flush=True,
                )
                plugin = None
                try:
                    active_mgr = _ensure_engine()
                    gw_path = sut_dir / FILE_GATEWAY_REQUESTS_JSONL
                    http_path = sut_dir / FILE_VLLM_HTTP_JSONL
                    worker_path = sut_dir / FILE_VLLM_WORKER_JSONL
                    turns_path = trace_dir / "http_turns.jsonl"

                    plugin = get_plugin(fam)
                    t_prep0 = time.monotonic()
                    plugin.prepare(cid, wdir)
                    prep_s = time.monotonic() - t_prep0

                    active_mgr.reset_prefix_cache(timeout_s=30.0)
                    _send_solo_ipc_cmd(trace_dir, {"action": "start_task"}, timeout_s=30.0)

                    gw_off = gw_path.stat().st_size if gw_path.is_file() else 0
                    http_off = http_path.stat().st_size if http_path.is_file() else 0
                    worker_off = worker_path.stat().st_size if worker_path.is_file() else 0
                    turns_off = turns_path.stat().st_size if turns_path.is_file() else 0

                    t0 = time.monotonic_ns()
                    http_post_json(
                        f"{active_mgr.gateway_url}/v1/tasks/start",
                        TaskStartPayload(run_task_id=run_tid, priority="normal", submitted_ns=t0).to_dict(),
                        timeout_s=20.0,
                    )
                    timeout_s = float(FAMILY_TIMEOUT_S.get(fam, 900.0))
                    ores = plugin.run_online(run_tid, cid, "normal", wdir, active_mgr.gateway_url, timeout_s=timeout_s)
                    t1 = time.monotonic_ns()
                    http_post_json(
                        f"{active_mgr.gateway_url}{ROUTE_TASK_END}",
                        TaskEndPayload(run_task_id=run_tid, finished_ns=t1, status=ores.status).to_dict(),
                        timeout_s=20.0,
                    )

                    flush_ack = _send_solo_ipc_cmd(
                        trace_dir,
                        {"action": "flush_task", "out_dir": str(flush_dir)},
                        timeout_s=180.0,
                    )
                    gres, grade_s = _grade_with_fallback(plugin, run_tid, fam, cid, wdir)
                    plugin.cleanup(cid, wdir)

                    gw_raw, _ = read_jsonl_slice(gw_path, gw_off)
                    gw_slice = [r for r in gw_raw if isinstance(r, dict) and r.get("run_task_id") == run_tid]
                    worker_slice, _ = (
                        read_jsonl_slice(worker_path, worker_off) if worker_path.is_file() else ([], 0)
                    )
                    if turns_path.is_file():
                        turns_slice, _ = read_jsonl_slice(turns_path, turns_off)
                    else:
                        turns_slice = []
                    if not turns_slice and http_path.is_file():
                        turns_slice, _ = read_jsonl_slice(http_path, http_off)
                        for idx_h, hrec in enumerate(turns_slice, start=1):
                            hrec.setdefault("order", idx_h)

                    def _extract_tok(rec: dict[str, Any], primary: str, alt: str) -> int:
                        val = rec.get(primary)
                        if val is None and isinstance(rec.get("usage"), dict):
                            val = rec["usage"].get(primary)
                        if val is None:
                            val = rec.get(alt)
                        return int(val or 0)

                    solo_s = max(1e-6, (ores.agent_end_ns - ores.agent_start_ns) / SEC_NS) if ores.agent_end_ns > ores.agent_start_ns else max(1e-6, (t1 - t0) / SEC_NS)
                    wall_online_s = max(1e-6, (t1 - t0) / SEC_NS)
                    gw_200 = [r for r in gw_slice if int(r.get("http_status") or r.get("status_code") or 0) == 200]
                    prompt_toks = [_extract_tok(r, "prompt_tokens", "input_tokens") for r in gw_200]
                    comp_toks = [_extract_tok(r, "completion_tokens", "output_tokens") for r in gw_200]
                    if not any(prompt_toks) and ores.requests:
                        prompt_toks = [int(req.input_tokens or 0) for req in ores.requests]
                        comp_toks = [int(req.output_tokens or 0) for req in ores.requests]
                    tool_wait_s = sum(
                        max(0.0, ((t.end_ns or t.start_ns) - t.start_ns) / SEC_NS) for t in ores.tools
                    )

                    ores_d = ores.to_dict()
                    trace_audit = audit_single_task_traces(
                        run_tid,
                        ores_d,
                        gw_slice,
                        turns_slice,
                        worker_slice,
                    )
                    summary_rec = {
                        "benchmark": fam,
                        "case_id": cid,
                        "model_id": args.model_id,
                        "engine": args.engine,
                        "tp_size": 1,
                        "online_status": ores.status,
                        "grade_status": gres.grade_status,
                        "status": ores.status,
                        "passed": bool(gres.passed),
                        "score": gres.score,
                        "solo_agent_s": round(solo_s, 6),
                        "wall_online_s": round(wall_online_s, 6),
                        "prepare_s": round(prep_s, 4),
                        "grade_s": round(grade_s, 4),
                        "num_requests": len(gw_200) or len(ores.requests),
                        "llm_calls": len(gw_200) or len(ores.requests),
                        "tool_calls": len(ores.tools),
                        "first_turn_prompt_tokens": prompt_toks[0] if prompt_toks else 0,
                        "max_prompt_tokens": max(prompt_toks) if prompt_toks else 0,
                        "total_input_tokens": sum(prompt_toks),
                        "total_output_tokens": sum(comp_toks),
                        "tool_wait_s": round(tool_wait_s, 6),
                        "trace_audit": trace_audit,
                        "audit_passed": bool(trace_audit["audit_passed"]),
                        "flushed_tokens": flush_ack.get("flushed_tokens"),
                        "error": ores.error or gres.error,
                    }
                    pkg_info = package_and_save_task_trajectory(
                        slug=slug,
                        roster_item=item,
                        ores_dict=ores_d,
                        gres_dict=gres.to_dict(),
                        summary_rec=summary_rec,
                        gw_slice=gw_slice,
                        http_turns_slice=turns_slice,
                        worker_dump_dir=flush_dir,
                        export_root=args.export_root,
                        model_profile=profile,
                    )
                    # Remove any stale failure marker under status/ once raw_runs/__pass1.json is packaged
                    st_p = args.export_root / "status" / f"{slug}.json"
                    if st_p.is_file() and (args.export_root / "raw_runs" / f"{slug}__pass1.json").is_file():
                        st_p.unlink(missing_ok=True)
                    elif st_p.is_file():
                        st_doc = json.loads(st_p.read_text(encoding="utf-8"))
                        for k in (
                            "grade_status", "score", "wall_online_s", "prepare_s", "grade_s",
                            "llm_calls", "tool_calls", "first_turn_prompt_tokens", "max_prompt_tokens",
                            "total_input_tokens", "total_output_tokens", "tool_wait_s",
                        ):
                            if st_doc.get(k) in (None, 0, ""):
                                st_doc[k] = summary_rec[k]
                        st_p.write_text(json.dumps(st_doc, indent=2, ensure_ascii=False), encoding="utf-8")

                    print(
                        f"[{utc_now()}] DONE {slug}: eligible={pkg_info.get('replay_eligible')} "
                        f"tier={pkg_info.get('tier')} passed={gres.passed} score={gres.score} "
                        f"solo_s={solo_s:.2f}s flushed_tok={flush_ack.get('flushed_tokens')}",
                        flush=True,
                    )
                    idx += 1
                except Exception as exc:
                    err_tb = traceback.format_exc()
                    print(f"[{utc_now()}] ERROR on {slug}: {exc}\n{err_tb}", flush=True)
                    if plugin is not None:
                        try:
                            plugin.cleanup(cid, wdir)
                        except Exception:
                            pass
                    engine_dead = (
                        mgr is not None
                        and getattr(mgr, "vllm_proc", None) is not None
                        and mgr.vllm_proc.poll() is not None
                    )
                    if engine_dead or isinstance(exc, TimeoutError):
                        restarts += 1
                        print(
                            f"[{utc_now()}] Restarting resident engine (restart {restarts}/{args.max_restarts})...",
                            flush=True,
                        )
                        _teardown_engine()
                        if restarts <= args.max_restarts:
                            continue
                    fail_status = {
                        "slug": slug,
                        "benchmark": fam,
                        "case_id": cid,
                        "replay_eligible": False,
                        "online_status": "error",
                        "grade_status": "error",
                        "passed": False,
                        "error": str(exc),
                        "failed_at_utc": utc_now(),
                    }
                    (args.export_root / "status" / f"{slug}.json").write_text(
                        json.dumps(fail_status, indent=2), encoding="utf-8"
                    )
                    idx += 1
                finally:
                    shutil.rmtree(flush_dir, ignore_errors=True)
                    shutil.rmtree(wdir, ignore_errors=True)
        finally:
            _teardown_engine()
            if args.phase in ("tac_isolated", "tac_shared", "tac_all", "all"):
                try:
                    from bench.plugins.tac_plugin import stop_tac_shared_services

                    stop_tac_shared_services()
                except Exception:
                    pass
            shutil.rmtree(rec_root, ignore_errors=True)

    if args.num_shards == 1:
        prof_path, csv_path = export_profiles_and_summary_csv(
            args.export_root, roster, model_id=args.model_id, engine=args.engine
        )
        print(f"[collect_qwen4_solo] Exported profiles -> {prof_path} & summary -> {csv_path}", flush=True)

    if args.freeze:
        done_all = sum(1 for it in roster if is_slug_completed(args.export_root, it["slug"]))
        if done_all != len(roster) and not args.force_freeze:
            raise RuntimeError(
                f"Refusing to freeze {args.export_root}: only {done_all}/{len(roster)} tasks are replay_eligible! "
                "Pass --force-freeze to override."
            )
        sums_path = freeze_corpus(args.export_root)
        print(f"[collect_qwen4_solo] Froze corpus -> {sums_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
