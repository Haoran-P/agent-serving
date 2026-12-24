#!/usr/bin/env python3
"""Resumable two-phase 646-task 64k cold-cache solo trajectory collector for DeepSeek-V4.1-Flash (8x H100).

Design highlights:
  - Uses a single resident TP=8 engine (default: vLLM 0.34.0 in `MOE_PROBE_MODE=record_solo`)
    with `POST /reset_prefix_cache` + IPC `start_task`/`flush_task` between tasks so the
    475 GiB DeepSeek-V4.1-Flash checkpoint is loaded ONCE per phase instead of per task.
  - Supports two-phase H100 collection:
      * `smoke7`      : 7-task 6-family canary (incl. `tac/finance-invoice-matching` >32k)
      * `non_tac`     : 493 non-TAC tasks (safe with `SKIP_TAC_SEEDS=1`)
      * `tac_isolated`: 88 isolated TAC tasks
      * `tac_shared`  : 65 shared TAC tasks (plane/gitlab grouped)
      * `tac_all`     : 153 TAC tasks (`tac_isolated` + `tac_shared`)
      * `all`         : full 646-task roster (`non_tac` -> `tac_isolated` -> `tac_shared`)
  - Packages each task directly into `solo_traj_v2_64k` (`uint16` L=40, K=6, E=384) via
    `bench.replay.trajectory_loader.package_and_save_task_trajectory`, cleans `/dev/shm`
    per-task scratch immediately, supports crash-safe resume + automatic engine restart,
    exports `solo_profiles_6family_h100_dsv41.json`, and optionally writes `SHA256SUMS` +
    `chmod -R a-w` freeze when all 646 tasks succeed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any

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
from bench.harness.engine_manager import (
    EngineManager,
    parse_gpu_list,
    wait_for_idle_gpu,
    wait_for_idle_gpus,
)
from scripts.run_nscc_full_solo import grade_with_retry, http_post_json, read_jsonl_slice

SEC_NS = 1_000_000_000
from bench.model_profile import (
    DEFAULT_DSV41_MODEL_ID,
    DEFAULT_DSV41_MODEL_PATH,
    resolve_model_profile,
)
from bench.plugins import get_plugin
from bench.replay.roster_646 import SMOKE7_KEYS, build_roster_646, task_slug
from bench.replay.trajectory_loader import audit_single_task_traces, package_and_save_task_trajectory

DEFAULT_EXPORT_ROOT = Path(
    "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/trajectories_v034_dsv41_64k"
)
DEFAULT_SHM_WORK_DIR = Path("/dev/shm/dsv41_646_solo")

FAMILY_TIMEOUT_S: dict[str, float] = {
    "bfcl": 600.0,
    "tau": 600.0,
    "hotpotqa": 600.0,
    "sab": 900.0,
    "swe": 1200.0,
    "tac": 1200.0,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def select_phase_items(
    roster: list[dict[str, Any]],
    phase: str,
) -> list[dict[str, Any]]:
    """Select deterministic ordered tasks for the requested collection phase."""
    by_key = {(r["benchmark"], r["case_id"]): r for r in roster}
    if phase == "smoke7":
        return [by_key[k] for k in SMOKE7_KEYS if k in by_key]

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
    """Return True if slug already has valid replay-eligible meta_tokens, moe_sidecar, and record."""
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


def export_solo_profiles(
    export_root: Path,
    roster: list[dict[str, Any]],
    *,
    model_id: str,
    engine: str,
    tp_size: int,
) -> Path:
    """Aggregate completed per-task status files into `solo_profiles_6family_h100_dsv41.json`."""
    profiles: list[dict[str, Any]] = []
    for item in roster:
        slug = item["slug"]
        st = _load_task_record(export_root, slug)
        if st is None or not st.get("replay_eligible"):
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
                "solo_agent_s": float(st.get("solo_agent_s", 0.0)),
                "pass_rate": 1.0 if st.get("passed") else 0.0,
                "passed": bool(st.get("passed", False)),
                "score": st.get("score"),
                "num_requests": int(st.get("num_requests") or st.get("num_turns") or 0),
                "online_status": st.get("online_status", "completed"),
            }
        )

    out_doc = {
        "schema_version": "solo_profiles_v2_dsv41_h100",
        "generated_at_utc": utc_now(),
        "model_id": model_id,
        "engine": engine,
        "tp_size": tp_size,
        "num_profiles": len(profiles),
        "profiles": profiles,
    }
    out_path = export_root / "solo_profiles_6family_h100_dsv41.json"
    tmp_path = export_root / ".solo_profiles_6family_h100_dsv41.json.tmp"
    tmp_path.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)
    return out_path


def freeze_corpus(export_root: Path) -> Path:
    """Generate `SHA256SUMS` and enforce `chmod -R a-w` on the completed trajectory corpus."""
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
    gpu_indices: list[int],
    tp_size: int,
    engram_offload: str,
    model_path: Path,
    model_id: str,
    max_model_len: int,
    startup_timeout_s: float,
    gpu_mem_util: float,
) -> EngineManager:
    if engine == "vllm":
        from bench.probes.vllm_runtime import apply_nonintrusive_64k_runtime_patches

        apply_nonintrusive_64k_runtime_patches(max_model_len)
        os.environ["VLLM_SERVER_DEV_MODE"] = "1"

    os.environ["MOE_PROBE_MODE"] = "record_solo"
    os.environ["MOE_TRACE_DIR"] = str(trace_dir)
    os.environ["MOE_MAX_ROWS"] = str(max_model_len)
    trace_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(sut_dir, ignore_errors=True)

    if tp_size > 1:
        g_infos = wait_for_idle_gpus(gpu_indices, count=tp_size, max_used_mib=1024)
        eff_g_indices = [int(g["gpu_index"]) for g in g_infos]
        eff_g0 = eff_g_indices[0]
    else:
        g_info = wait_for_idle_gpu(gpu_indices[0], max_used_mib=1024)
        eff_g0 = int(g_info["gpu_index"])
        eff_g_indices = [eff_g0]

    base_port = 18300 + int(eff_g0) * 100
    mgr = EngineManager(
        sut_dir,
        engine=engine,
        gpu_index=eff_g0,
        gpu_indices=eff_g_indices,
        tp_size=tp_size,
        engram_offload=engram_offload,
        model_path=model_path,
        model_id=model_id,
        gateway_port=base_port + 10,
        vllm_port=base_port + 20,
        policy_spec="noop",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        startup_timeout_s=startup_timeout_s,
    )
    mgr.start_all()
    return mgr


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Collect 646-task 64k cold-cache trajectories for DeepSeek-V4.1-Flash")
    ap.add_argument("--engine", default="vllm", choices=["vllm", "sglang", "trtllm"])
    ap.add_argument("--model-path", type=Path, default=DEFAULT_DSV41_MODEL_PATH)
    ap.add_argument("--model-id", default=DEFAULT_DSV41_MODEL_ID)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Comma-separated GPU indices for TP worker pool")
    ap.add_argument("--tp-size", type=int, default=8)
    ap.add_argument(
        "--engram-in-hbm",
        action="store_true",
        help="Pin Engram tables in GPU HBM instead of default CPU offload (not recommended on 8x80GB)",
    )
    ap.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--startup-timeout-s", type=float, default=1800.0)
    ap.add_argument(
        "--phase",
        default="all",
        choices=["smoke7", "non_tac", "tac_isolated", "tac_shared", "tac_all", "all"],
    )
    ap.add_argument("--export-root", type=Path, default=DEFAULT_EXPORT_ROOT)
    ap.add_argument("--shm-work-dir", type=Path, default=DEFAULT_SHM_WORK_DIR)
    ap.add_argument("--max-tasks", type=int, default=0, help="Optional cap on tasks to run in this invocation")
    ap.add_argument("--max-restarts", type=int, default=5, help="Max resident engine crash restarts")
    ap.add_argument("--retry-failed", action="store_true", help="Retry tasks whose previous status was non-eligible")
    ap.add_argument("--no-export-profiles", action="store_true")
    ap.add_argument("--freeze", action="store_true", help="Write SHA256SUMS and chmod -R a-w when all 646 complete")
    ap.add_argument("--dry-run", action="store_true", help="Print plan & resume statistics without touching GPUs")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    gpu_indices = parse_gpu_list(args.gpus)
    if len(gpu_indices) < args.tp_size:
        raise ValueError(f"--gpus {args.gpus!r} has fewer GPUs than --tp-size {args.tp_size}")
    engram_offload = "hbm" if args.engram_in_hbm else "cpu"

    profile = resolve_model_profile(args.model_path)
    profile.validate_engine(args.engine)

    roster, _ = build_roster_646()
    phase_items = select_phase_items(roster, args.phase)

    already_done = [it for it in phase_items if is_slug_completed(args.export_root, it["slug"])]
    pending = [it for it in phase_items if not is_slug_completed(args.export_root, it["slug"])]
    if not args.retry_failed:
        filtered_pending: list[dict[str, Any]] = []
        skipped_failed = 0
        for it in pending:
            if _load_task_record(args.export_root, it["slug"]) is not None:
                skipped_failed += 1
                continue
            filtered_pending.append(it)
        pending = filtered_pending
    else:
        skipped_failed = 0

    if args.max_tasks > 0:
        pending = pending[: args.max_tasks]

    plan_summary = {
        "utc": utc_now(),
        "engine": args.engine,
        "model_path": str(args.model_path),
        "model_profile": profile.to_dict(),
        "gpu_indices": gpu_indices,
        "tp_size": args.tp_size,
        "engram_offload": engram_offload,
        "max_model_len": args.max_model_len,
        "phase": args.phase,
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

    for sub in ("meta_tokens", "moe_sidecar", "raw_runs", "status"):
        (args.export_root / sub).mkdir(parents=True, exist_ok=True)
    args.shm_work_dir.mkdir(parents=True, exist_ok=True)

    if not pending:
        print("[collect_dsv41_646_solo] Nothing pending to run.", flush=True)
    else:
        rec_root = args.shm_work_dir / f"rec_{args.engine}_{args.phase}"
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
                    gpu_indices=gpu_indices,
                    tp_size=args.tp_size,
                    engram_offload=engram_offload,
                    model_path=args.model_path,
                    model_id=args.model_id,
                    max_model_len=args.max_model_len,
                    startup_timeout_s=args.startup_timeout_s,
                    gpu_mem_util=args.gpu_memory_utilization,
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
                run_tid = f"dsv41_{idx + 1:04d}"
                wdir = rec_root / "workspaces" / slug
                flush_dir = rec_root / "flushed" / slug
                shutil.rmtree(wdir, ignore_errors=True)
                shutil.rmtree(flush_dir, ignore_errors=True)

                print(
                    f"[{utc_now()}] ({idx + 1}/{len(pending)}) START {slug} "
                    f"(batch={item['batch_name']} shared_tac={item['uses_shared_tac']})",
                    flush=True,
                )
                try:
                    active_mgr = _ensure_engine()
                    gw_path = sut_dir / FILE_GATEWAY_REQUESTS_JSONL
                    http_path = sut_dir / FILE_VLLM_HTTP_JSONL
                    worker_path = sut_dir / FILE_VLLM_WORKER_JSONL
                    turns_path = trace_dir / "http_turns.jsonl"

                    plugin = get_plugin(fam)
                    plugin.prepare(cid, wdir)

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
                    gres = grade_with_retry(plugin, run_tid, cid, wdir)
                    plugin.cleanup(cid, wdir)

                    gw_raw, _ = read_jsonl_slice(gw_path, gw_off)
                    gw_slice = [r for r in gw_raw if isinstance(r, dict) and r.get("run_task_id") == run_tid]
                    worker_slice, _ = (
                        read_jsonl_slice(worker_path, worker_off) if worker_path.is_file() else ([], 0)
                    )
                    turns_slice, _ = read_jsonl_slice(turns_path, turns_off) if turns_path.is_file() else ([], 0)
                    if not turns_slice and http_path.is_file():
                        turns_slice, _ = read_jsonl_slice(http_path, http_off)
                        for idx_h, hrec in enumerate(turns_slice, start=1):
                            hrec.setdefault("order", idx_h)

                    ores_d = ores.to_dict()
                    trace_audit = audit_single_task_traces(
                        run_tid,
                        ores_d,
                        gw_slice,
                        turns_slice,
                        worker_slice,
                    )
                    solo_s = max(1e-6, (ores.agent_end_ns - ores.agent_start_ns) / SEC_NS)
                    summary_rec = {
                        "benchmark": fam,
                        "case_id": cid,
                        "model_id": args.model_id,
                        "engine": args.engine,
                        "tp_size": args.tp_size,
                        "online_status": ores.status,
                        "status": ores.status,
                        "passed": bool(gres.passed),
                        "score": gres.score,
                        "solo_agent_s": round(solo_s, 6),
                        "num_requests": len(ores.requests),
                        "trace_audit": trace_audit,
                        "audit_passed": bool(trace_audit["audit_passed"]),
                        "flushed_tokens": flush_ack.get("flushed_tokens"),
                        "error": ores.error,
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
                    print(
                        f"[{utc_now()}] DONE {slug}: eligible={pkg_info.get('replay_eligible')} "
                        f"passed={gres.passed} solo_s={solo_s:.2f}s "
                        f"flushed_tok={flush_ack.get('flushed_tokens')}",
                        flush=True,
                    )
                    idx += 1
                except Exception as exc:
                    err_tb = traceback.format_exc()
                    print(f"[{utc_now()}] ERROR on {slug}: {exc}\n{err_tb}", flush=True)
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
                    # Persist failure status and move to next task
                    fail_status = {
                        "slug": slug,
                        "benchmark": fam,
                        "case_id": cid,
                        "replay_eligible": False,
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
                    from bench.plugins.tac_plugin import stop_tac_judge_server, stop_tac_shared_services

                    stop_tac_shared_services()
                    stop_tac_judge_server()
                except Exception:
                    pass
            shutil.rmtree(rec_root, ignore_errors=True)

    if not args.no_export_profiles:
        prof_path = export_solo_profiles(
            args.export_root,
            roster,
            model_id=args.model_id,
            engine=args.engine,
            tp_size=args.tp_size,
        )
        print(f"[collect_dsv41_646_solo] Exported solo profiles -> {prof_path}", flush=True)

    if args.freeze:
        done_all = sum(1 for it in roster if is_slug_completed(args.export_root, it["slug"]))
        if done_all != len(roster):
            raise RuntimeError(
                f"Refusing to freeze {args.export_root}: only {done_all}/{len(roster)} tasks are replay_eligible!"
            )
        sums_path = freeze_corpus(args.export_root)
        print(f"[collect_dsv41_646_solo] Froze 646-task corpus -> {sums_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
