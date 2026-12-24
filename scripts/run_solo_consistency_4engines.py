#!/usr/bin/env python3
"""Dual-track 4-engine Solo consistency runner (`record_solo` + `replay_non_moe` + `replay_moe`).

Runs the exact same frozen task roster across `vllm`, `sglang`, `lmdeploy`, or `trtllm`:
  Track 1 (`record_solo`): Live online Solo execution with cold KV cache per task, recording
                           native `.json.zst` (turns + prompt/output tokens) and 40-layer `.moe.npy.zst`.
  Track 2 (`replay_non_moe`): Frozen vLLM 0.34.0 trajectory replay (token-exact, engine native MoE routing).
  Track 3 (`replay_moe`):     Frozen vLLM 0.34.0 trajectory replay (token-exact + 40-layer Top-8 MoE injection).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import time
import traceback
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bench.contracts import (
    DEFAULT_MAX_MODEL_LEN,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_VLLM_HTTP_JSONL,
    FILE_VLLM_WORKER_JSONL,
    ROUTE_TASK_END,
    ROUTE_TASK_START,
    SUPPORTED_ENGINES,
    TaskEndPayload,
    TaskStartPayload,
    atomic_write_json,
)

SEC_NS = 1_000_000_000
from bench.harness.engine_manager import EngineManager, wait_for_idle_gpu
from bench.plugins import get_plugin
from bench.replay.trajectory_loader import (
    audit_single_task_traces,
    package_and_save_task_trajectory,
    unpack_trajectories_to_replay_bundle,
)
from run_multi_engine_gate import _replay_one_task_dag, _send_solo_ipc_cmd
from run_nscc_full_solo import (
    FAMILY_TIMEOUT_S,
    grade_with_retry,
    http_post_json,
    read_jsonl_slice,
    utc_now,
)


def _extract_gw_latency_stats(gw_slice: list[dict[str, Any]]) -> dict[str, Any]:
    ttfts: list[float] = []
    itls: list[float] = []
    prompt_toks = 0
    comp_toks = 0
    http_200 = 0
    for rec in gw_slice:
        if int(rec.get("http_status") or 0) == 200:
            http_200 += 1
        in_tok = int(rec.get("input_tokens") or rec.get("prompt_tokens") or 0)
        out_tok = int(rec.get("output_tokens") or rec.get("completion_tokens") or 0)
        prompt_toks += in_tok
        comp_toks += out_tok
        # Gateway records timestamps in ns or ms depending on field
        ttft_ms = rec.get("ttft_ms")
        if ttft_ms is None:
            t_req = rec.get("request_start_ns") or rec.get("t_start_ns")
            t_ft = rec.get("first_token_ns") or rec.get("t_first_token_ns")
            if t_req and t_ft and int(t_ft) >= int(t_req):
                ttft_ms = (int(t_ft) - int(t_req)) / 1e6
        if ttft_ms is not None and float(ttft_ms) >= 0:
            ttfts.append(float(ttft_ms))

        itl_ms = rec.get("itl_ms")
        if itl_ms is None and out_tok > 1:
            t_ft = rec.get("first_token_ns") or rec.get("t_first_token_ns")
            t_end = rec.get("request_end_ns") or rec.get("t_end_ns")
            if t_ft and t_end and int(t_end) >= int(t_ft):
                itl_ms = ((int(t_end) - int(t_ft)) / 1e6) / (out_tok - 1)
        if itl_ms is not None and float(itl_ms) >= 0:
            itls.append(float(itl_ms))

    return {
        "gw_requests": len(gw_slice),
        "gw_http200": http_200,
        "gw_prompt_tokens": prompt_toks,
        "gw_completion_tokens": comp_toks,
        "mean_ttft_ms": round(statistics.fmean(ttfts), 3) if ttfts else None,
        "p50_ttft_ms": round(statistics.median(ttfts), 3) if ttfts else None,
        "mean_itl_ms": round(statistics.fmean(itls), 3) if itls else None,
        "p50_itl_ms": round(statistics.median(itls), 3) if itls else None,
    }


def _apply_vllm_patches_if_needed(engine: str, max_model_len: int) -> None:
    if engine == "vllm":
        from bench.probes.vllm_runtime import apply_nonintrusive_64k_runtime_patches

        apply_nonintrusive_64k_runtime_patches(max_model_len)
        os.environ["VLLM_SERVER_DEV_MODE"] = "1"


def _build_engine_manager(
    *,
    engine: str,
    run_dir: Path,
    gpu_index: int,
    max_model_len: int,
) -> EngineManager:
    base_port = 18200 + int(gpu_index) * 100
    return EngineManager(
        run_dir,
        engine=engine,
        gpu_index=int(gpu_index),
        gateway_port=base_port + 10,
        vllm_port=base_port + 20,
        policy_spec="noop",
        max_model_len=max_model_len,
    )


def run_track_record_solo(
    *,
    engine: str,
    tasks: list[dict[str, Any]],
    gpu_index: int,
    out_root: Path,
    shm_root: Path,
    max_model_len: int,
) -> dict[str, Any]:
    eng_out = out_root / engine
    export_root = eng_out / "record_solo"
    live_sum_dir = export_root / "live_summary"
    for sub in ("meta_tokens", "moe_sidecar", "raw_runs", "status", "live_summary"):
        (export_root / sub).mkdir(parents=True, exist_ok=True)

    # Check how many tasks still need execution
    pending: list[tuple[int, dict[str, Any]]] = []
    for idx, item in enumerate(tasks, start=1):
        slug = item["slug"]
        sum_f = live_sum_dir / f"{slug}.json"
        meta_f = export_root / "meta_tokens" / f"{slug}.json.zst"
        moe_f = export_root / "moe_sidecar" / f"{slug}.moe.npy.zst"
        if sum_f.is_file() and meta_f.is_file() and moe_f.is_file():
            try:
                prev = json.loads(sum_f.read_text(encoding="utf-8"))
                if prev.get("online_status") not in (None, "infra_crash"):
                    continue
            except Exception:
                pass
        pending.append((idx, item))

    print(
        f"[{engine}][record_solo] Total={len(tasks)}, already_done={len(tasks) - len(pending)}, pending={len(pending)}",
        flush=True,
    )

    if pending:
        _apply_vllm_patches_if_needed(engine, max_model_len)
        rec_root = shm_root / f"rec_{engine}"
        trace_dir = rec_root / "probe_trace"
        sut_dir = rec_root / "sut"

        def _start_sut() -> EngineManager:
            shutil.rmtree(rec_root, ignore_errors=True)
            trace_dir.mkdir(parents=True, exist_ok=True)
            os.environ["MOE_PROBE_MODE"] = "record_solo"
            os.environ["MOE_TRACE_DIR"] = str(trace_dir)
            os.environ["MOE_MAX_ROWS"] = str(max_model_len)
            gpu_info = wait_for_idle_gpu(gpu_index, max_used_mib=600)
            m = _build_engine_manager(
                engine=engine,
                run_dir=sut_dir,
                gpu_index=int(gpu_info["gpu_index"]),
                max_model_len=max_model_len,
            )
            m.start_all()
            return m

        def _stop_sut(m: EngineManager | None) -> None:
            if m is None:
                return
            try:
                _send_solo_ipc_cmd(trace_dir, {"action": "stop_watcher"}, timeout_s=3.0)
            except Exception:
                pass
            try:
                m.stop_all()
            except Exception:
                pass
            os.environ["MOE_PROBE_MODE"] = "off"

        mgr: EngineManager | None = None
        try:
            mgr = _start_sut()
            for idx, item in pending:
                fam = str(item["benchmark"])
                cid = str(item["case_id"])
                slug = str(item["slug"])
                run_tid = f"cs_{idx:03d}"
                plugin = get_plugin(fam)
                t_task_wall0 = time.monotonic()

                for attempt in (1, 2):
                    wdir = rec_root / "workspaces" / f"{run_tid}_a{attempt}"
                    flush_dir = rec_root / "flushed" / f"{slug}_a{attempt}"
                    shutil.rmtree(wdir, ignore_errors=True)
                    shutil.rmtree(flush_dir, ignore_errors=True)
                    wdir.mkdir(parents=True, exist_ok=True)
                    try:
                        assert mgr is not None
                        gw_path = sut_dir / FILE_GATEWAY_REQUESTS_JSONL
                        http_path = sut_dir / FILE_VLLM_HTTP_JSONL
                        worker_path = sut_dir / FILE_VLLM_WORKER_JSONL
                        turns_path = trace_dir / "http_turns.jsonl"

                        t_p0 = time.monotonic_ns()
                        plugin.prepare(cid, wdir)
                        prep_s = round((time.monotonic_ns() - t_p0) / SEC_NS, 4)

                        st_rst, raw_rst = mgr.reset_prefix_cache(timeout_s=20.0)
                        if st_rst >= 400:
                            raise RuntimeError(f"reset_prefix_cache HTTP {st_rst}: {raw_rst[:200]}")
                        _send_solo_ipc_cmd(trace_dir, {"action": "start_task"}, timeout_s=30.0)

                        gw_off = gw_path.stat().st_size if gw_path.is_file() else 0
                        http_off = http_path.stat().st_size if http_path.is_file() else 0
                        worker_off = worker_path.stat().st_size if worker_path.is_file() else 0
                        turns_off = turns_path.stat().st_size if turns_path.is_file() else 0

                        t0 = time.monotonic_ns()
                        st_s, _ = http_post_json(
                            f"{mgr.gateway_url}{ROUTE_TASK_START}",
                            TaskStartPayload(run_task_id=run_tid, priority="normal", submitted_ns=t0).to_dict(),
                            timeout_s=15.0,
                        )
                        if st_s >= 400:
                            raise RuntimeError(f"ROUTE_TASK_START HTTP {st_s}")

                        ores = plugin.run_online(
                            run_task_id=run_tid,
                            case_id=cid,
                            priority="normal",
                            workdir=wdir,
                            gateway_url=mgr.gateway_url,
                            timeout_s=FAMILY_TIMEOUT_S.get(fam, 600.0),
                        )
                        t1 = time.monotonic_ns()
                        end_status = ores.status if ores.status in ("completed", "error", "timeout") else "completed"
                        http_post_json(
                            f"{mgr.gateway_url}{ROUTE_TASK_END}",
                            TaskEndPayload(run_task_id=run_tid, finished_ns=t1, status=end_status).to_dict(),
                            timeout_s=15.0,
                        )

                        flush_ack = _send_solo_ipc_cmd(
                            trace_dir,
                            {"action": "flush_task", "out_dir": str(flush_dir)},
                            timeout_s=60.0,
                        )

                        t_g0 = time.monotonic_ns()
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
                                grade_start_ns=t_g0,
                                grade_end_ns=time.monotonic_ns(),
                                error=f"{type(g_exc).__name__}: {g_exc}",
                            )
                        grade_s = round((time.monotonic_ns() - t_g0) / SEC_NS, 4)

                        try:
                            plugin.cleanup(cid, wdir)
                        except Exception:
                            pass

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
                        gres_d = gres.to_dict()
                        trace_audit = audit_single_task_traces(run_tid, ores_d, gw_slice, turns_slice, worker_slice)
                        solo_s = max(1e-6, (ores.agent_end_ns - ores.agent_start_ns) / SEC_NS)
                        wall_online_s = max(solo_s, (t1 - t0) / SEC_NS)
                        tool_wait_s = (
                            sum(max(0, (t.end_ns or t.start_ns) - t.start_ns) for t in ores.tools) / SEC_NS
                        )
                        lat_stats = _extract_gw_latency_stats(gw_slice)
                        ins = [int(r.input_tokens) for r in ores.requests]
                        outs = [int(r.output_tokens) for r in ores.requests]
                        passed_bool = bool(
                            ores.status == "completed" and gres.grade_status == "graded" and gres.passed is True
                        )

                        summary_rec = {
                            "utc": utc_now(),
                            "engine": engine,
                            "idx": idx,
                            "slug": slug,
                            "benchmark": fam,
                            "case_id": cid,
                            "tier_baseline": item.get("tier"),
                            "online_status": ores.status,
                            "status": ores.status,
                            "grade_status": gres.grade_status,
                            "passed": passed_bool,
                            "score": gres.score,
                            "solo_agent_s": round(solo_s, 6),
                            "wall_online_s": round(wall_online_s, 6),
                            "prepare_s": prep_s,
                            "grade_s": grade_s,
                            "tool_wait_s": round(tool_wait_s, 6),
                            "llm_calls": len(ores.requests),
                            "num_requests": len(ores.requests),
                            "tool_calls": len(ores.tools),
                            "total_input_tokens": sum(ins),
                            "total_output_tokens": sum(outs),
                            "first_turn_prompt_tokens": ins[0] if ins else 0,
                            "max_prompt_tokens": max(ins) if ins else 0,
                            "trace_audit": trace_audit,
                            "audit_passed": bool(trace_audit["audit_passed"]),
                            "flushed_tokens": flush_ack.get("flushed_tokens"),
                            "error": ores.error or gres.error,
                            **lat_stats,
                        }
                        roster_item = {
                            "benchmark": fam,
                            "case_id": cid,
                            "pool_role": "consistency_83",
                            "in_385_pool": True,
                            "in_450_pool": True,
                        }
                        pkg_info = package_and_save_task_trajectory(
                            slug=slug,
                            roster_item=roster_item,
                            ores_dict=ores_d,
                            gres_dict=gres_d,
                            summary_rec=summary_rec,
                            gw_slice=gw_slice,
                            http_turns_slice=turns_slice,
                            worker_dump_dir=flush_dir,
                            export_root=export_root,
                        )
                        summary_rec["replay_eligible"] = bool(pkg_info.get("replay_eligible"))
                        summary_rec["meta_zst_bytes"] = pkg_info.get("meta_zst_bytes")
                        summary_rec["moe_zst_bytes"] = pkg_info.get("moe_zst_bytes")
                        summary_rec["pkg_reason"] = pkg_info.get("reason")
                        atomic_write_json(live_sum_dir / f"{slug}.json", summary_rec)

                        print(
                            f"[{engine}][record_solo][{idx:02d}/{len(tasks)}] {slug} "
                            f"passed={passed_bool} score={gres.score} agent_s={solo_s:.2f}s "
                            f"calls={len(ores.requests)} tok_out={sum(outs)} "
                            f"replay_ok={summary_rec['replay_eligible']} (wall={time.monotonic()-t_task_wall0:.1f}s)",
                            flush=True,
                        )
                        shutil.rmtree(flush_dir, ignore_errors=True)
                        shutil.rmtree(wdir, ignore_errors=True)
                        break
                    except Exception as exc:
                        tb = traceback.format_exc(limit=4)
                        print(
                            f"[{engine}][record_solo][WARN] {slug} attempt {attempt} failed: {exc}\n{tb}",
                            flush=True,
                        )
                        try:
                            plugin.cleanup(cid, wdir)
                        except Exception:
                            pass
                        shutil.rmtree(flush_dir, ignore_errors=True)
                        shutil.rmtree(wdir, ignore_errors=True)
                        if attempt == 1:
                            print(f"[{engine}][record_solo] Restarting EngineManager before retry ...", flush=True)
                            _stop_sut(mgr)
                            mgr = _start_sut()
                        else:
                            fail_rec = {
                                "utc": utc_now(),
                                "engine": engine,
                                "idx": idx,
                                "slug": slug,
                                "benchmark": fam,
                                "case_id": cid,
                                "online_status": "infra_crash",
                                "grade_status": "skipped",
                                "passed": False,
                                "score": None,
                                "solo_agent_s": None,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                            atomic_write_json(live_sum_dir / f"{slug}.json", fail_rec)
                            _stop_sut(mgr)
                            mgr = _start_sut()
        finally:
            _stop_sut(mgr)
            shutil.rmtree(rec_root, ignore_errors=True)

    # Merge all live_summary JSONs into record_solo_summary.json
    merged_tasks: list[dict[str, Any]] = []
    for item in tasks:
        sf = live_sum_dir / f"{item['slug']}.json"
        if sf.is_file():
            merged_tasks.append(json.loads(sf.read_text(encoding="utf-8")))
    summary = {
        "utc": utc_now(),
        "engine": engine,
        "track": "record_solo",
        "total_expected": len(tasks),
        "total_completed": sum(1 for r in merged_tasks if r.get("online_status") == "completed"),
        "tasks": merged_tasks,
    }
    atomic_write_json(eng_out / "record_solo_summary.json", summary)
    return summary


def run_track_replay(
    *,
    engine: str,
    mode: str,
    tasks: list[dict[str, Any]],
    traj_root: Path,
    gpu_index: int,
    out_root: Path,
    shm_root: Path,
    max_model_len: int,
) -> dict[str, Any]:
    assert mode in ("replay_non_moe", "replay_moe")
    eng_out = out_root / engine
    eng_out.mkdir(parents=True, exist_ok=True)
    out_path = eng_out / f"{mode}_summary.json"

    if out_path.is_file():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            def _is_zero_drift(val: Any) -> bool:
                if isinstance(val, list):
                    return len(val) == 0
                if isinstance(val, int) and not isinstance(val, bool):
                    return val == 0
                return False

            prev_aud = prev.get("audit") if isinstance(prev.get("audit"), dict) else {}
            if (
                prev.get("total_completed") == len(tasks)
                and _is_zero_drift(prev_aud.get("token_drift_mismatches"))
                and ("output_token_drift_mismatches" not in prev_aud or _is_zero_drift(prev_aud.get("output_token_drift_mismatches")))
                and (mode == "replay_non_moe" or prev_aud.get("replay_moe_fallback_rows", 1) == 0)
            ):
                print(f"[{engine}][{mode}] Already complete and 0-drift; skipping.", flush=True)
                return prev
        except Exception:
            pass

    _apply_vllm_patches_if_needed(engine, max_model_len)
    bundle_dir = shm_root / f"frozen_bundle_{engine}_{mode}"
    shutil.rmtree(bundle_dir, ignore_errors=True)

    assignments: list[tuple[str, str, str, str]] = []
    tid_to_item: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(tasks, start=1):
        tid = f"rp_{idx:03d}"
        assignments.append((tid, str(item["benchmark"]), str(item["case_id"]), "normal"))
        tid_to_item[tid] = item

    print(f"[{engine}][{mode}] Unpacking {len(assignments)} frozen vLLM 0.34.0 trajectories into {bundle_dir} ...", flush=True)
    tasks_plan = unpack_trajectories_to_replay_bundle(
        traj_root,
        assignments,
        bundle_dir,
        include_moe=(mode == "replay_moe"),
    )
    ordered_tids = [a[0] for a in assignments]

    os.environ["MOE_PROBE_MODE"] = mode
    os.environ["MOE_TRACE_DIR"] = str(bundle_dir)
    os.environ["MOE_MAX_ROWS"] = str(max_model_len)

    done_file = bundle_dir / f"WORKER_FLUSH_DONE_{mode}"
    trig_file = bundle_dir / f"FLUSH_NOW_{mode}"
    done_file.unlink(missing_ok=True)
    trig_file.unlink(missing_ok=True)

    gpu_info = wait_for_idle_gpu(gpu_index, max_used_mib=600)
    eng_dir = shm_root / f"run_{engine}_{mode}"
    shutil.rmtree(eng_dir, ignore_errors=True)
    mgr = _build_engine_manager(
        engine=engine,
        run_dir=eng_dir,
        gpu_index=int(gpu_info["gpu_index"]),
        max_model_len=max_model_len,
    )

    records: list[dict[str, Any]] = []
    audit: dict[str, Any] = {}
    try:
        mgr.start_all()
        gw_path = eng_dir / FILE_GATEWAY_REQUESTS_JSONL

        for idx, tid in enumerate(ordered_tids, start=1):
            item = tid_to_item[tid]
            slug = str(item["slug"])
            plan = tasks_plan[tid]
            st_rst, raw_rst = mgr.reset_prefix_cache(timeout_s=20.0)
            if st_rst >= 400:
                raise RuntimeError(f"[{engine}][{mode}] reset_prefix_cache HTTP {st_rst}: {raw_rst[:200]}")

            gw_off = gw_path.stat().st_size if gw_path.is_file() else 0
            t0 = time.monotonic_ns()
            http_post_json(
                f"{mgr.gateway_url}{ROUTE_TASK_START}",
                TaskStartPayload(run_task_id=tid, priority="normal", submitted_ns=t0).to_dict(),
                timeout_s=15.0,
            )
            status = "completed"
            err_msg = None
            agent_s = None
            try:
                agent_s = asyncio.run(_replay_one_task_dag(mgr.gateway_url, tid, plan))
            except Exception as exc:
                status = "error"
                err_msg = f"{type(exc).__name__}: {exc}"
                print(f"[{engine}][{mode}][ERROR] {slug}: {err_msg}", flush=True)
            t1 = time.monotonic_ns()
            http_post_json(
                f"{mgr.gateway_url}{ROUTE_TASK_END}",
                TaskEndPayload(run_task_id=tid, finished_ns=t1, status=status).to_dict(),
                timeout_s=15.0,
            )
            gw_slice, _ = read_jsonl_slice(gw_path, gw_off)
            lat_stats = _extract_gw_latency_stats(gw_slice)
            rec = {
                "idx": idx,
                "run_task_id": tid,
                "slug": slug,
                "benchmark": item["benchmark"],
                "case_id": item["case_id"],
                "status": status,
                "replay_agent_s": round(agent_s, 6) if agent_s is not None else None,
                "wall_s": round((t1 - t0) / SEC_NS, 6),
                "expected_turns": len(plan["turns"]),
                "error": err_msg,
                **lat_stats,
            }
            records.append(rec)
            if idx % 10 == 0 or idx == len(ordered_tids):
                print(
                    f"[{engine}][{mode}][{idx:02d}/{len(ordered_tids)}] {slug} "
                    f"agent_s={rec['replay_agent_s']}s ttft={rec['mean_ttft_ms']}ms itl={rec['mean_itl_ms']}ms",
                    flush=True,
                )
                atomic_write_json(
                    out_path,
                    {
                        "utc": utc_now(),
                        "engine": engine,
                        "track": mode,
                        "total_expected": len(tasks),
                        "total_completed": sum(1 for r in records if r.get("status") == "completed"),
                        "audit": {},
                        "tasks": records,
                    },
                )

        trig_file.write_text("1\n", encoding="utf-8")
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline and not done_file.is_file():
            time.sleep(0.15)
        if done_file.is_file():
            audit = json.loads(done_file.read_text(encoding="utf-8"))
        print(f"[{engine}][{mode}] Flush audit: {json.dumps(audit)}", flush=True)
    finally:
        mgr.stop_all()
        os.environ["MOE_PROBE_MODE"] = "off"
        shutil.rmtree(eng_dir, ignore_errors=True)
        shutil.rmtree(bundle_dir, ignore_errors=True)

    summary = {
        "utc": utc_now(),
        "engine": engine,
        "track": mode,
        "total_expected": len(tasks),
        "total_completed": sum(1 for r in records if r.get("status") == "completed"),
        "audit": audit,
        "tasks": records,
    }
    atomic_write_json(out_path, summary)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="4-Engine Dual-Track Solo Consistency Runner")
    ap.add_argument("--engine", required=True, choices=SUPPORTED_ENGINES)
    ap.add_argument("--roster", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--shm-root", type=Path, default=None)
    ap.add_argument("--tracks", default="record_solo,replay_non_moe,replay_moe")
    ap.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    os.environ.setdefault("HOME", "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/home")
    Path(os.environ["HOME"]).mkdir(parents=True, exist_ok=True)

    roster_data = json.loads(args.roster.read_text(encoding="utf-8"))
    tasks = list(roster_data["tasks"])
    if args.limit is not None:
        tasks = tasks[: args.limit]
    traj_root = Path(roster_data["traj_root"])
    shm_root = args.shm_root or Path(f"/dev/shm/hitsz_miaozhang_1_consist_{args.engine}_g{args.gpu}")
    shm_root.mkdir(parents=True, exist_ok=True)
    args.out_root.mkdir(parents=True, exist_ok=True)

    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    t_all0 = time.monotonic()
    print(
        f"=== Starting Solo Consistency Run: engine={args.engine} gpu={args.gpu} "
        f"tasks={len(tasks)} tracks={tracks} ===",
        flush=True,
    )

    if "record_solo" in tracks:
        run_track_record_solo(
            engine=args.engine,
            tasks=tasks,
            gpu_index=args.gpu,
            out_root=args.out_root,
            shm_root=shm_root,
            max_model_len=args.max_model_len,
        )
    if "replay_non_moe" in tracks:
        run_track_replay(
            engine=args.engine,
            mode="replay_non_moe",
            tasks=tasks,
            traj_root=traj_root,
            gpu_index=args.gpu,
            out_root=args.out_root,
            shm_root=shm_root,
            max_model_len=args.max_model_len,
        )
    if "replay_moe" in tracks:
        run_track_replay(
            engine=args.engine,
            mode="replay_moe",
            tasks=tasks,
            traj_root=traj_root,
            gpu_index=args.gpu,
            out_root=args.out_root,
            shm_root=shm_root,
            max_model_len=args.max_model_len,
        )

    shutil.rmtree(shm_root, ignore_errors=True)
    print(
        f"=== Finished Solo Consistency Run: engine={args.engine} total_wall={(time.monotonic()-t_all0)/3600:.2f}h ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
