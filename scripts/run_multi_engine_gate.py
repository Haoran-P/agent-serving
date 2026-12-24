#!/usr/bin/env python3
"""Unified 4-Engine (`vllm`, `sglang`, `lmdeploy`, `trtllm`) Gate 1/2/3 Record & Replay Verifier.

Modes:
  - `gate1_live`        : Live online multi-turn tool-call + `/tokenize` + 3/4-Way Audit gate
  - `gate2_self_round`  : Engine-native `record_solo` (.json.zst + .moe.npy.zst) -> `replay_non_moe` & `replay_moe`
  - `gate3_cross_replay`: Replay frozen `vLLM 0.34.0` `SMOKE7` (or custom `--traj-root`) on target `--engine`
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bench.contracts import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_PATH,
    DEFAULT_MAX_MODEL_LEN,
    FILE_DATA_AUDIT_JSON,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_VLLM_HTTP_JSONL,
    FILE_VLLM_WORKER_JSONL,
    ROUTE_TASK_END,
    SUPPORTED_ENGINES,
    ArrivalRow,
    TaskEndPayload,
    TaskStartPayload,
    atomic_write_json,
)
from bench.harness.scenario_builder import write_arrivals_csv
from bench.harness.engine_manager import EngineManager, http_get_text, parse_gpu_list, wait_for_idle_gpu, wait_for_idle_gpus
from bench.harness.orchestrator import run_benchmark
from bench.plugins import get_plugin
from bench.replay.trajectory_loader import (
    audit_single_task_traces,
    package_and_save_task_trajectory,
    unpack_trajectories_to_replay_bundle,
)
from bench.replay.roster_646 import SMOKE7_KEYS, build_roster_646, task_slug
from scripts.run_nscc_full_solo import grade_with_retry, http_post_json, read_jsonl_slice

SEC_NS = 1_000_000_000

# Representative fast multi-turn + tool-calling tasks for Gate 1 & Gate 2 self-record
GATE_REPRESENTATIVE_TASKS: list[tuple[str, str]] = [
    ("bfcl", "multi_turn_base_108"),
    ("hotpotqa", "5a7bbb64554299042af8f7cc"),
]


async def _sleep_ns_async(delay_ns: int) -> None:
    if delay_ns <= 0:
        return
    target = time.monotonic_ns() + delay_ns
    while True:
        rem = target - time.monotonic_ns()
        if rem <= 0:
            break
        if rem > 2_000_000:
            await asyncio.sleep((rem - 500_000) / SEC_NS)
        else:
            await asyncio.sleep(0)


async def _replay_one_task_dag(gateway_url: str, run_task_id: str, plan: dict[str, Any]) -> float:
    pre_agent_ns = int(plan.get("pre_agent_delay_ns") or 0)
    if pre_agent_ns > 0:
        await _sleep_ns_async(pre_agent_ns)
    t_a0 = time.monotonic_ns()
    turns = plan["turns"]
    n_turns = len(turns)
    done_events = [asyncio.Event() for _ in range(n_turns)]
    url = f"{gateway_url.rstrip('/')}/v1/chat/completions"
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
    http_timeout = httpx.Timeout(connect=30.0, read=600.0, write=120.0, pool=600.0)

    async with httpx.AsyncClient(timeout=http_timeout, trust_env=False, limits=limits) as client:

        async def _exec_turn(idx: int, tinfo: dict[str, Any]) -> None:
            pred_indices = tinfo.get("pred_indices") or []
            if pred_indices:
                await asyncio.gather(*(done_events[int(p)].wait() for p in pred_indices))
            delay_ns = int(tinfo["delay_ns"])
            if delay_ns > 0:
                await _sleep_ns_async(delay_ns)

            headers = {
                "Content-Type": "application/json",
                "X-Task-Id": run_task_id,
                "X-Task-Priority": "normal",
                "X-Task-Role": str(tinfo["role"]),
                "X-Request-Id": str(tinfo["x_request_id"]),
            }
            raw_bytes = tinfo["raw_body"].encode("utf-8")
            if tinfo["streamed"]:
                async with client.stream("POST", url, content=raw_bytes, headers=headers) as resp:
                    if resp.status_code != 200:
                        body_err = (await resp.aread()).decode("utf-8", errors="replace")
                        raise RuntimeError(f"Replay HTTP {resp.status_code}: {body_err[:300]}")
                    async for _ in resp.aiter_lines():
                        pass
            else:
                resp = await client.post(url, content=raw_bytes, headers=headers)
                if resp.status_code != 200:
                    raise RuntimeError(f"Replay HTTP {resp.status_code}: {resp.text[:300]}")
            done_events[idx].set()

        await asyncio.gather(*(_exec_turn(i, t) for i, t in enumerate(turns)))

    post_ns = int(plan.get("post_delay_ns") or 0)
    if post_ns > 0:
        await _sleep_ns_async(post_ns)
    t_a1 = time.monotonic_ns()
    return (t_a1 - t_a0) / SEC_NS


def _send_solo_ipc_cmd(trace_dir: Path, payload: dict[str, Any], timeout_s: float = 30.0) -> dict[str, Any]:
    ipc_dir = trace_dir / "ipc"
    ipc_dir.mkdir(parents=True, exist_ok=True)
    req_f = ipc_dir / "cmd_req.json"
    ack_f = ipc_dir / "cmd_ack.json"
    ack_f.unlink(missing_ok=True)
    cmd_id = f"cmd_{time.time_ns()}"
    full_cmd = {"cmd_id": cmd_id, **payload}
    tmp_f = ipc_dir / ".cmd_req.tmp"
    tmp_f.write_text(json.dumps(full_cmd), encoding="utf-8")
    tmp_f.replace(req_f)

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if ack_f.is_file():
            try:
                ack = json.loads(ack_f.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                time.sleep(0.03)
                continue
            if ack.get("cmd_id") != cmd_id:
                ack_f.unlink(missing_ok=True)
                time.sleep(0.03)
                continue
            ack_f.unlink(missing_ok=True)
            if not ack.get("ok"):
                raise RuntimeError(f"Worker IPC {payload.get('action')} failed: {ack}")
            return ack
        time.sleep(0.03)
    raise TimeoutError(f"Timed out waiting for Worker IPC ack on {payload.get('action')}")


def _assert_gate_replay_audit(
    engine: str,
    tag: str,
    aud: dict[str, Any],
    *,
    is_moe: bool = True,
) -> None:
    def _cnt(val: Any) -> int:
        if isinstance(val, bool):
            return 1 if val else 0
        if isinstance(val, int):
            return val
        return len(val)

    if "token_drift_mismatches" in aud and aud["token_drift_mismatches"] is None:
        raise RuntimeError(f"[{engine}] {tag} token_drift_mismatches is None: {aud}")
    if _cnt(aud.get("token_drift_mismatches") or []) != 0:
        raise RuntimeError(f"[{engine}] {tag} token_drift_mismatches != 0: {aud}")
    if "output_token_drift_mismatches" in aud:
        if aud["output_token_drift_mismatches"] is None or _cnt(aud["output_token_drift_mismatches"]) != 0:
            raise RuntimeError(f"[{engine}] {tag} output_token_drift_mismatches != 0/None: {aud}")
    if int(aud.get("replay_moe_fallback_rows") or 0) != 0:
        raise RuntimeError(f"[{engine}] {tag} replay_moe_fallback_rows != 0: {aud}")
    if int(aud.get("replay_moe_unmatched_tokens") or 0) != 0:
        raise RuntimeError(f"[{engine}] {tag} replay_moe_unmatched_tokens != 0: {aud}")
    if int(aud.get("output_overrun_tokens") or 0) != 0:
        raise RuntimeError(f"[{engine}] {tag} output_overrun_tokens != 0: {aud}")
    if int(aud.get("token_verified_count") or 0) <= 0:
        raise RuntimeError(f"[{engine}] {tag} token_verified_count == 0: {aud}")
    raw_ov = aud.get("output_verified_count")
    if "output_verified_count" in aud and (raw_ov is None or int(raw_ov) <= 0):
        raise RuntimeError(f"[{engine}] {tag} output_verified_count invalid ({raw_ov!r}): {aud}")
    if is_moe and int(aud.get("replay_moe_steps") or 0) <= 0:
        raise RuntimeError(f"[{engine}] {tag} replay_moe_steps == 0: {aud}")


def run_gate1_live(
    engine: str,
    shm_root: Path,
    *,
    gpu_index: int,
    gpu_indices: Sequence[int] | None = None,
    tp_size: int | None = None,
    engram_offload: str | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    model_id: str = DEFAULT_MODEL_ID,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
) -> dict[str, Any]:
    os.environ["MOE_PROBE_MODE"] = "off"
    os.environ.pop("MOE_TRACE_DIR", None)

    run_dir = shm_root / f"gate1_live_{engine}"
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        ArrivalRow(
            seq_id=1,
            run_task_id="seq_0001",
            offset_s=0.0,
            benchmark="bfcl",
            case_id="multi_turn_base_108",
            priority="urgent",
            solo_agent_s=10.0,
            is_scored=1,
        ),
        ArrivalRow(
            seq_id=2,
            run_task_id="seq_0002",
            offset_s=1.5,
            benchmark="hotpotqa",
            case_id="5a7bbb64554299042af8f7cc",
            priority="normal",
            solo_agent_s=5.0,
            is_scored=1,
        ),
    ]
    arrivals_csv = run_dir / "arrivals.csv"
    write_arrivals_csv(arrivals_csv, rows)

    base_port = 18200 + int(gpu_index) * 100
    summary = run_benchmark(
        run_dir,
        arrivals_csv=arrivals_csv,
        engine=engine,
        policy_spec="noop",
        gpu_index=gpu_index,
        gpu_indices=gpu_indices,
        tp_size=tp_size,
        engram_offload=engram_offload,
        model_path=model_path,
        model_id=model_id,
        gateway_port=base_port + 10,
        vllm_port=base_port + 20,
        max_model_len=max_model_len,
        prepare_workers=2,
        grade_workers=2,
    )
    audit = json.loads((run_dir / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))
    dev = json.loads((run_dir / "run-device.json").read_text(encoding="utf-8"))
    report = {
        "gate": "gate1_live",
        "engine": engine,
        "audit_passed": audit["audit_passed"],
        "audit_mode": audit.get("audit_mode"),
        "three_way_id_match_http200": audit.get("three_way_id_match_http200"),
        "token_usage_match_http200": audit.get("token_usage_match_http200"),
        "requests_http200": audit.get("requests_vllm_http200"),
        "kv_cache_gib": dev.get("kv_cache_gib"),
        "kv_cache_tokens": dev.get("kv_cache_tokens"),
        "summary": summary,
    }
    shutil.rmtree(run_dir, ignore_errors=True)
    if not report["audit_passed"]:
        raise RuntimeError(f"Gate 1 Live failed for {engine}: {report}")
    return report


def run_replay_bundle_on_engine(
    *,
    engine: str,
    mode: str,
    bundle_dir: Path,
    tasks_plan: dict[str, Any],
    ordered_tids: list[str],
    shm_root: Path,
    gpu_index: int,
    gpu_indices: Sequence[int] | None = None,
    tp_size: int | None = None,
    engram_offload: str | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    model_id: str = DEFAULT_MODEL_ID,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
) -> dict[str, Any]:
    assert mode in ("replay_non_moe", "replay_moe")
    if engine == "vllm":
        from bench.probes.vllm_runtime import apply_nonintrusive_64k_runtime_patches

        apply_nonintrusive_64k_runtime_patches(max_model_len)
        os.environ["VLLM_SERVER_DEV_MODE"] = "1"

    os.environ["MOE_PROBE_MODE"] = mode
    os.environ["MOE_TRACE_DIR"] = str(bundle_dir)
    os.environ["MOE_MAX_ROWS"] = str(max_model_len)

    done_file = bundle_dir / f"WORKER_FLUSH_DONE_{mode}"
    trig_file = bundle_dir / f"FLUSH_NOW_{mode}"
    done_file.unlink(missing_ok=True)
    trig_file.unlink(missing_ok=True)

    eff_tp = tp_size if tp_size is not None else (len(gpu_indices) if gpu_indices else 1)
    if eff_tp > 1:
        g_infos = wait_for_idle_gpus(gpu_indices, count=eff_tp, max_used_mib=600)
        eff_g_indices = [int(g["gpu_index"]) for g in g_infos]
        eff_g0 = eff_g_indices[0]
    else:
        g_info = wait_for_idle_gpu(gpu_indices[0] if gpu_indices else gpu_index, max_used_mib=600)
        eff_g0 = int(g_info["gpu_index"])
        eff_g_indices = [eff_g0]
    eng_dir = shm_root / f"run_{engine}_{mode}"
    shutil.rmtree(eng_dir, ignore_errors=True)

    base_port = 18200 + int(eff_g0) * 100
    mgr = EngineManager(
        eng_dir,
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
    )
    timings: dict[str, float] = {}
    try:
        mgr.start_all()
        for tid in ordered_tids:
            mgr.reset_prefix_cache(timeout_s=20.0)
            plan = tasks_plan[tid]
            t0 = time.monotonic_ns()
            http_post_json(
                f"{mgr.gateway_url}/v1/tasks/start",
                TaskStartPayload(run_task_id=tid, priority="normal", submitted_ns=t0).to_dict(),
                timeout_s=15.0,
            )
            agent_s = asyncio.run(_replay_one_task_dag(mgr.gateway_url, tid, plan))
            t1 = time.monotonic_ns()
            http_post_json(
                f"{mgr.gateway_url}{ROUTE_TASK_END}",
                TaskEndPayload(run_task_id=tid, finished_ns=t1, status="completed").to_dict(),
                timeout_s=15.0,
            )
            timings[tid] = round(agent_s, 6)

        trig_file.write_text("1\n", encoding="utf-8")
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and not done_file.is_file():
            time.sleep(0.15)
        audit = json.loads(done_file.read_text(encoding="utf-8")) if done_file.is_file() else {}
    finally:
        mgr.stop_all()
        os.environ["MOE_PROBE_MODE"] = "off"
        shutil.rmtree(eng_dir, ignore_errors=True)

    return {"engine": engine, "mode": mode, "timings": timings, "audit": audit}


def run_gate2_self_record_and_replay(
    engine: str,
    shm_root: Path,
    *,
    gpu_index: int,
    gpu_indices: Sequence[int] | None = None,
    tp_size: int | None = None,
    engram_offload: str | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    model_id: str = DEFAULT_MODEL_ID,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    cross_verify_on_vllm: bool = False,
) -> dict[str, Any]:
    """Record trajectories natively on `engine` (`record_solo`), then replay (`replay_non_moe` & `replay_moe`)."""
    if engine == "vllm":
        from bench.probes.vllm_runtime import apply_nonintrusive_64k_runtime_patches

        apply_nonintrusive_64k_runtime_patches(max_model_len)
        os.environ["VLLM_SERVER_DEV_MODE"] = "1"

    rec_root = shm_root / f"gate2_rec_{engine}"
    export_root = shm_root / f"gate2_export_{engine}"
    trace_dir = rec_root / "probe_trace"
    shutil.rmtree(rec_root, ignore_errors=True)
    shutil.rmtree(export_root, ignore_errors=True)
    trace_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("meta_tokens", "moe_sidecar", "raw_runs", "status"):
        (export_root / sub).mkdir(parents=True, exist_ok=True)

    os.environ["MOE_PROBE_MODE"] = "record_solo"
    os.environ["MOE_TRACE_DIR"] = str(trace_dir)
    os.environ["MOE_MAX_ROWS"] = str(max_model_len)

    try:
        roster_list, _ = build_roster_646()
        roster_all = {(r["benchmark"], r["case_id"]): r for r in roster_list}
    except Exception:
        roster_all = {}
    eff_tp = tp_size if tp_size is not None else (len(gpu_indices) if gpu_indices else 1)
    if eff_tp > 1:
        g_infos = wait_for_idle_gpus(gpu_indices, count=eff_tp, max_used_mib=600)
        eff_g_indices = [int(g["gpu_index"]) for g in g_infos]
        eff_g0 = eff_g_indices[0]
    else:
        g_info = wait_for_idle_gpu(gpu_indices[0] if gpu_indices else gpu_index, max_used_mib=600)
        eff_g0 = int(g_info["gpu_index"])
        eff_g_indices = [eff_g0]
    sut_dir = rec_root / "sut"

    base_port = 18200 + int(eff_g0) * 100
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
    )
    recorded_assignments: list[tuple[str, str, str, str]] = []
    live_timings: dict[str, float] = {}

    try:
        mgr.start_all()
        gw_path = sut_dir / FILE_GATEWAY_REQUESTS_JSONL
        http_path = sut_dir / FILE_VLLM_HTTP_JSONL
        worker_path = sut_dir / FILE_VLLM_WORKER_JSONL
        turns_path = trace_dir / "http_turns.jsonl"

        for idx, (fam, cid) in enumerate(GATE_REPRESENTATIVE_TASKS, start=1):
            run_tid = f"g2_{idx:02d}"
            slug = task_slug(fam, cid)
            roster_item = roster_all.get(
                (fam, cid),
                {"benchmark": fam, "case_id": cid, "pool_role": "gate2", "in_385_pool": True, "in_450_pool": True},
            )
            wdir = rec_root / "workspaces" / run_tid
            plugin = get_plugin(fam)
            plugin.prepare(cid, wdir)

            mgr.reset_prefix_cache(timeout_s=20.0)
            _send_solo_ipc_cmd(trace_dir, {"action": "start_task"})

            gw_off = gw_path.stat().st_size if gw_path.is_file() else 0
            http_off = http_path.stat().st_size if http_path.is_file() else 0
            worker_off = worker_path.stat().st_size if worker_path.is_file() else 0
            turns_off = turns_path.stat().st_size if turns_path.is_file() else 0

            t0 = time.monotonic_ns()
            http_post_json(
                f"{mgr.gateway_url}/v1/tasks/start",
                TaskStartPayload(run_task_id=run_tid, priority="normal", submitted_ns=t0).to_dict(),
                timeout_s=15.0,
            )
            ores = plugin.run_online(run_tid, cid, "normal", wdir, mgr.gateway_url, timeout_s=300.0)
            t1 = time.monotonic_ns()
            http_post_json(
                f"{mgr.gateway_url}{ROUTE_TASK_END}",
                TaskEndPayload(run_task_id=run_tid, finished_ns=t1, status=ores.status).to_dict(),
                timeout_s=15.0,
            )

            flush_dir = rec_root / "flushed" / slug
            flush_ack = _send_solo_ipc_cmd(trace_dir, {"action": "flush_task", "out_dir": str(flush_dir)})
            gres = grade_with_retry(plugin, run_tid, cid, wdir)
            plugin.cleanup(cid, wdir)

            gw_raw, _ = read_jsonl_slice(gw_path, gw_off)
            gw_slice = [r for r in gw_raw if isinstance(r, dict) and r.get("run_task_id") == run_tid]
            worker_slice, _ = (
                read_jsonl_slice(worker_path, worker_off) if worker_path.is_file() else ([], 0)
            )
            turns_slice, _ = read_jsonl_slice(turns_path, turns_off) if turns_path.is_file() else ([], 0)
            if not turns_slice and http_path.is_file():
                # Fallback for vLLM when serving_probe writes http-requests.jsonl + http_turns.jsonl
                turns_slice, _ = read_jsonl_slice(http_path, http_off)
                for idx_h, hrec in enumerate(turns_slice, start=1):
                    hrec.setdefault("order", idx_h)

            ores_d = ores.to_dict()
            gres_d = gres.to_dict()
            trace_audit = audit_single_task_traces(run_tid, ores_d, gw_slice, turns_slice, worker_slice)
            solo_s = max(1e-6, (ores.agent_end_ns - ores.agent_start_ns) / SEC_NS)
            summary_rec = {
                "benchmark": fam,
                "case_id": cid,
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
            from bench.model_profile import resolve_model_profile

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
                model_profile=resolve_model_profile(model_path),
            )
            if not pkg_info.get("replay_eligible"):
                raise RuntimeError(f"[{engine}] Recorded trajectory {slug} not replay_eligible: {pkg_info}")
            recorded_assignments.append((run_tid, fam, cid, "normal"))
            live_timings[run_tid] = round(solo_s, 4)
            shutil.rmtree(flush_dir, ignore_errors=True)
            shutil.rmtree(wdir, ignore_errors=True)
    finally:
        try:
            _send_solo_ipc_cmd(trace_dir, {"action": "stop_watcher"}, timeout_s=3.0)
        except Exception:
            pass
        mgr.stop_all()
        os.environ["MOE_PROBE_MODE"] = "off"
        shutil.rmtree(rec_root, ignore_errors=True)

    # Unpack newly recorded trajectories and replay on `engine` (`replay_moe` & `replay_non_moe`)
    bundle_dir = shm_root / f"gate2_bundle_{engine}"
    shutil.rmtree(bundle_dir, ignore_errors=True)
    tasks_plan = unpack_trajectories_to_replay_bundle(
        export_root, recorded_assignments, bundle_dir, include_moe=True
    )
    ordered_tids = [a[0] for a in recorded_assignments]

    self_moe = run_replay_bundle_on_engine(
        engine=engine,
        mode="replay_moe",
        bundle_dir=bundle_dir,
        tasks_plan=tasks_plan,
        ordered_tids=ordered_tids,
        shm_root=shm_root,
        gpu_index=gpu_index,
        gpu_indices=gpu_indices,
        tp_size=tp_size,
        engram_offload=engram_offload,
        model_path=model_path,
        model_id=model_id,
        max_model_len=max_model_len,
    )
    self_non = run_replay_bundle_on_engine(
        engine=engine,
        mode="replay_non_moe",
        bundle_dir=bundle_dir,
        tasks_plan=tasks_plan,
        ordered_tids=ordered_tids,
        shm_root=shm_root,
        gpu_index=gpu_index,
        gpu_indices=gpu_indices,
        tp_size=tp_size,
        engram_offload=engram_offload,
        model_path=model_path,
        model_id=model_id,
        max_model_len=max_model_len,
    )

    cross_vllm = None
    if cross_verify_on_vllm and engine != "vllm":
        cross_vllm = run_replay_bundle_on_engine(
            engine="vllm",
            mode="replay_moe",
            bundle_dir=bundle_dir,
            tasks_plan=tasks_plan,
            ordered_tids=ordered_tids,
            shm_root=shm_root,
            gpu_index=gpu_index,
            gpu_indices=gpu_indices,
            tp_size=tp_size,
            engram_offload=engram_offload,
            model_path=model_path,
            model_id=model_id,
            max_model_len=max_model_len,
        )

    shutil.rmtree(bundle_dir, ignore_errors=True)
    shutil.rmtree(export_root, ignore_errors=True)

    for tag, res, is_moe in (("self_moe", self_moe, True), ("self_non", self_non, False), ("cross_vllm", cross_vllm, True)):
        if res is None:
            continue
        _assert_gate_replay_audit(engine, tag, res["audit"], is_moe=is_moe)

    return {
        "gate": "gate2_self_round_trip",
        "engine": engine,
        "live_timings_s": live_timings,
        "self_replay_moe": self_moe,
        "self_replay_non_moe": self_non,
        "reverse_cross_replay_on_vllm": cross_vllm,
    }


def run_gate3_cross_replay(
    engine: str,
    traj_root: Path,
    shm_root: Path,
    *,
    gpu_index: int,
    gpu_indices: Sequence[int] | None = None,
    tp_size: int | None = None,
    engram_offload: str | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    model_id: str = DEFAULT_MODEL_ID,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
) -> dict[str, Any]:
    """Replay frozen `vLLM 0.34.0` `SMOKE7` 6-family 64k trajectories (`replay_moe` & `replay_non_moe`) on `engine`."""
    bundle_dir = shm_root / f"gate3_smoke7_bundle_{engine}"
    shutil.rmtree(bundle_dir, ignore_errors=True)

    assignments: list[tuple[str, str, str, str]] = []
    for idx, (fam, cid) in enumerate(SMOKE7_KEYS, start=1):
        slug = task_slug(fam, cid)
        raw_p = traj_root / "raw_runs" / f"{slug}__pass1.json"
        if raw_p.is_file():
            raw_d = json.loads(raw_p.read_text(encoding="utf-8"))
            if raw_d.get("replay_eligible"):
                assignments.append((f"smoke_{idx:02d}", fam, cid, "normal"))

    assert len(assignments) >= 6, f"Expected >=6 replay_eligible SMOKE7 tasks, got {len(assignments)}"
    tasks_plan = unpack_trajectories_to_replay_bundle(
        traj_root, assignments, bundle_dir, include_moe=True
    )
    ordered_tids = [a[0] for a in assignments]

    res_moe = run_replay_bundle_on_engine(
        engine=engine,
        mode="replay_moe",
        bundle_dir=bundle_dir,
        tasks_plan=tasks_plan,
        ordered_tids=ordered_tids,
        shm_root=shm_root,
        gpu_index=gpu_index,
        gpu_indices=gpu_indices,
        tp_size=tp_size,
        engram_offload=engram_offload,
        model_path=model_path,
        model_id=model_id,
        max_model_len=max_model_len,
    )
    res_non = run_replay_bundle_on_engine(
        engine=engine,
        mode="replay_non_moe",
        bundle_dir=bundle_dir,
        tasks_plan=tasks_plan,
        ordered_tids=ordered_tids,
        shm_root=shm_root,
        gpu_index=gpu_index,
        gpu_indices=gpu_indices,
        tp_size=tp_size,
        engram_offload=engram_offload,
        model_path=model_path,
        model_id=model_id,
        max_model_len=max_model_len,
    )
    shutil.rmtree(bundle_dir, ignore_errors=True)

    for tag, res, is_moe in (("replay_moe", res_moe, True), ("replay_non_moe", res_non, False)):
        _assert_gate_replay_audit(engine, f"Gate 3 {tag}", res["audit"], is_moe=is_moe)

    rows = []
    for tid, fam, cid, _ in assignments:
        vllm_solo_s = float(tasks_plan[tid]["solo_agent_s"])
        m_s = res_moe["timings"][tid]
        n_s = res_non["timings"][tid]
        rows.append(
            {
                "task": f"{fam}:{cid}",
                "vllm_ref_solo_s": round(vllm_solo_s, 4),
                f"{engine}_replay_moe_s": round(m_s, 4),
                f"{engine}_replay_non_moe_s": round(n_s, 4),
            }
        )

    return {
        "gate": "gate3_cross_engine_smoke7",
        "engine": engine,
        "num_tasks": len(rows),
        "moe_audit": res_moe["audit"],
        "non_moe_audit": res_non["audit"],
        "tasks": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-Engine Live, Self-Record/Replay, and Cross-Replay Gate Runner")
    ap.add_argument("--engine", required=True, choices=SUPPORTED_ENGINES)
    ap.add_argument(
        "--mode",
        required=True,
        choices=("gate1_live", "gate2_self_round", "gate3_cross_replay", "all_gates"),
    )
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gpus", default=None, help="Comma-separated physical GPU indices for TP>1")
    ap.add_argument("--tp-size", type=int, default=None, help="Tensor parallel world size")
    ap.add_argument("--engram-in-hbm", action="store_true", default=False)
    ap.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    ap.add_argument(
        "--traj-root",
        type=Path,
        default=Path("/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/trajectories_v034_qwen36_64k"),
    )
    ap.add_argument(
        "--shm-root",
        type=Path,
        default=Path("/dev/shm/hitsz_miaozhang_1_multi_engine_gates"),
    )
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--cross-verify-on-vllm", action="store_true")
    args = ap.parse_args()
    if args.model_id:
        os.environ["BENCH_MODEL_ID"] = str(args.model_id)

    os.environ.setdefault("HOME", "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/home")
    Path(os.environ["HOME"]).mkdir(parents=True, exist_ok=True)
    shm_root = args.shm_root.resolve()
    shm_root.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "engine": args.engine,
        "max_model_len": args.max_model_len,
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    req_gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()] if args.gpus else None
    eng_offload = "hbm" if args.engram_in_hbm else None
    common_kw = dict(
        gpu_index=args.gpu,
        gpu_indices=req_gpus,
        tp_size=args.tp_size,
        engram_offload=eng_offload,
        model_path=args.model_path,
        model_id=args.model_id,
        max_model_len=args.max_model_len,
    )
    if args.mode in ("gate1_live", "all_gates"):
        results["gate1"] = run_gate1_live(args.engine, shm_root, **common_kw)
    if args.mode in ("gate2_self_round", "all_gates"):
        results["gate2"] = run_gate2_self_record_and_replay(
            args.engine,
            shm_root,
            cross_verify_on_vllm=args.cross_verify_on_vllm,
            **common_kw,
        )
    if args.mode in ("gate3_cross_replay", "all_gates"):
        results["gate3"] = run_gate3_cross_replay(
            args.engine,
            args.traj_root.resolve(),
            shm_root,
            **common_kw,
        )

    results["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if args.out_json is not None:
        atomic_write_json(args.out_json.resolve(), results)
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
