"""Three-Stage Benchmark Orchestrator (Prepare -> Live Serving Dispatch -> Stop SUT & Offline Grade)."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
import traceback
from typing import Any, Callable, Sequence
from urllib.request import ProxyHandler, Request, build_opener

from bench.contracts import (
     ACTIVE_OFFLINE_FAMILIES,
    BenchmarkPlugin,
    DEFAULT_ENGINE,
    DEFAULT_GATEWAY_HOST,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_GATEWAY_PORT,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_PATH,
    DEFAULT_VLLM_HOST,
    DEFAULT_VLLM_PORT,
    FILE_ARRIVALS_CSV,
    FILE_RUN_CONFIG_JSON,
    FILE_RUN_DEVICE_JSON,
    FILE_RUN_END_JSON,
    FILE_RUN_START_JSON,
    GradeResult,
    OnlineRunResult,
    ROUTE_TASK_END,
    ROUTE_TASK_START,
    SOLO_PROFILES_PATH,
    TaskEndPayload,
    TaskStartPayload,
    ArrivalRow,
    atomic_write_json,
)
from bench.harness.engine_manager import EngineManager
from bench.harness.evaluator import evaluate_run
from bench.harness.scenario_builder import (
    build_scenario_arrivals,
    read_arrivals_csv,
    write_arrivals_csv,
)
from bench.harness.waveform_ext import render_benchmark_waveform

SEC_NS = 1_000_000_000
NO_PROXY_OPENER = build_opener(ProxyHandler({}))
logger = logging.getLogger(__name__)


def _best_effort_cleanup_workspaces(
    rows: list[ArrivalRow],
    tasks_root: Path,
    plugin_getter: Callable[[str], BenchmarkPlugin],
) -> None:
    """Best-effort cleanup of unpacked task workspaces when Stage 1, Stage 2, or Stage 3 aborts."""
    for row in rows:
        workdir = tasks_root / row.run_task_id
        if not workdir.exists():
            continue
        try:
            plugin = plugin_getter(row.benchmark)
            plugin.cleanup(row.case_id, workdir)
        except Exception as exc:
            logger.warning(
                "Workspace cleanup on failure raised for %s (%s:%s): %s",
                row.run_task_id,
                row.benchmark,
                row.case_id,
                exc,
            )


def _teardown_run_plugins(
    rows: list[ArrivalRow],
    plugin_getter: Callable[[str], BenchmarkPlugin],
) -> dict[str, Any]:
    """Invoke `plugin.teardown_run()` once per distinct benchmark family in `rows`."""
    summary: dict[str, Any] = {}
    for family in dict.fromkeys(r.benchmark for r in rows):
        try:
            plugin = plugin_getter(family)
            summary[family] = plugin.teardown_run()
        except Exception as exc:
            logger.warning("Plugin teardown_run() raised for %s: %s", family, exc)
            summary[family] = {"error": str(exc)}
    return summary


def _default_get_plugin(family: str) -> BenchmarkPlugin:
    from bench.plugins import get_plugin  # type: ignore[import-not-found]

    return get_plugin(family)


def _offset_to_ns(offset_s: float) -> int:
    whole = int(offset_s)
    return whole * SEC_NS + round((offset_s - whole) * SEC_NS)


def _post_json(url: str, payload: dict[str, Any], timeout_s: float = 15.0) -> tuple[int, str]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with NO_PROXY_OPENER.open(req, timeout=timeout_s) as resp:
        return int(resp.status), resp.read().decode("utf-8", errors="replace")


def _sleep_until_monotonic_ns(target_ns: int) -> int:
    now_ns = time.monotonic_ns()
    while now_ns < target_ns:
        remaining_ns = target_ns - now_ns
        if remaining_ns > 2_000_000:
            # Leave 0.5ms margin for final tight spin to minimize dispatch lag
            sleep_s = min((remaining_ns - 500_000) / SEC_NS, 60.0)
            time.sleep(sleep_s)
        else:
            time.sleep(0)
        now_ns = time.monotonic_ns()
    return now_ns


def _stage1_prepare_all(
    rows: list[ArrivalRow],
    tasks_root: Path,
    plugin_getter: Callable[[str], BenchmarkPlugin],
    max_workers: int,
) -> dict[str, Any]:
    tasks_root.mkdir(parents=True, exist_ok=True)
    stage_start_ns = time.monotonic_ns()
    results: dict[str, dict[str, Any]] = {}

    def _prep_one(row: ArrivalRow) -> tuple[str, dict[str, Any]]:
        workdir = tasks_root / row.run_task_id
        workdir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic_ns()
        plugin = plugin_getter(row.benchmark)
        meta = plugin.prepare(row.case_id, workdir)
        t1 = time.monotonic_ns()
        record = {
            "run_task_id": row.run_task_id,
            "benchmark": row.benchmark,
            "case_id": row.case_id,
            "prepare_start_ns": t0,
            "prepare_end_ns": t1,
            "prepare_duration_s": round((t1 - t0) / SEC_NS, 4),
            "details": meta if isinstance(meta, dict) else {"result": str(meta)},
        }
        atomic_write_json(workdir / "prepare-result.json", record)
        return row.run_task_id, record

    workers = max(1, min(max_workers, len(rows)))
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stage1-prep")
    try:
        futs = {pool.submit(_prep_one, row): row for row in rows}
        for fut in as_completed(futs):
            row = futs[fut]
            try:
                tid, rec = fut.result()
                results[tid] = rec
            except Exception as exc:
                raise RuntimeError(
                    f"Stage 1 prepare() failed for {row.run_task_id} ({row.benchmark}:{row.case_id}): {exc}"
                ) from exc
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    stage_end_ns = time.monotonic_ns()
    return {
        "num_prepared": len(results),
        "stage1_duration_s": round((stage_end_ns - stage_start_ns) / SEC_NS, 4),
        "tasks": {k: results[k] for k in sorted(results)},
    }


def _execute_online_task(
    row: ArrivalRow,
    *,
    workdir: Path,
    gateway_url: str,
    planned_ns: int,
    submitted_ns: int,
    expose_benchmark_hint: bool,
    task_timeout_s: float,
    plugin_getter: Callable[[str], BenchmarkPlugin],
) -> dict[str, Any]:
    dispatch_start_ns = time.monotonic_ns()
    start_payload = TaskStartPayload(
        run_task_id=row.run_task_id,
        priority=row.priority,
        submitted_ns=submitted_ns,
        deadline_s=row.deadline_s,
        benchmark=row.benchmark if expose_benchmark_hint else None,
    )
    wire_start = start_payload.to_dict()
    # Enforce strict information boundary invariant
    assert "solo_agent_s" not in wire_start and "case_id" not in wire_start

    online_res: OnlineRunResult | None = None
    final_status = "error"
    lifecycle_errors: list[str] = []

    try:
        st_code, _ = _post_json(f"{gateway_url.rstrip('/')}{ROUTE_TASK_START}", wire_start, timeout_s=15.0)
        if st_code >= 400:
            raise RuntimeError(f"POST {ROUTE_TASK_START} returned HTTP {st_code}")

        plugin = plugin_getter(row.benchmark)
        online_res = plugin.run_online(
            run_task_id=row.run_task_id,
            case_id=row.case_id,
            priority=row.priority,
            workdir=workdir,
            gateway_url=gateway_url,
            timeout_s=task_timeout_s,
        )
        final_status = online_res.status if online_res.status in ("completed", "error", "timeout") else "completed"
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        lifecycle_errors.append(err_msg)
        now_err_ns = time.monotonic_ns()
        safe_start = max(submitted_ns, dispatch_start_ns)
        safe_end = max(safe_start + 1, now_err_ns)
        final_status = "timeout" if isinstance(exc, TimeoutError) else "error"
        online_res = OnlineRunResult(
            run_task_id=row.run_task_id,
            benchmark=row.benchmark,
            case_id=row.case_id,
            priority=row.priority,
            status=final_status,
            online_start_ns=safe_start,
            agent_start_ns=safe_start,
            agent_end_ns=safe_end,
            online_end_ns=safe_end,
            requests=[],
            tools=[],
            events=[],
            tools_complete=False,
            error=err_msg,
            metadata={"traceback": traceback.format_exc()},
        )
    finally:
        finished_ns = time.monotonic_ns()
        end_payload = TaskEndPayload(
            run_task_id=row.run_task_id,
            finished_ns=finished_ns,
            status=final_status,
        )
        try:
            _post_json(f"{gateway_url.rstrip('/')}{ROUTE_TASK_END}", end_payload.to_dict(), timeout_s=15.0)
        except Exception as end_exc:
            lifecycle_errors.append(f"task_end_error: {end_exc}")

    assert online_res is not None
    online_json_path = workdir / "online-result.json"
    if not online_json_path.is_file():
        atomic_write_json(online_json_path, online_res.to_dict())

    dispatch_end_ns = time.monotonic_ns()
    return {
        "seq_id": row.seq_id,
        "run_task_id": row.run_task_id,
        "benchmark": row.benchmark,
        "case_id": row.case_id,
        "priority": row.priority,
        "offset_s": row.offset_s,
        "planned_ns": planned_ns,
        "submitted_ns": submitted_ns,
        "dispatch_start_ns": dispatch_start_ns,
        "online_start_ns": online_res.online_start_ns,
        "agent_start_ns": online_res.agent_start_ns,
        "agent_end_ns": online_res.agent_end_ns,
        "online_end_ns": online_res.online_end_ns,
        "dispatch_end_ns": dispatch_end_ns,
        "status": online_res.status,
        "error": online_res.error or ("; ".join(lifecycle_errors) if lifecycle_errors else None),
    }


def _stage3_grade_and_cleanup(
    rows: list[ArrivalRow],
    tasks_root: Path,
    plugin_getter: Callable[[str], BenchmarkPlugin],
    max_workers: int,
    cleanup_workspaces: bool,
) -> dict[str, Any]:
    stage_start_ns = time.monotonic_ns()
    grades: dict[str, dict[str, Any]] = {}

    def _grade_one(row: ArrivalRow) -> tuple[str, dict[str, Any]]:
        workdir = tasks_root / row.run_task_id
        plugin = plugin_getter(row.benchmark)
        g_start = time.monotonic_ns()
        try:
            gres = plugin.grade(row.run_task_id, row.case_id, workdir)
        except Exception as exc:
            g_end = time.monotonic_ns()
            gres = GradeResult(
                run_task_id=row.run_task_id,
                benchmark=row.benchmark,
                case_id=row.case_id,
                grade_status="error",
                score=None,
                passed=False,
                grade_start_ns=g_start,
                grade_end_ns=g_end,
                details={"traceback": traceback.format_exc()},
                error=f"{type(exc).__name__}: {exc}",
            )
        grade_path = workdir / "grade-result.json"
        if not grade_path.is_file():
            atomic_write_json(grade_path, gres.to_dict())

        cleanup_info: dict[str, Any] | None = None
        if cleanup_workspaces:
            try:
                cleanup_info = plugin.cleanup(row.case_id, workdir)
            except Exception as c_exc:
                cleanup_info = {"cleaned": False, "error": str(c_exc)}
        out = gres.to_dict()
        if cleanup_info is not None:
            out["cleanup"] = cleanup_info
        return row.run_task_id, out

    workers = max(1, min(max_workers, len(rows)))
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stage3-grade")
    try:
        futs = {pool.submit(_grade_one, row): row for row in rows}
        for fut in as_completed(futs):
            tid, rec = fut.result()
            grades[tid] = rec
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    stage_end_ns = time.monotonic_ns()
    return {
        "num_graded": len(grades),
        "num_passed": sum(1 for g in grades.values() if g.get("passed") is True),
        "stage3_duration_s": round((stage_end_ns - stage_start_ns) / SEC_NS, 4),
    }


def run_benchmark(
    run_dir: Path,
    *,
    arrivals_csv: Path | None = None,
    scenario: str | None = None,
    seed: int = 42,
    duration_s: float | None = None,
    warmup_s: float | None = None,
    guard_s: float | None = None,
    rate_per_min: float | None = None,
    urgent_ratio: float = 0.20,
    batch_mode: str = "urgent",
    solo_profiles_path: Path = SOLO_PROFILES_PATH,
    engine: str = DEFAULT_ENGINE,
    policy_spec: str = "noop",
    gpu_index: int | None = None,
    gpu_indices: Sequence[int] | None = None,
    tp_size: int | None = None,
    engram_offload: str | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    model_id: str = DEFAULT_MODEL_ID,
    gateway_host: str = DEFAULT_GATEWAY_HOST,
    gateway_port: int | None = DEFAULT_GATEWAY_PORT,
    vllm_host: str = DEFAULT_VLLM_HOST,
    vllm_port: int | None = DEFAULT_VLLM_PORT,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    gpu_memory_utilization: float | None = None,
    max_num_seqs: int = 48,
    max_num_batched_tokens: int = 8192,
    extra_vllm_args: list[str] | None = None,
    expose_benchmark_hint: bool = False,
    prepare_workers: int = 4,
    grade_workers: int = 4,
    task_timeout_s: float = 1800.0,
    cleanup_workspaces: bool = True,
    window_s: float = 1.0,
    plugin_getter: Callable[[str], BenchmarkPlugin] | None = None,
    external_gateway_url: str | None = None,
) -> dict[str, Any]:
    """Execute the complete 3-stage Agent Serving Benchmark pipeline and produce SLO & waveform reports."""
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / FILE_RUN_START_JSON).exists():
        raise FileExistsError(f"Run directory {root} already contains {FILE_RUN_START_JSON}")

    get_plugin_fn = plugin_getter or _default_get_plugin
    canonical_arrivals = root / FILE_ARRIVALS_CSV

    if arrivals_csv is not None:
        rows = read_arrivals_csv(arrivals_csv)
        if Path(arrivals_csv).resolve() != canonical_arrivals.resolve():
            write_arrivals_csv(canonical_arrivals, rows)
    elif scenario is not None:
        rows = build_scenario_arrivals(
            scenario,
            out_csv=canonical_arrivals,
            seed=seed,
            duration_s=duration_s,
            warmup_s=warmup_s,
            guard_s=guard_s,
            rate_per_min=rate_per_min,
            urgent_ratio=urgent_ratio,
            batch_mode=batch_mode,
            solo_profiles_path=solo_profiles_path,
        )
    elif canonical_arrivals.is_file():
        rows = read_arrivals_csv(canonical_arrivals)
    else:
        raise ValueError("Must supply either `arrivals_csv` or `scenario` (or pre-populate run_dir/arrivals.csv)")

    run_config = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scenario": scenario,
        "seed": seed if scenario else None,
        "duration_s": duration_s if scenario else None,
        "warmup_s": warmup_s if scenario else None,
        "guard_s": guard_s if scenario else None,
        "rate_per_min": rate_per_min,
        "urgent_ratio": urgent_ratio if scenario else None,
        "batch_mode": batch_mode if scenario else None,
        "engine": engine,
        "policy_spec": policy_spec,
        "expose_benchmark_hint": bool(expose_benchmark_hint),
        "model_id": model_id,
        "model_path": str(model_path),
        "tp_size": tp_size,
        "gpu_indices": list(gpu_indices) if gpu_indices else None,
        "engram_offload": engram_offload,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_num_batched_tokens,
        "extra_vllm_args": list(extra_vllm_args or []),
        "task_timeout_s": task_timeout_s,
        "num_tasks": len(rows),
        "active_offline_families": list(ACTIVE_OFFLINE_FAMILIES),
    }
    atomic_write_json(root / FILE_RUN_CONFIG_JSON, run_config)

    tasks_root = root / "tasks"
    engine_mgr: EngineManager | None = None
    cleanup_summary: dict[str, Any] = {}
    plugin_teardown: dict[str, Any] = {}
    schedule = sorted(((_offset_to_ns(r.offset_s), r.seq_id, r) for r in rows), key=lambda x: (x[0], x[1]))

    try:
        try:
            # ====================================================================
            # Stage 1: Offline Pre-benchmark Workspace Preparation (Zero LLM traffic!)
            # ====================================================================
            if (root / "prepare-summary.json").is_file() and len(list(tasks_root.glob("seq_*"))) == len(rows):
                prep_summary = json.loads((root / "prepare-summary.json").read_text(encoding="utf-8"))
                print(f"[Stage 1] Reusing {len(rows)} already-prepared workspaces from {root / 'prepare-summary.json'}!", flush=True)
            else:
                prep_summary = _stage1_prepare_all(rows, tasks_root, get_plugin_fn, max_workers=prepare_workers)
                atomic_write_json(root / "prepare-summary.json", prep_summary)

            # ====================================================================
            # Stage 2: Live Serving Window Dispatch
            # ====================================================================
            try:
                if external_gateway_url is None:
                    engine_mgr = EngineManager(
                        root,
                        engine=engine,
                        gpu_index=gpu_index,
                        gpu_indices=gpu_indices,
                        tp_size=tp_size,
                        engram_offload=engram_offload,
                        model_path=model_path,
                        model_id=model_id,
                        gateway_host=gateway_host,
                        gateway_port=gateway_port,
                        vllm_host=vllm_host,
                        vllm_port=vllm_port,
                        policy_spec=policy_spec,
                        max_model_len=max_model_len,
                        gpu_memory_utilization=gpu_memory_utilization,
                        max_num_seqs=max_num_seqs,
                        max_num_batched_tokens=max_num_batched_tokens,
                        extra_vllm_args=extra_vllm_args,
                    )
                    engine_mgr.start_all()
                    gateway_url = engine_mgr.gateway_url
                    dev_file = root / FILE_RUN_DEVICE_JSON
                    if dev_file.is_file():
                        dev_meta = json.loads(dev_file.read_text(encoding="utf-8"))
                        run_config["kv_capacity"] = {
                            k: dev_meta.get(k)
                            for k in (
                                "kv_cache_mode",
                                "kv_cache_gib",
                                "kv_cache_tokens",
                                "kv_cache_blocks",
                                "kv_cache_max_concurrency",
                            )
                        }
                        atomic_write_json(root / FILE_RUN_CONFIG_JSON, run_config)
                else:
                    gateway_url = external_gateway_url.rstrip("/")

                online_pool = ThreadPoolExecutor(
                    max_workers=max(1, len(rows)),
                    thread_name_prefix="stage2-online",
                )
                try:
                    origin_ns = time.monotonic_ns()
                    atomic_write_json(
                        root / FILE_RUN_START_JSON,
                        {"monotonic_ns": origin_ns, "wall_time_ns": time.time_ns()},
                    )

                    futures_by_id: dict[str, Future[dict[str, Any]]] = {}
                    for offset_ns, _, row in schedule:
                        planned_ns = origin_ns + offset_ns
                        submitted_ns = _sleep_until_monotonic_ns(planned_ns)
                        futures_by_id[row.run_task_id] = online_pool.submit(
                            _execute_online_task,
                            row,
                            workdir=tasks_root / row.run_task_id,
                            gateway_url=gateway_url,
                            planned_ns=planned_ns,
                            submitted_ns=submitted_ns,
                            expose_benchmark_hint=expose_benchmark_hint,
                            task_timeout_s=task_timeout_s,
                            plugin_getter=get_plugin_fn,
                        )

                    dispatch_windows = [futures_by_id[r.run_task_id].result() for r in rows]
                except BaseException:
                    online_pool.shutdown(wait=False, cancel_futures=True)
                    raise
                else:
                    online_pool.shutdown(wait=True)

                # Ensure at least one final sampler cycle captures post-completion state
                if engine_mgr is not None:
                    time.sleep(0.55)

                atomic_write_json(root / "dispatch-windows.json", dispatch_windows)
                num_online_errors = sum(1 for w in dispatch_windows if w["status"] != "completed")
                atomic_write_json(
                    root / FILE_RUN_END_JSON,
                    {
                        "monotonic_ns": time.monotonic_ns(),
                        "wall_time_ns": time.time_ns(),
                        "num_tasks": len(rows),
                        "num_online_errors": num_online_errors,
                        "returncode": int(num_online_errors > 0),
                    },
                )
            finally:
                # ================================================================
                # Stage 3a: Immediately stop samplers, Gateway & vLLM BEFORE waiting
                # on any straggling worker threads so active sockets sever instantly!
                # ================================================================
                if engine_mgr is not None:
                    cleanup_summary = engine_mgr.stop_all()
        except BaseException:
            if cleanup_workspaces:
                _best_effort_cleanup_workspaces(rows, tasks_root, get_plugin_fn)
            raise

        # ========================================================================
        # Stage 3b: Offline Native Batch Grading & Cleanup (Zero GPU occupancy!)
        # ========================================================================
        try:
            grade_summary = _stage3_grade_and_cleanup(
                rows,
                tasks_root,
                get_plugin_fn,
                max_workers=grade_workers,
                cleanup_workspaces=cleanup_workspaces,
            )
        except BaseException:
            if cleanup_workspaces:
                _best_effort_cleanup_workspaces(rows, tasks_root, get_plugin_fn)
            raise
        atomic_write_json(root / "grade-summary.json", grade_summary)
    finally:
        plugin_teardown = _teardown_run_plugins(rows, get_plugin_fn)
        if isinstance(cleanup_summary, dict):
            cleanup_summary = {**cleanup_summary, "plugin_teardown": plugin_teardown}

    # ========================================================================
    # Stage 4: 4-Way Reconciliation, SLO Evaluation & Priority Waveform
    # ========================================================================
    slo_report = evaluate_run(root)
    waveform_outputs = render_benchmark_waveform(root, window_s=window_s)

    return {
        "run_dir": str(root),
        "prepare_summary": prep_summary,
        "grade_summary": grade_summary,
        "service_cleanup": cleanup_summary,
        "audit_passed": slo_report["audit_passed"],
        "urgent_slo_attainment": slo_report["urgent"]["slo_attainment_by_kappa"],
        "normal_goodput_tasks_per_min": slo_report["normal"]["goodput_tasks_per_min"],
        "waveform_html": str(waveform_outputs["canonical_html"]),
        "summary_md": str(root / "SUMMARY.md"),
    }
