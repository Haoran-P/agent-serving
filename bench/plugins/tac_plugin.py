"""Three-stage BenchmarkPlugin for TheAgentCompany (`tac`, all 175 official tasks).

Lifecycle & Isolation Modes:
  1. `static_skip` (22 tasks: 18 `skipped_setup`, 3 `skipped_safety`, 1 `excluded_task_defect`):
     Zero LLM/Gateway requests in `run_online()`; deterministic `GradeResult(grade_status="ungraded", passed=False)`.
  2. `service_free` (3 tasks: `ds-sql-exercise`, `sde-install-go`, `sde-install-openjdk`):
     Per-workdir unprivileged chroot sandbox (`sandbox_uid` in `[29000, 29999]`), `grader_preflight` in `prepare()`,
     live Gateway tool loop in `run_online()`, offline `/utils/grade.py` in `grade()`, UID+chroot reap in `cleanup()`.
  3. Per-slot isolated `owncloud` & `rocketchat`+`mongo`+`redis` (`local_worker` 17 + concurrency-safe `extended_worker`):
     Disjoint ports in `[23000..28999]`, private `/tmp/tac-*` reflink clones, Sotopia NPC coworkers (`X-Task-Role: user_simulator`),
     preserved post-online service & workstation Flask state for Stage 3 `grade()`, and local `Qwen3.6-35B-A3B` text+vision judge.
  4. Shared `gitlab` & `plane` (`TACSharedServicesManager` under `fcntl.flock`):
     Supports both direct serial runs and deferred 3-stage `orchestrator` batch runs via QMP `savevm`/`loadvm`/`delvm`
     and PostgreSQL `CREATE DATABASE snap_<id> TEMPLATE plane` snapshots.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlsplit

from bench.contracts import (
    VALID_PRIORITIES,
    BenchmarkPlugin,
    GradeResult,
    OnlineRunResult,
    atomic_write_json,
)
from bench.plugins._tac_inventory import (
    PER_SLOT_SERVICES,
    TAC_PROMOTED_SQLITE_EXTENDED,
    TAC_RECOVERED_RUNNABLE_TASKS,
    TAC_REVISION,
    TAC_SERVICE_FREE_SPECS,
    TAC_TASKS_ROOT,
    TAC_VISION_JUDGE_TASKS,
    get_tac_task_spec,
    list_tac_inventory,
)
from bench.plugins._tac_judge import (
    TACJudgeServer,
    TACJudgeServerManager,
    get_or_start_tac_judge_server,
    resolve_judge_config,
    stop_tac_judge_server,
)
from bench.plugins._tac_service_free import (
    TAC_UID_MIN,
    TAC_UID_SPAN,
    allocate_tac_uid,
    cleanup_service_free,
    grade_service_free,
    prepare_service_free,
    release_tac_uid,
    resolve_tac_uid,
    run_online_service_free,
)
from bench.plugins._tac_services import (
    MAX_PREWARMED_LIVE_SLOTS,
    TAC_PORT_MAX,
    TAC_PORT_MIN,
    allocate_tac_slot_ports,
    cleanup_service_task,
    grade_service_task,
    prepare_service_task,
    release_tac_slot_ports,
    run_online_service_task,
    stage_worker_bundle,
)
from bench.plugins._tac_shared import (
    TACSharedServicesManager,
    get_shared_services_manager,
    snapshot_id_for_workdir,
    stop_tac_shared_services,
)


def _normalize_gateway_base(gateway_url: str) -> str:
    raw = gateway_url.strip().rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-3].rstrip("/")
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid gateway_url: {gateway_url!r}")
    return raw


class TACPlugin(BenchmarkPlugin):
    """Full 175-task 3-stage `BenchmarkPlugin` for TheAgentCompany (`tac`)."""

    family = "tac"

    def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
        spec = get_tac_task_spec(case_id)
        wdir = Path(workdir).resolve()
        wdir.mkdir(parents=True, exist_ok=True)
        mode = str(spec["mode"])

        if mode == "static_skip":
            meta = {
                "case_id": case_id,
                "mode": "static_skip",
                "prepared": True,
                "static_skip_status": spec["static_skip_status"],
                "reason": spec["reason"],
                "services": list(spec["services"]),
                "concurrency_safe": True,
            }
            atomic_write_json(wdir / "prepare-meta.json", meta)
            return meta

        try:
            if mode == "service_free":
                return prepare_service_free(case_id, wdir, spec)
            return prepare_service_task(case_id, wdir, spec)
        except BaseException:
            try:
                self.cleanup(case_id, wdir)
            except Exception:
                pass
            raise

    def run_online(
        self,
        run_task_id: str,
        case_id: str,
        priority: str,
        workdir: Path,
        gateway_url: str,
        timeout_s: float = 1800.0,
    ) -> OnlineRunResult:
        if not isinstance(run_task_id, str) or not run_task_id.strip():
            raise ValueError(f"Invalid empty run_task_id: {run_task_id!r}")
        if priority not in VALID_PRIORITIES:
            raise ValueError(f"Invalid priority {priority!r}; expected one of {VALID_PRIORITIES}")
        if not (math.isfinite(timeout_s) and timeout_s > 0.0):
            raise ValueError(f"timeout_s must be positive and finite, got {timeout_s}")
        gateway_base = _normalize_gateway_base(gateway_url)

        wdir = Path(workdir).resolve()
        meta_path = wdir / "prepare-meta.json"
        if not meta_path.is_file():
            raise RuntimeError(f"Workdir {wdir} was not prepared before TACPlugin.run_online()")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        spec = get_tac_task_spec(case_id)
        if meta.get("case_id") != case_id:
            raise ValueError(f"Prepared case_id {meta.get('case_id')!r} != requested {case_id!r}")

        mode = str(meta["mode"])
        if mode == "static_skip":
            t0 = time.monotonic_ns()
            t1 = max(t0, time.monotonic_ns())
            skip_status = str(meta.get("static_skip_status") or spec.get("static_skip_status") or "skipped_setup")
            res = OnlineRunResult(
                run_task_id=run_task_id,
                benchmark=self.family,
                case_id=case_id,
                priority=priority,
                status="completed",
                online_start_ns=t0,
                agent_start_ns=t0,
                agent_end_ns=t1,
                online_end_ns=t1,
                requests=[],
                tools=[],
                events=[],
                tools_complete=True,
                error=None,
                metadata={
                    "mode": "static_skip",
                    "tac_native_status": skip_status,
                    "reason": meta.get("reason") or spec.get("reason"),
                    "agent_attempted": False,
                },
            )
            atomic_write_json(wdir / "online-result.json", res.to_dict())
            return res

        if mode == "service_free":
            return run_online_service_free(
                run_task_id=run_task_id,
                case_id=case_id,
                priority=priority,
                workdir=wdir,
                gateway_base=gateway_base,
                meta=meta,
                timeout_s=timeout_s,
            )

        return run_online_service_task(
            run_task_id=run_task_id,
            case_id=case_id,
            priority=priority,
            workdir=wdir,
            gateway_base=gateway_base,
            meta=meta,
            spec=spec,
            timeout_s=timeout_s,
        )

    def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
        spec = get_tac_task_spec(case_id)
        wdir = Path(workdir).resolve()
        meta_path = wdir / "prepare-meta.json"
        g_start = time.monotonic_ns()

        if not meta_path.is_file():
            g_end = time.monotonic_ns()
            res = GradeResult(
                run_task_id=run_task_id,
                benchmark=self.family,
                case_id=case_id,
                grade_status="ungraded",
                score=None,
                passed=False,
                grade_start_ns=g_start,
                grade_end_ns=g_end,
                error=f"Missing prepare-meta.json in {wdir}",
            )
            atomic_write_json(wdir / "grade-result.json", res.to_dict())
            return res

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        mode = str(meta.get("mode") or spec["mode"])

        if mode == "static_skip":
            skip_status = str(meta.get("static_skip_status") or spec.get("static_skip_status") or "skipped_setup")
            g_end = time.monotonic_ns()
            res = GradeResult(
                run_task_id=run_task_id,
                benchmark=self.family,
                case_id=case_id,
                grade_status="ungraded",
                score=None,
                passed=False,
                grade_start_ns=g_start,
                grade_end_ns=g_end,
                details={
                    "mode": "static_skip",
                    "tac_native_status": skip_status,
                    "reason": meta.get("reason") or spec.get("reason"),
                },
            )
            atomic_write_json(wdir / "grade-result.json", res.to_dict())
            return res

        if mode == "service_free":
            return grade_service_free(run_task_id=run_task_id, case_id=case_id, workdir=wdir, meta=meta)

        return grade_service_task(run_task_id=run_task_id, case_id=case_id, workdir=wdir, meta=meta, spec=spec)

    def cleanup(self, case_id: str, workdir: Path) -> dict[str, Any]:
        wdir = Path(workdir).resolve()
        meta: dict[str, Any] | None = None
        meta_path = wdir / "prepare-meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = None

        spec: dict[str, Any] | None = None
        try:
            spec = get_tac_task_spec(case_id)
        except ValueError:
            spec = None

        mode = str((meta or {}).get("mode") or (spec or {}).get("mode") or "")
        if mode == "static_skip":
            return {"cleaned": True, "mode": "static_skip", "case_id": case_id}
        if mode == "service_free" or (wdir / "chroot_rootfs").exists():
            return cleanup_service_free(wdir)
        return cleanup_service_task(case_id, wdir, meta, spec)

    def teardown_run(self) -> dict[str, Any]:
        """Stop process-level `TACJudgeServer` and shared GitLab/Plane daemons after Stage 3 completes or aborts."""
        judge_info: dict[str, Any]
        shared_info: dict[str, Any]
        try:
            judge_info = stop_tac_judge_server()
        except Exception as exc:
            judge_info = {"stopped": False, "error": str(exc)}
        try:
            shared_info = stop_tac_shared_services()
        except Exception as exc:
            shared_info = {"stopped": False, "error": str(exc)}
        return {
            "judge_server": judge_info,
            "shared_services": shared_info,
        }


__all__ = [
    "MAX_PREWARMED_LIVE_SLOTS",
    "PER_SLOT_SERVICES",
    "TACJudgeServer",
    "TACJudgeServerManager",
    "TACPlugin",
    "TACSharedServicesManager",
    "TAC_PORT_MAX",
    "TAC_PORT_MIN",
    "TAC_PROMOTED_SQLITE_EXTENDED",
    "TAC_RECOVERED_RUNNABLE_TASKS",
    "TAC_REVISION",
    "TAC_SERVICE_FREE_SPECS",
    "TAC_TASKS_ROOT",
    "TAC_UID_MIN",
    "TAC_UID_SPAN",
    "TAC_VISION_JUDGE_TASKS",
    "allocate_tac_slot_ports",
    "allocate_tac_uid",
    "get_or_start_tac_judge_server",
    "get_shared_services_manager",
    "get_tac_task_spec",
    "list_tac_inventory",
    "release_tac_slot_ports",
    "release_tac_uid",
    "resolve_judge_config",
    "resolve_tac_uid",
    "snapshot_id_for_workdir",
    "stage_worker_bundle",
    "stop_tac_judge_server",
    "stop_tac_shared_services",
]
