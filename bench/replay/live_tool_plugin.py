"""Live-Tool Replay Plugin Wrapper for Real-Sandbox Deterministic Replay (Layer 1).

Wraps real benchmark plugins (`swe`, `sab`, `tau`, `bfcl`, `tac`, `hotpotqa`) so that
Stage 1 (`prepare`) and Stage 2 (`run_online`) execute real sandboxes & tools against
the Gateway Replay Router while Stage 3 (`grade`) either replays archived solo 64K
grading outcomes (default, enabling immediate rolling cleanup after `run_online`) or
invokes real offline `grade()` when `live_grade=True`.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil
import threading
import time
from typing import Any

from bench.contracts import BenchmarkPlugin, GradeResult, OnlineRunResult, atomic_write_json

logger = logging.getLogger(__name__)

VALID_PROMPT_REPLAY_MODES: tuple[str, ...] = ("override", "live")
VALID_TAC_SHARED_MODES: tuple[str, ...] = ("live", "simulated_fallback")


class LiveToolReplayPluginWrapper(BenchmarkPlugin):
    """Wraps a real `BenchmarkPlugin` for live-tool execution during trajectory replay."""

    def __init__(
        self,
        family: str,
        inner_plugin: BenchmarkPlugin,
        tasks_plan: dict[str, dict[str, Any]],
        *,
        prompt_replay_mode: str = "live",
        live_grade: bool = False,
        rolling_cleanup: bool = True,
        skip_swe_baseline_pytest: bool = True,
        tac_shared_mode: str = "live",
        trace_dir: Path | None = None,
        simulated_fallback_plugin: BenchmarkPlugin | None = None,
    ) -> None:
        if prompt_replay_mode not in VALID_PROMPT_REPLAY_MODES:
            raise ValueError(
                f"Unsupported prompt_replay_mode {prompt_replay_mode!r}; expected {VALID_PROMPT_REPLAY_MODES}"
            )
        if tac_shared_mode not in VALID_TAC_SHARED_MODES:
            raise ValueError(
                f"Unsupported tac_shared_mode {tac_shared_mode!r}; expected {VALID_TAC_SHARED_MODES}"
            )
        self.family = family
        self.inner_plugin = inner_plugin
        self.tasks_plan = tasks_plan
        self.prompt_replay_mode = prompt_replay_mode
        self.live_grade = bool(live_grade)
        self.rolling_cleanup = bool(rolling_cleanup)
        # Retained for caller API compatibility; actual enforcement is via
        # `BENCH_SWE_SKIP_BASELINE_PYTEST` exported by `orchestrator.run_benchmark`.
        self.skip_swe_baseline_pytest = bool(skip_swe_baseline_pytest)
        self.tac_shared_mode = tac_shared_mode
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None
        self.simulated_fallback_plugin = simulated_fallback_plugin

        self._cleanup_lock = threading.Lock()
        self._cleaned_workdirs: set[str] = set()

    def _uses_simulated_fallback(self, case_id: str, run_task_id: str | None = None) -> bool:
        """Return True iff this task is a shared-service TAC task under `tac_shared_mode='simulated_fallback'`."""
        if self.family != "tac" or self.tac_shared_mode != "simulated_fallback":
            return False

        if run_task_id is not None and run_task_id in self.tasks_plan:
            plan = self.tasks_plan[run_task_id]
            if isinstance(plan, dict) and plan.get("uses_shared_tac") is not None:
                return bool(plan["uses_shared_tac"])

        try:
            from bench.plugins import _tac_inventory

            is_shared_fn = getattr(_tac_inventory, "is_shared_tac_case", None)
            if callable(is_shared_fn):
                return bool(is_shared_fn(case_id))
            spec = _tac_inventory.get_tac_task_spec(case_id)
            services = spec.get("services") or []
            if any(svc in ("gitlab", "plane") for svc in services):
                return True
            return not bool(spec.get("concurrency_safe", True))
        except Exception:
            return False

    def _get_simulated_fallback_plugin(self) -> BenchmarkPlugin:
        if self.simulated_fallback_plugin is None:
            from bench.replay.orchestrator import ScenarioReplayPlugin

            self.simulated_fallback_plugin = ScenarioReplayPlugin(self.family, self.tasks_plan)
        return self.simulated_fallback_plugin

    def _stage_tac_plane_uuid_oracle(self, workdir: Path) -> bool:
        """Copy `<trace_dir>/tac_plane_uuid_oracles/<workdir.name>.json` into `<workdir>/tac_plane_uuid_oracle.json`."""
        if self.family != "tac" or self.trace_dir is None:
            return False
        oracle_src = self.trace_dir / "tac_plane_uuid_oracles" / f"{workdir.name}.json"
        if not oracle_src.is_file():
            return False
        oracle_dst = workdir / "tac_plane_uuid_oracle.json"
        shutil.copyfile(oracle_src, oracle_dst)
        return True

    def _cleanup_once(
        self,
        case_id: str,
        workdir: Path,
        *,
        run_task_id: str | None = None,
    ) -> dict[str, Any]:
        """Thread-safely invoke cleanup at most once per resolved workdir."""
        wdir = Path(workdir)
        key = str(wdir.resolve())
        with self._cleanup_lock:
            if key in self._cleaned_workdirs:
                return {"cleaned": True, "already_cleaned": True, "family": self.family}
            self._cleaned_workdirs.add(key)

        eff_task_id = run_task_id if run_task_id is not None else wdir.name
        try:
            if self._uses_simulated_fallback(case_id, run_task_id=eff_task_id):
                if self.simulated_fallback_plugin is not None:
                    res = self.simulated_fallback_plugin.cleanup(case_id, wdir)
                    return {
                        **(res if isinstance(res, dict) else {"result": res}),
                        "tac_shared_fallback": True,
                    }
                return {"cleaned": True, "family": self.family, "tac_shared_fallback": True}
            return self.inner_plugin.cleanup(case_id, wdir)
        except Exception:
            with self._cleanup_lock:
                self._cleaned_workdirs.discard(key)
            raise

    def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
        wdir = Path(workdir)
        run_task_id = wdir.name
        if self._uses_simulated_fallback(case_id, run_task_id=run_task_id):
            if self.simulated_fallback_plugin is not None:
                meta = self.simulated_fallback_plugin.prepare(case_id, wdir)
                out = dict(meta) if isinstance(meta, dict) else {"result": meta}
            else:
                wdir.mkdir(parents=True, exist_ok=True)
                out = {"replayed_prepare": True, "family": self.family}
            out["tac_shared_fallback"] = True
            return out

        wdir.mkdir(parents=True, exist_ok=True)
        oracle_staged = self._stage_tac_plane_uuid_oracle(wdir)
        meta = self.inner_plugin.prepare(case_id, wdir)
        if isinstance(meta, dict):
            out = dict(meta)
            out.setdefault("tool_exec_mode", "live")
            if oracle_staged:
                out["tac_plane_uuid_oracle_staged"] = True
            return out
        return {"result": meta, "tool_exec_mode": "live", "tac_plane_uuid_oracle_staged": oracle_staged}

    def run_online(
        self,
        run_task_id: str,
        case_id: str,
        priority: str,
        workdir: Path,
        gateway_url: str,
        timeout_s: float = 1800.0,
    ) -> OnlineRunResult:
        wdir = Path(workdir)
        if self._uses_simulated_fallback(case_id, run_task_id=run_task_id):
            fb = self._get_simulated_fallback_plugin()
            res = fb.run_online(
                run_task_id=run_task_id,
                case_id=case_id,
                priority=priority,
                workdir=wdir,
                gateway_url=gateway_url,
                timeout_s=timeout_s,
            )
            meta = dict(res.metadata) if isinstance(res.metadata, dict) else {}
            meta.update(
                {
                    "replay": True,
                    "tool_exec_mode": "simulated_fallback",
                    "prompt_replay_mode": self.prompt_replay_mode,
                    "live_grade": False,
                    "tac_shared_fallback": True,
                }
            )
            res.metadata = meta
            atomic_write_json(wdir / "online-result.json", res.to_dict())
            return res

        try:
            res = self.inner_plugin.run_online(
                run_task_id=run_task_id,
                case_id=case_id,
                priority=priority,
                workdir=wdir,
                gateway_url=gateway_url,
                timeout_s=timeout_s,
            )
            meta = dict(res.metadata) if isinstance(res.metadata, dict) else {}
            meta.update(
                {
                    "replay": True,
                    "tool_exec_mode": "live",
                    "prompt_replay_mode": self.prompt_replay_mode,
                    "live_grade": self.live_grade,
                }
            )
            res.metadata = meta
            atomic_write_json(wdir / "online-result.json", res.to_dict())
            return res
        finally:
            if self.rolling_cleanup and not self.live_grade:
                try:
                    self._cleanup_once(case_id, wdir, run_task_id=run_task_id)
                except Exception as exc:
                    logger.warning(
                        "Rolling cleanup failed for %s (%s:%s): %s",
                        run_task_id,
                        self.family,
                        case_id,
                        exc,
                    )

    def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
        wdir = Path(workdir)
        used_fb = self._uses_simulated_fallback(case_id, run_task_id=run_task_id)
        if self.live_grade and not used_fb:
            return self.inner_plugin.grade(run_task_id, case_id, wdir)

        plan = self.tasks_plan.get(run_task_id) or {}
        g_raw = plan.get("grade_result") or {}
        online_ok = False
        op = wdir / "online-result.json"
        if op.is_file():
            od = json.loads(op.read_text(encoding="utf-8"))
            online_ok = od.get("status") == "completed"
        now_ns = time.monotonic_ns()
        passed = bool(online_ok and g_raw.get("passed", False))
        if self.live_grade and used_fb:
            grade_mode = "replayed_from_solo_due_to_fallback"
            logger.warning(
                "live_grade=True requested for %s (%s:%s), but task executed via simulated_fallback; "
                "replaying archived solo grade instead of live grading.",
                run_task_id,
                self.family,
                case_id,
            )
        else:
            grade_mode = "replayed_from_solo"
        details: dict[str, Any] = {
            "replayed_from_solo_64k": True,
            "solo_passed": bool(g_raw.get("passed", False)),
            "tool_exec_mode": "simulated_fallback" if used_fb else "live",
            "grade_mode": grade_mode,
        }
        if used_fb:
            details["tac_shared_fallback"] = True
        gres = GradeResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=case_id,
            grade_status="graded" if online_ok else "ungraded",
            score=g_raw.get("score") if online_ok else 0.0,
            passed=passed,
            grade_start_ns=now_ns,
            grade_end_ns=now_ns + 1000,
            details=details,
            error=None if online_ok else "Online replay did not complete",
        )
        atomic_write_json(wdir / "grade-result.json", gres.to_dict())
        return gres

    def cleanup(self, case_id: str, workdir: Path) -> dict[str, Any]:
        wdir = Path(workdir)
        return self._cleanup_once(case_id, wdir, run_task_id=wdir.name)

    def teardown_run(self) -> dict[str, Any]:
        if hasattr(self.inner_plugin, "teardown_run"):
            return self.inner_plugin.teardown_run()
        return {}


__all__ = [
    "LiveToolReplayPluginWrapper",
    "VALID_PROMPT_REPLAY_MODES",
    "VALID_TAC_SHARED_MODES",
]