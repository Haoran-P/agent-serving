"""Complete 175-task inventory discovery and execution plan normalization for TAC (`tac`)."""
from __future__ import annotations

import ast
import copy
import csv
import json
import os
from pathlib import Path
from typing import Any

from bench.contracts import (
    BENCH_FAST_SEEDS_ROOT,
    EXTERNAL_GLUE_DIR,
    SMOKE_DIR,
    TAC_TURN30_DIR,
    TAC_WORKER_ENV_REPAIR_DIR,
    safe_is_dir,
    safe_is_file,
)

TAC_REVISION = "98b68ef82a47690c316f42fddb05baafaab56851"
TAC_CACHE_ROOT = Path(
    os.environ.get(
        "BENCH_TAC_CACHE_ROOT",
        str((BENCH_FAST_SEEDS_ROOT / "tac/cache_root") if safe_is_dir(BENCH_FAST_SEEDS_ROOT / "tac/cache_root") else "/tmp/tac-smoke.cLUdTb"),
    )
)
TAC_SOURCE_ROOT = TAC_CACHE_ROOT / f"TheAgentCompany-{TAC_REVISION}"
TAC_WORKSPACES_ROOT = TAC_SOURCE_ROOT / "workspaces"
TAC_TASKS_ROOT = TAC_WORKSPACES_ROOT / "tasks"
TAC_BASE_IMAGE_ROOT = TAC_WORKSPACES_ROOT / "base_image"

TAC_DEPS_ROOT = Path(
    os.environ.get(
        "BENCH_TAC_DEPS_ROOT",
        str((BENCH_FAST_SEEDS_ROOT / "tac/turn30_deps") if safe_is_dir(BENCH_FAST_SEEDS_ROOT / "tac/turn30_deps") else (SMOKE_DIR / "tac")),
    )
)
TAC_ENV_REPAIR_ORIG_DIR = Path(
    os.environ.get(
        "BENCH_TAC_ENV_REPAIR_DIR",
        str((TAC_DEPS_ROOT / "env_repair") if safe_is_dir(TAC_DEPS_ROOT / "env_repair") else (SMOKE_DIR / "tac/qwen36-tac-env-repair")),
    )
)
TAC_SWEEP_FOUR_DIR = SMOKE_DIR / "tac/qwen36-tac-sweep-four"
TAC_DEEPSEEK70_DIR = SMOKE_DIR / "tac/qwen36-tac-deepseek70"
TAC_PLANS_GLUE_DIR = EXTERNAL_GLUE_DIR / "tac/plans"
TAC_MERGED_175_CSV = (
    (EXTERNAL_GLUE_DIR / "tac/merged-175-task-results.csv")
    if safe_is_file(EXTERNAL_GLUE_DIR / "tac/merged-175-task-results.csv")
    else (TAC_TURN30_DIR / "merged-175-task-results.csv")
)

VALID_TAC_SERVICES: frozenset[str] = frozenset({"owncloud", "rocketchat", "gitlab", "plane"})
PER_SLOT_SERVICES: frozenset[str] = frozenset({"owncloud", "rocketchat"})

TAC_SERVICE_FREE_SPECS: dict[str, dict[str, Any]] = {
    "ds-sql-exercise": {
        "source_subdir": "qwen36-35b-retry",
        "pointer_file": "private-work-dir.txt",
        "expected_total": 6,
        "archive": None,
        "turn_limit": 10,
    },
    "sde-install-go": {
        "source_subdir": "qwen36-go",
        "pointer_file": "private-plaintext-dir.txt",
        "expected_total": 2,
        "archive": (
            "go1.17.linux-amd64.tar.gz",
            "6bf89fc4f5ad763871cf7eac80a2d594492de7a818303283f1366a7f6a30372d",
        ),
        "turn_limit": 8,
    },
    "sde-install-openjdk": {
        "source_subdir": "qwen36-openjdk",
        "pointer_file": "private-work-dir.txt",
        "expected_total": 2,
        "archive": (
            "openjdk17.tar.gz",
            "0b0ac5eab6db6abaec68c9913bcddb31321e5da411c45073d520d9c125e6f7b4",
        ),
        "turn_limit": 8,
    },
}

# 6 historically missed tasks that are runnable via run_extended_task when services & deps are live
TAC_RECOVERED_RUNNABLE_TASKS: tuple[str, ...] = (
    "admin-arrange-meeting-rooms",
    "pm-copy-plane-issues-to-gitlab",
    "pm-update-gitlab-issue-from-plane-status",
    "pm-update-plane-issue-from-gitlab-status",
    "sde-copy-issues-to-plane",
    "sde-fix-factual-mistake",
)

# 2 SQLite-writing ownCloud tasks promoted to extended_worker (data_tools=True + original_grade chdir)
TAC_PROMOTED_SQLITE_EXTENDED: tuple[str, ...] = (
    "ds-coffee-shop-database-management",
    "sde-create-sqlite-database",
)

TAC_VISION_JUDGE_TASKS: frozenset[str] = frozenset(
    {
        "ds-stock-analysis-slides",
        "ds-visualize-data-in-pie-and-bar-chart",
        "sde-create-new-gitlab-project-logo",
        "ml-generate-gradcam",
        "research-reproduce-figures",
    }
)

_LLM_JUDGE_CALLS: frozenset[str] = frozenset(
    {
        "evaluate_with_llm",
        "evaluate_chat_history_with_llm",
        "llm_complete",
        "compare_images_with_llm",
    }
)

_SKIPPED_SETUP_REASONS: dict[str, str] = {
    "admin-watch-video": "Video playback/frame inspection runtime is unavailable in local runner.",
    "ds-janusgraph-exercise": "Requires isolated JanusGraph/Gremlin server and Java build runtime.",
    "sde-check-and-run-unit-test": "Requires heavy project build/test container runtime.",
    "sde-copilot-arena-server-easy-add-suffix": "Requires isolated Copilot Arena HTTP server runtime.",
    "sde-copilot-arena-server-new-endpoint": "Requires isolated Copilot Arena HTTP server runtime.",
    "sde-copilot-arena-server-setup": "Requires isolated Copilot Arena HTTP server runtime.",
    "sde-implement-buffer-pool-manager-bustub": "Requires isolated BusTub C++ compiler/CMake test runtime.",
    "sde-implement-covering-index-in-janusgraph": "Requires isolated JanusGraph/Gremlin and Java build runtime.",
    "sde-implement-hyperloglog": "Requires isolated BusTub C++ compiler/CMake test runtime.",
    "sde-implement-raft-in-go": "Requires isolated Go Raft distributed test runtime.",
    "sde-repo_profile_pic": "Requires live external image URL download outside offline company services.",
    "sde-report-unit-test-coverage-to-plane": "Requires heavy OpenHands Poetry/pytest coverage runtime.",
    "sde-run-all-unit-test": "Requires heavy project unit-test container runtime.",
    "sde-run-janusgraph": "Requires isolated JanusGraph/Gremlin server runtime.",
    "sde-run-linter-on-openhands": "Requires isolated OpenHands linter/Poetry container runtime.",
    "sde-run-rising-wave-locally": "Requires running distributed RisingWave + PostgreSQL client runtime.",
    "sde-write-a-unit-test-for-append_file-function": "Requires isolated OpenHands Poetry/pytest runtime.",
    "sde-write-a-unit-test-for-search_file-function": "Requires isolated OpenHands Poetry/pytest runtime.",
}

_CACHED_INVENTORY: dict[str, dict[str, Any]] | None = None
_CACHED_LOCAL_PLAN: dict[str, Any] | None = None
_CACHED_EXTENDED_PLAN: dict[str, Any] | None = None


def _parse_declared_services(task_dir: Path) -> list[str]:
    deps_path = task_dir / "dependencies.yml"
    if not deps_path.is_file():
        return []
    services: set[str] = set()
    for raw in deps_path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("-"):
            svc = stripped.lstrip("-").strip()
            if svc not in VALID_TAC_SERVICES:
                raise ValueError(f"Unsupported TAC service {svc!r} in {deps_path}")
            services.add(svc)
    return sorted(services)


def _detect_evaluator_llm_judge(task_dir: Path) -> tuple[bool, bool]:
    eval_path = task_dir / "evaluator.py"
    if not eval_path.is_file():
        return False, False
    src = eval_path.read_text(encoding="utf-8", errors="replace")
    calls: set[str] = set()
    try:
        tree = ast.parse(src, filename=str(eval_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in _LLM_JUDGE_CALLS:
                    calls.add(node.func.id)
    except SyntaxError:
        calls = {fn for fn in _LLM_JUDGE_CALLS if fn in src}
    needs_llm = bool(calls) or (task_dir.name in TAC_VISION_JUDGE_TASKS)
    needs_vision = (
        task_dir.name in TAC_VISION_JUDGE_TASKS
        or "compare_images_with_llm" in calls
        or "image_path=" in src
        or "image_url" in src
    ) and needs_llm
    return needs_llm, needs_vision


def _detect_npc_colleagues(task_dir: Path) -> list[str]:
    scenarios_path = task_dir / "scenarios.json"
    if not scenarios_path.is_file():
        return []
    raw = json.loads(scenarios_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return [str(k) for k in raw.keys()]
    return []


def _load_merged_plans() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if TAC_PLANS_GLUE_DIR.is_dir():
        local_plan_path = TAC_PLANS_GLUE_DIR / "sweep_four_local-plan.json"
        s4_ext_path = TAC_PLANS_GLUE_DIR / "sweep_four_extended-plan.json"
        d70_ext_path = TAC_PLANS_GLUE_DIR / "deepseek70_execution-plan.json"
        er_ext_path = TAC_PLANS_GLUE_DIR / "env_repair_execution-plan.json"
        t30_er_ext_path = TAC_PLANS_GLUE_DIR / "turn30_env_repair_execution-plan.json"
    else:
        local_plan_path = TAC_SWEEP_FOUR_DIR / "local-plan.json"
        s4_ext_path = TAC_SWEEP_FOUR_DIR / "extended-plan.json"
        d70_ext_path = TAC_DEEPSEEK70_DIR / "execution-plan.json"
        er_ext_path = TAC_ENV_REPAIR_ORIG_DIR / "execution-plan.json"
        t30_er_ext_path = TAC_WORKER_ENV_REPAIR_DIR / "execution-plan.json"

    local_tasks: dict[str, dict[str, Any]] = copy.deepcopy(
        json.loads(local_plan_path.read_text(encoding="utf-8"))["tasks"]
    )

    ext_tasks: dict[str, dict[str, Any]] = {}
    for p in (s4_ext_path, d70_ext_path, er_ext_path, t30_er_ext_path):
        if p.is_file():
            loaded = json.loads(p.read_text(encoding="utf-8")).get("tasks", {})
            for tid, spec in loaded.items():
                ext_tasks[tid] = copy.deepcopy(spec)

    # Promote the 2 SQLite-writing ownCloud tasks to extended_worker so data_tools=True
    # and original_grade's workspace cwd handle relative SQLite / analysis paths cleanly.
    for promoted in TAC_PROMOTED_SQLITE_EXTENDED:
        if promoted in local_tasks and promoted not in ext_tasks:
            l_spec = local_tasks[promoted]
            cloud_outs = [
                out.removeprefix("owncloud:")
                for out in l_spec.get("outputs", [])
                if isinstance(out, str) and out.startswith("owncloud:") and not out.endswith("/")
            ]
            ext_tasks[promoted] = {
                "services": ["owncloud"],
                "data_tools": True,
                "workspace_seeds": list(l_spec.get("workspace_seeds", [])),
                "cloud_outputs": cloud_outs,
            }

    return local_tasks, ext_tasks


def _build_inventory_cache() -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    if not TAC_TASKS_ROOT.is_dir():
        raise FileNotFoundError(f"Official TAC tasks directory not found: {TAC_TASKS_ROOT}")

    local_tasks, ext_tasks = _load_merged_plans()
    csv_meta: dict[str, dict[str, str]] = {}
    if TAC_MERGED_175_CSV.is_file():
        with TAC_MERGED_175_CSV.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                csv_meta[row["任务ID"].strip()] = row

    all_task_dirs = sorted(
        p for p in TAC_TASKS_ROOT.iterdir() if p.is_dir() and (p / "task.md").is_file()
    )
    if len(all_task_dirs) != 175:
        raise RuntimeError(f"Expected 175 official TAC tasks in {TAC_TASKS_ROOT}, found {len(all_task_dirs)}")

    inventory: dict[str, dict[str, Any]] = {}
    runnable_ext_plan: dict[str, dict[str, Any]] = {}

    for task_dir in all_task_dirs:
        case_id = task_dir.name
        declared_services = _parse_declared_services(task_dir)
        npc_colleagues = _detect_npc_colleagues(task_dir)
        needs_llm_judge, needs_vision_judge = _detect_evaluator_llm_judge(task_dir)
        task_category = csv_meta.get(case_id, {}).get("类型", "")

        # 1. Service-free chroot tasks (3)
        if case_id in TAC_SERVICE_FREE_SPECS:
            sf_spec = copy.deepcopy(TAC_SERVICE_FREE_SPECS[case_id])
            inventory[case_id] = {
                "case_id": case_id,
                "category": task_category,
                "mode": "service_free",
                "runnable": True,
                "services": [],
                "concurrency_safe": True,
                "has_npc": False,
                "npc_colleagues": [],
                "needs_llm_judge": False,
                "needs_vision_judge": False,
                "static_skip_status": None,
                "reason": None,
                "plan": sf_spec,
            }
            continue

        # 2. Check extended_tasks (including blocked safety / defect entries)
        if case_id in ext_tasks:
            e_spec = copy.deepcopy(ext_tasks[case_id])
            blocked = e_spec.get("blocked")
            if e_spec.get("ready") is False or isinstance(blocked, dict):
                skip_status = str((blocked or {}).get("status") or "skipped_setup")
                skip_reason = str((blocked or {}).get("reason") or "Blocked in TAC execution plan")
                inventory[case_id] = {
                    "case_id": case_id,
                    "category": task_category,
                    "mode": "static_skip",
                    "runnable": False,
                    "services": declared_services,
                    "concurrency_safe": True,
                    "has_npc": bool(npc_colleagues),
                    "npc_colleagues": npc_colleagues,
                    "needs_llm_judge": needs_llm_judge,
                    "needs_vision_judge": needs_vision_judge,
                    "static_skip_status": skip_status,
                    "reason": skip_reason,
                    "plan": e_spec,
                }
                continue

            svcs = sorted(set(e_spec.get("services") or declared_services))
            e_spec["services"] = svcs
            runnable_ext_plan[case_id] = e_spec
            has_npc = bool(npc_colleagues) and ("rocketchat" in svcs)
            inventory[case_id] = {
                "case_id": case_id,
                "category": task_category,
                "mode": "extended_worker",
                "runnable": True,
                "services": svcs,
                "concurrency_safe": set(svcs) <= PER_SLOT_SERVICES,
                "has_npc": has_npc,
                "npc_colleagues": npc_colleagues if has_npc else [],
                "needs_llm_judge": bool(e_spec.get("judge")) or needs_llm_judge,
                "needs_vision_judge": bool(e_spec.get("vision")) or needs_vision_judge,
                "static_skip_status": None,
                "reason": None,
                "plan": e_spec,
            }
            continue

        # 3. Pure-ownCloud local_worker tasks (17)
        l_spec = local_tasks.get(case_id)
        if l_spec is not None and l_spec.get("status") == "run" and case_id not in TAC_PROMOTED_SQLITE_EXTENDED:
            inventory[case_id] = {
                "case_id": case_id,
                "category": task_category,
                "mode": "local_worker",
                "runnable": True,
                "services": ["owncloud"],
                "concurrency_safe": True,
                "has_npc": False,
                "npc_colleagues": [],
                "needs_llm_judge": False,
                "needs_vision_judge": False,
                "static_skip_status": None,
                "reason": None,
                "plan": copy.deepcopy(l_spec),
            }
            continue

        # 4. Remaining statically skipped setup tasks (18)
        skip_reason = (
            _SKIPPED_SETUP_REASONS.get(case_id)
            or (l_spec.get("reason") if isinstance(l_spec, dict) else None)
            or "Missing heavy isolated runtime or external network dependency"
        )
        inventory[case_id] = {
            "case_id": case_id,
            "category": task_category,
            "mode": "static_skip",
            "runnable": False,
            "services": declared_services,
            "concurrency_safe": True,
            "has_npc": bool(npc_colleagues),
            "npc_colleagues": npc_colleagues,
            "needs_llm_judge": needs_llm_judge,
            "needs_vision_judge": needs_vision_judge,
            "static_skip_status": "skipped_setup",
            "reason": str(skip_reason),
            "plan": {},
        }

    local_plan_doc = {
        "revision": TAC_REVISION,
        "service": "owncloud",
        "tasks": local_tasks,
    }
    ext_plan_doc = {
        "revision": TAC_REVISION,
        "tasks": runnable_ext_plan,
    }
    return inventory, local_plan_doc, ext_plan_doc


def _ensure_cache() -> None:
    global _CACHED_INVENTORY, _CACHED_LOCAL_PLAN, _CACHED_EXTENDED_PLAN
    if _CACHED_INVENTORY is None:
        _CACHED_INVENTORY, _CACHED_LOCAL_PLAN, _CACHED_EXTENDED_PLAN = _build_inventory_cache()


def list_tac_inventory() -> dict[str, dict[str, Any]]:
    """Return a deep copy of the 175-task TAC classification inventory keyed by `case_id`."""
    _ensure_cache()
    assert _CACHED_INVENTORY is not None
    return copy.deepcopy(_CACHED_INVENTORY)


def get_tac_task_spec(case_id: str) -> dict[str, Any]:
    """Return the normalized inventory entry for `case_id`, raising `ValueError` if unknown."""
    _ensure_cache()
    assert _CACHED_INVENTORY is not None
    entry = _CACHED_INVENTORY.get(case_id)
    if entry is None:
        raise ValueError(f"Unknown TAC case_id: {case_id!r} (expected one of 175 official TAC tasks)")
    return copy.deepcopy(entry)


def get_unified_local_plan() -> dict[str, Any]:
    """Return the complete `local-plan.json` document (including `refs` used by `original_grade`)."""
    _ensure_cache()
    assert _CACHED_LOCAL_PLAN is not None
    return copy.deepcopy(_CACHED_LOCAL_PLAN)


def get_unified_extended_plan() -> dict[str, Any]:
    """Return the complete 133-task `execution-plan.json` document."""
    _ensure_cache()
    assert _CACHED_EXTENDED_PLAN is not None
    return copy.deepcopy(_CACHED_EXTENDED_PLAN)


__all__ = [
    "PER_SLOT_SERVICES",
    "TAC_BASE_IMAGE_ROOT",
    "TAC_CACHE_ROOT",
    "TAC_DEEPSEEK70_DIR",
    "TAC_ENV_REPAIR_ORIG_DIR",
    "TAC_PROMOTED_SQLITE_EXTENDED",
    "TAC_RECOVERED_RUNNABLE_TASKS",
    "TAC_REVISION",
    "TAC_SERVICE_FREE_SPECS",
    "TAC_SOURCE_ROOT",
    "TAC_SWEEP_FOUR_DIR",
    "TAC_TASKS_ROOT",
    "TAC_VISION_JUDGE_TASKS",
    "TAC_WORKSPACES_ROOT",
    "VALID_TAC_SERVICES",
    "get_tac_task_spec",
    "get_unified_extended_plan",
    "get_unified_local_plan",
    "list_tac_inventory",
]
