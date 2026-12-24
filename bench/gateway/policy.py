"""Scheduling policy implementations and dynamic loader for Layer 2 Gateway."""
from __future__ import annotations

import importlib
import inspect
import json
import os
from pathlib import Path
from typing import Any

from bench.contracts import GatewayRequestRecord, SchedulerPolicy, TaskContext

POLICY_CONFIG_ENV_VAR = "BENCH_POLICY_CONFIG"


class NoOpPolicy(SchedulerPolicy):
    """Zero-delay pass-through scheduling policy (Baseline Milestone)."""

    async def on_task_start(self, ctx: TaskContext) -> None:
        return None

    async def before_llm_request(
        self,
        ctx: TaskContext,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        return payload, headers

    async def after_llm_response(self, ctx: TaskContext, record: GatewayRequestRecord) -> None:
        return None

    async def on_task_end(self, ctx: TaskContext, status: str) -> None:
        return None


def parse_policy_config(raw: dict[str, Any] | str | Path | None) -> dict[str, Any]:
    """Parse policy hyperparameters from a dict, inline JSON string, or path to a `.json` file."""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, Path):
        data = json.loads(raw.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Policy config file {str(raw)!r} must contain a JSON object, got {type(data).__name__}.")
        return data

    text = str(raw).strip()
    if not text:
        return {}
    if not text.startswith("{"):
        cand_path = Path(text)
        if cand_path.is_file():
            data = json.loads(cand_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"Policy config file {text!r} must contain a JSON object, got {type(data).__name__}.")
            return data

    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Policy config must be a JSON object (dict), got {type(data).__name__}.")
    return data


def _instantiate_with_config(target: Any, cfg: dict[str, Any]) -> Any:
    """Instantiate a SchedulerPolicy class or factory callable with optional config dict."""
    if not cfg:
        return target()

    try:
        sig = inspect.signature(target)
        params = [
            p
            for p in sig.parameters.values()
            if p.name != "self"
            and p.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
                inspect.Parameter.VAR_KEYWORD,
            )
        ]
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        named = {p.name for p in params if p.kind != inspect.Parameter.VAR_KEYWORD}
        if has_var_kw or (cfg and set(cfg.keys()).issubset(named)):
            return target(**cfg)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.name != "self"
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(pos_params) == 1 and set(cfg.keys()) != {pos_params[0].name}:
            return target(cfg)
    except (ValueError, TypeError):
        pass

    try:
        return target(**cfg)
    except TypeError:
        return target(cfg)


def load_policy(
    spec: str = "noop",
    config: dict[str, Any] | str | Path | None = None,
) -> SchedulerPolicy:
    """Load a SchedulerPolicy by short name ('noop') or 'pkg.module:ClassName' with optional hyperparameters."""
    cfg = (
        parse_policy_config(config)
        if config is not None
        else parse_policy_config(os.environ.get(POLICY_CONFIG_ENV_VAR))
    )

    normalized = (spec or "").strip()
    if not normalized or normalized.lower() == "noop":
        inst = NoOpPolicy()
        inst.policy_config = cfg  # type: ignore[attr-defined]
        return inst

    if ":" not in normalized:
        raise ValueError(
            f"Invalid policy spec {spec!r}. Expected 'noop' or 'pkg.module:ClassName'."
        )

    module_name, attr_name = normalized.split(":", 1)
    if not module_name or not attr_name:
        raise ValueError(
            f"Invalid policy spec {spec!r}. Both module path and class name are required."
        )

    module = importlib.import_module(module_name)
    try:
        target = getattr(module, attr_name)
    except AttributeError as exc:
        raise ValueError(
            f"Policy attribute {attr_name!r} not found in module {module_name!r}."
        ) from exc

    if isinstance(target, SchedulerPolicy):
        if not hasattr(target, "policy_config"):
            target.policy_config = cfg  # type: ignore[attr-defined]
        return target

    if isinstance(target, type) and issubclass(target, SchedulerPolicy):
        instance = _instantiate_with_config(target, cfg)
        if not hasattr(instance, "policy_config"):
            instance.policy_config = cfg  # type: ignore[attr-defined]
        return instance

    if callable(target):
        instance = _instantiate_with_config(target, cfg)
        if isinstance(instance, SchedulerPolicy):
            if not hasattr(instance, "policy_config"):
                instance.policy_config = cfg  # type: ignore[attr-defined]
            return instance

    raise TypeError(
        f"Loaded object {target!r} from {spec!r} is not a SchedulerPolicy subclass or instance."
    )
