#!/usr/bin/env python3
"""Universal Fail-Fast L2 Policy Replay Wrapper for `replays/qwen3.6/policy`.

Preserves L1 repo 100% READONLY while supporting pluggable kernel scheduler shims
(`POLICY_KERNEL_SHIM_DIR`) on `VllmEngineAdapter` with ZERO silent `getattr(..., None)` fallbacks.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import runpy
import sys

REPO_ROOT = Path(
    os.environ.get(
        "REPO_ROOT",
        "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/hot_bench/repos/agent_serving_benchmark",
    )
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

POLICY_ROOT = Path(__file__).resolve().parent.parent
if str(POLICY_ROOT) not in sys.path:
    sys.path.insert(0, str(POLICY_ROOT))

_MIN_CHAT_TIMEOUT_S = float(os.environ.get("BENCH_M3P_CHAT_TIMEOUT_S", "1800.0"))
_MIN_CHAT_TIMEOUT_INT = int(_MIN_CHAT_TIMEOUT_S)

# 1. Patch HotpotQA 300.0s `request_timeout_s` clamp in `_online_config.json`
import bench.plugins.hotpotqa_plugin as _hp_mod  # noqa: E402

_ORIG_HP_ATOMIC_WRITE_JSON = _hp_mod.atomic_write_json


def _patched_hp_atomic_write_json(path, payload):
    if isinstance(payload, dict) and "request_timeout_s" in payload and "lats_config" in payload:
        cur = float(payload["request_timeout_s"])
        if cur <= 300.5:
            payload = dict(payload)
            payload["request_timeout_s"] = max(cur, _MIN_CHAT_TIMEOUT_S)
    return _ORIG_HP_ATOMIC_WRITE_JSON(path, payload)


_hp_mod.atomic_write_json = _patched_hp_atomic_write_json

# 2. Unlock Tau 600s `step_timeout_s` clamp in `bench.plugins.tau_plugin` -> 1800s floor
import bench.plugins.tau_plugin as _tau_mod  # noqa: E402


def _patched_compute_tau_timeouts(timeout_s: float) -> tuple[int, int]:
    ceil_s = int(math.ceil(timeout_s))
    step_timeout_s = max(_MIN_CHAT_TIMEOUT_INT, min(3600, ceil_s))
    sim_timeout_s = max(_MIN_CHAT_TIMEOUT_INT, ceil_s)
    return step_timeout_s, sim_timeout_s


_tau_mod._compute_tau_timeouts = _patched_compute_tau_timeouts

# 3. Raise EngineManager TP=1 startup_timeout_s floor to 2700.0s
import bench.harness.engine_manager as _em_mod  # noqa: E402

_ORIG_EM_INIT = _em_mod.EngineManager.__init__
_MIN_STARTUP_TIMEOUT_S = float(os.environ.get("BENCH_ENGINE_STARTUP_TIMEOUT_S", "2700.0"))


def _patched_em_init(self, *args, **kwargs):
    _ORIG_EM_INIT(self, *args, **kwargs)
    if float(getattr(self, "startup_timeout_s", 0.0)) < _MIN_STARTUP_TIMEOUT_S:
        self.startup_timeout_s = _MIN_STARTUP_TIMEOUT_S


_em_mod.EngineManager.__init__ = _patched_em_init

# 4. Fail-Fast Kernel Scheduler Shim Injection on `VllmEngineAdapter` (Gate 1)
_KERNEL_SHIM_DIR = os.environ.get("POLICY_KERNEL_SHIM_DIR", "").strip()
if _KERNEL_SHIM_DIR:
    import bench.harness.adapters.base as _base_adp

    if not hasattr(_base_adp, "VllmEngineAdapter"):
        raise RuntimeError(
            "[POLICY-WRAPPER-CRITICAL] VllmEngineAdapter not found in bench.harness.adapters.base!"
        )
    _VLLM_ADP_CLS = _base_adp.VllmEngineAdapter
    _SHIM_SITE = Path(_KERNEL_SHIM_DIR) / "sitecustomize.py"
    if not _SHIM_SITE.is_file():
        raise RuntimeError(f"[POLICY-WRAPPER-CRITICAL] Missing kernel shim sitecustomize.py: {_SHIM_SITE}")

    _ORIG_VLLM_BUILD = _VLLM_ADP_CLS.build_launch_cmd_and_env
    _M3P_SHIM_FILE = str(Path(__file__).resolve().parent / "m3p_sitecustomize/sitecustomize.py")

    def _patched_vllm_build_launch(self, mgr, http_trace, batch_trace):
        cmd, env = _ORIG_VLLM_BUILD(self, mgr, http_trace, batch_trace)
        cur_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{_KERNEL_SHIM_DIR}:{POLICY_ROOT}:{cur_pp}" if cur_pp else f"{_KERNEL_SHIM_DIR}:{POLICY_ROOT}"
        env["POLICY_M3P_SHIM_FILE"] = _M3P_SHIM_FILE
        for _k, _v in os.environ.items():
            if _k.startswith(("DURU_", "POLICY_", "JITSERVE_")):
                env[_k] = _v
        print(
            f"[POLICY-WRAPPER] Injected {_KERNEL_SHIM_DIR} at PYTHONPATH[0] on {_VLLM_ADP_CLS.__name__} "
            f"(DURU_VLLM_KERNEL_SCHED={env.get('DURU_VLLM_KERNEL_SCHED','0')}, "
            f"PROOF={env.get('DURU_RUNTIME_PROOF_PATH','')})",
            flush=True,
        )
        return cmd, env

    _VLLM_ADP_CLS.build_launch_cmd_and_env = _patched_vllm_build_launch

# 5. Strict L2 audit check on incomplete_or_failed_requests & unattributed_worker_request_ids
import bench.replay.orchestrator as _orch_mod  # noqa: E402

_ORIG_VALIDATE_REPLAY_AUDITS = _orch_mod.validate_replay_audits


def _strict_validate_replay_audits(*args, **kwargs):
    res = _ORIG_VALIDATE_REPLAY_AUDITS(*args, **kwargs)
    data_audit = kwargs.get("data_audit") or {}
    engine_name = kwargs.get("engine", "unknown")
    scen_name = kwargs.get("scenario", "UNKNOWN")
    incomplete = data_audit.get("incomplete_or_failed_requests") or []
    if len(incomplete) != 0:
        raise RuntimeError(
            f"[{engine_name}/{scen_name}] Strict L2 Audit failed: "
            f"{len(incomplete)} incomplete_or_failed_requests: {incomplete[:5]}"
        )
    unattr = data_audit.get("unattributed_worker_request_ids") or []
    if len(unattr) != 0:
        raise RuntimeError(
            f"[{engine_name}/{scen_name}] Strict L2 Audit failed: "
            f"{len(unattr)} unattributed_worker_request_ids: {unattr[:5]}"
        )
    if data_audit.get("prometheus_counter_match") is False:
        raise RuntimeError(
            f"[{engine_name}/{scen_name}] Strict L2 Audit failed: prometheus_counter_match is False"
        )
    return res


_orch_mod.validate_replay_audits = _strict_validate_replay_audits

AUTHORITATIVE_RUNNER = REPO_ROOT / "scripts/run_multi_engine_scenario_replay.py"
if __name__ == "__main__":
    sys.argv[0] = str(AUTHORITATIVE_RUNNER)
    runpy.run_path(str(AUTHORITATIVE_RUNNER), run_name="__main__")
