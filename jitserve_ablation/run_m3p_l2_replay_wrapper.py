#!/usr/bin/env python3
"""Non-invasive Universal L2 replay wrapper around `scripts/run_multi_engine_scenario_replay.py`.
Preserves L1 repo 100% READONLY & clean git status.

When `JITSERVE_VLLM_KERNEL_SCHED=1`, prepends `jitserve_vllm_shim` at index 0 of the `vLLM`
subprocess `PYTHONPATH` (ahead of L1 `bench/probes/vllm_shim`) on `VllmEngineAdapter` so
`vllm.v1.core.sched.scheduler.Scheduler.schedule` executes `JITServe §4.2 & §5` kernel-level
`GMAX` scheduling (`gmax_window=32`, `Algorithm 1` input-length grouping, and Step-50 recheck)
while chaining `bench/probes/vllm_shim/sitecustomize.py` (`100%` `replay_moe` audit preservation).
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

# 3b. Mandatory `JITServe §4.2 & §5` `vLLM V1` kernel iteration-step scheduler shim (`P0-01` fixed: `VllmEngineAdapter`)
if os.environ.get("JITSERVE_VLLM_KERNEL_SCHED", "0") == "1":
    import bench.harness.adapters.base as _base_adp

    _VLLM_ADP_CLS = getattr(_base_adp, "VllmEngineAdapter", None) or getattr(_base_adp, "VllmAdapter", None)
    if _VLLM_ADP_CLS is None:
        raise RuntimeError(
            "[JITSERVE-CRITICAL] Neither VllmEngineAdapter nor VllmAdapter found in bench.harness.adapters.base!"
        )
    _ORIG_VLLM_BUILD = _VLLM_ADP_CLS.build_launch_cmd_and_env
    _KERNEL_SHIM_DIR = str(Path(__file__).resolve().parent / "jitserve_vllm_shim")
    if not (Path(_KERNEL_SHIM_DIR) / "sitecustomize.py").is_file():
        raise RuntimeError(f"[JITSERVE-CRITICAL] Missing kernel shim sitecustomize.py in {_KERNEL_SHIM_DIR}")

    def _patched_vllm_build_launch(self, mgr, http_trace, batch_trace):
        cmd, env = _ORIG_VLLM_BUILD(self, mgr, http_trace, batch_trace)
        cur_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{_KERNEL_SHIM_DIR}:{cur_pp}" if cur_pp else _KERNEL_SHIM_DIR
        env["JITSERVE_VLLM_KERNEL_SCHED"] = "1"
        for _k in ("JITSERVE_ABL_NO_CLIFF", "JITSERVE_ABL_NO_GROUP", "JITSERVE_KERNEL_PROOF_PATH"):
            if _k in os.environ:
                env[_k] = os.environ[_k]
        print(
            f"[JITSERVE-WRAPPER] Prepended {_KERNEL_SHIM_DIR} at PYTHONPATH[0] on {_VLLM_ADP_CLS.__name__} "
            f"(NO_CLIFF={env.get('JITSERVE_ABL_NO_CLIFF','0')}, NO_GROUP={env.get('JITSERVE_ABL_NO_GROUP','0')}, "
            f"PROOF={env.get('JITSERVE_KERNEL_PROOF_PATH','')})",
            flush=True,
        )
        return cmd, env

    _VLLM_ADP_CLS.build_launch_cmd_and_env = _patched_vllm_build_launch

# 4. Strict L2 audit check on incomplete_or_failed_requests & unattributed_worker_request_ids
import bench.replay.orchestrator as _orch_mod  # noqa: E402

_ORIG_VALIDATE_REPLAY_AUDITS = _orch_mod.validate_replay_audits


def _strict_validate_replay_audits(*args, **kwargs):
    res = _ORIG_VALIDATE_REPLAY_AUDITS(*args, **kwargs)
    data_audit = kwargs.get("data_audit") or {}
    engine_name = kwargs.get("engine", "unknown")
    scen_name = kwargs.get("scenario", "M3")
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
