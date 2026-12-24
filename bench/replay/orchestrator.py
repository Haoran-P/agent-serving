"""Multi-Engine (`vllm`, `sglang`, `lmdeploy`, `trtllm`) M0–M6 Trajectory Replay Orchestrator.

Replays frozen `Qwen3.6-35B-A3B` 64K trajectories (`replay_non_moe` or `replay_moe`) under
arbitrary Poisson / shock arrival streams across all four engines while locking the frozen
`vLLM 0.34.0` solo latency $T_{\\text{solo}}^{\\text{ref}}$ as the unified slowdown denominator.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Sequence

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.contracts import (
    DEFAULT_ENGINE,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_PATH,
    FILE_DATA_AUDIT_JSON,
    FILE_RUN_CONFIG_JSON,
    SOLO_PROFILES_PATH,
    SUPPORTED_ENGINES,
    ArrivalRow,
    BenchmarkPlugin,
    GradeResult,
    OnlineRunResult,
    atomic_write_json,
)
from bench.gateway.policy import POLICY_CONFIG_ENV_VAR, parse_policy_config
from bench.harness.orchestrator import run_benchmark
from bench.harness.scenario_builder import (
    DEFAULT_SCENARIO_DURATIONS_S,
    build_scenario_arrivals,
    read_arrivals_csv,
)

SEC_NS = 1_000_000_000
logger = logging.getLogger(__name__)
VALID_TOOL_EXEC_MODES: tuple[str, ...] = ("simulated", "live")
VALID_PROMPT_REPLAY_MODES: tuple[str, ...] = ("override", "live")
VALID_TAC_SHARED_MODES: tuple[str, ...] = ("live", "simulated_fallback")
DEFAULT_TRAJ_ROOT = Path(
    "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/trajectories_v034_qwen36_64k"
)


def resolve_companion_arrivals_meta(arrivals_csv: Path) -> tuple[dict[str, Any], Path | None]:
    """Locate and parse `<stem>_meta.json` or `arrivals_meta.json` adjacent to an external `arrivals.csv`."""
    csv_path = Path(arrivals_csv)
    candidates = [
        csv_path.parent / f"{csv_path.stem}_meta.json",
        csv_path.parent / "arrivals_meta.json",
    ]
    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if cand.is_file():
            data = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data, cand
    return {}, None


def export_replay_artifacts(run_dir: Path, export_dir: Path, *, keep_raw_traces: bool = False) -> list[str]:
    """Atomically copy standard replay artifacts (and optional raw JSONL traces) to `export_dir`."""
    export_dir.mkdir(parents=True, exist_ok=True)
    filenames = [
        "arrivals.csv",
        "arrivals_meta.json",
        "run-config.json",
        "run-device.json",
        "run-start.json",
        "run-end.json",
        "metrics-initial.prom",
        "metrics-final.prom",
        "data-path-audit.json",
        "slo-evaluation.json",
        "multi-engine-replay-summary.json",
        "gateway-replay-router-stats.json",
        "monitor_window.json",
        "benchmark-tasks.csv",
        "bottleneck-analysis.json",
        "SUMMARY.md",
        "SWEEP_REPORT.md",
        "waveform.html",
    ]
    if keep_raw_traces:
        filenames.extend(
            [
                "gpu-worker-steps.jsonl",
                "gateway-requests.jsonl",
                "http-requests.jsonl",
                "engine-samples.jsonl",
                "gpu-samples.jsonl",
            ]
        )
    copied: list[str] = []
    for fname in filenames:
        src = run_dir / fname
        if src.is_file():
            tmp = export_dir / f".tmp_{fname}.{os.getpid()}"
            shutil.copyfile(src, tmp)
            tmp.replace(export_dir / fname)
            copied.append(fname)
    return copied


def collect_git_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Capture authoritative L1 repository branch, commit SHA, and working-tree cleanliness."""
    info: dict[str, Any] = {"repo_root": str(repo_root), "branch": "unknown", "commit_short": "unknown", "commit_full": "unknown", "dirty": False}
    git_dir = repo_root / ".git"
    if not git_dir.exists():
        return info
    try:
        env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
        br = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"], env=env, text=True, timeout=5).strip()
        full_sha = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], env=env, text=True, timeout=5).strip()
        dirty_out = subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"], env=env, text=True, timeout=5).strip()
        info.update({"branch": br, "commit_short": full_sha[:7], "commit_full": full_sha, "dirty": bool(dirty_out)})
    except Exception:
        pass
    return info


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


class ScenarioReplayPlugin(BenchmarkPlugin):
    """Replays exact recorded task DAG G + tool delays D + HTTP payloads against Layer 2 Gateway."""

    def __init__(self, family: str, tasks_plan: dict[str, Any]) -> None:
        self.family = family
        self.tasks_plan = tasks_plan

    def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
        workdir.mkdir(parents=True, exist_ok=True)
        return {"replayed_prepare": True, "family": self.family}

    def run_online(
        self,
        run_task_id: str,
        case_id: str,
        priority: str,
        workdir: Path,
        gateway_url: str,
        timeout_s: float = 900.0,
    ) -> OnlineRunResult:
        plan = self.tasks_plan[run_task_id]
        return asyncio.run(
            self._run_task_dag(run_task_id, case_id, priority, workdir, gateway_url, timeout_s, plan)
        )

    async def _run_task_dag(
        self,
        run_task_id: str,
        case_id: str,
        priority: str,
        workdir: Path,
        gateway_url: str,
        timeout_s: float,
        plan: dict[str, Any],
    ) -> OnlineRunResult:
        online_start_ns = time.monotonic_ns()
        pre_agent_ns = int(plan.get("pre_agent_delay_ns") or 0)
        if pre_agent_ns > 0:
            await _sleep_ns_async(pre_agent_ns)
        agent_start_ns = time.monotonic_ns()

        turns = plan["turns"]
        n_turns = len(turns)
        done_events = [asyncio.Event() for _ in range(n_turns)]
        req_records: list[dict[str, Any] | None] = [None] * n_turns
        tool_records: list[dict[str, Any]] = []

        url = f"{gateway_url.rstrip('/')}/v1/chat/completions"
        limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
        http_timeout = httpx.Timeout(connect=30.0, read=timeout_s, write=120.0, pool=timeout_s)

        final_status = str(plan.get("live_status") or "completed")
        err_msg: str | None = None

        try:
            async with httpx.AsyncClient(timeout=http_timeout, trust_env=False, limits=limits) as client:

                async def _exec_turn(idx: int, tinfo: dict[str, Any]) -> None:
                    pred_indices = tinfo.get("pred_indices")
                    if pred_indices is None:
                        p_single = int(tinfo.get("pred_idx", -1))
                        pred_indices = [p_single] if p_single >= 0 else []
                    if pred_indices:
                        await asyncio.gather(*(done_events[int(p)].wait() for p in pred_indices))

                    delay_ns = int(tinfo["delay_ns"])
                    if delay_ns > 0:
                        tw_start = time.monotonic_ns()
                        await _sleep_ns_async(delay_ns)
                        tw_end = time.monotonic_ns()
                        if pred_indices:
                            tool_records.append(
                                {
                                    "turn": idx,
                                    "start_ns": tw_start,
                                    "end_ns": tw_end,
                                    "simulated_tool_wait": True,
                                }
                            )

                    headers = {
                        "Content-Type": "application/json",
                        "X-Task-Id": run_task_id,
                        "X-Task-Priority": priority,
                        "X-Task-Role": str(tinfo["role"]),
                        "X-Request-Id": str(tinfo["x_request_id"]),
                    }
                    raw_bytes = tinfo["raw_body"].encode("utf-8")
                    req_start_ns = time.monotonic_ns()
                    first_tok_ns: int | None = None
                    resp_rid = tinfo["request_id"]
                    server_metrics = None
                    resp_prompt_toks: int | None = None
                    resp_comp_toks: int | None = None

                    if tinfo["streamed"]:
                        async with client.stream("POST", url, content=raw_bytes, headers=headers) as resp:
                            status_code = resp.status_code
                            if status_code != 200:
                                b_err = (await resp.aread()).decode("utf-8", errors="replace")
                                raise RuntimeError(f"Replay HTTP {status_code}: {b_err[:240]}")
                            async for line in resp.aiter_lines():
                                s = line.strip()
                                if not s.startswith("data:"):
                                    continue
                                payload_s = s[5:].strip()
                                if payload_s == "[DONE]":
                                    continue
                                try:
                                    chunk = json.loads(payload_s)
                                except Exception:
                                    continue
                                if chunk.get("id"):
                                    resp_rid = chunk["id"]
                                if chunk.get("metrics") is not None:
                                    server_metrics = chunk["metrics"]
                                usage_d = chunk.get("usage")
                                if isinstance(usage_d, dict):
                                    if usage_d.get("prompt_tokens") is not None:
                                        resp_prompt_toks = int(usage_d["prompt_tokens"])
                                    if usage_d.get("completion_tokens") is not None:
                                        resp_comp_toks = int(usage_d["completion_tokens"])
                                if first_tok_ns is None:
                                    for ch in chunk.get("choices") or []:
                                        delta = ch.get("delta") or {}
                                        if any(
                                            delta.get(k)
                                            for k in ("content", "reasoning", "reasoning_content", "tool_calls")
                                        ):
                                            first_tok_ns = time.monotonic_ns()
                                            break
                    else:
                        resp = await client.post(url, content=raw_bytes, headers=headers)
                        status_code = resp.status_code
                        if status_code != 200:
                            raise RuntimeError(f"Replay HTTP {status_code}: {resp.text[:240]}")
                        data = resp.json()
                        if data.get("id"):
                            resp_rid = data["id"]
                        server_metrics = data.get("metrics")
                        usage_d = data.get("usage")
                        if isinstance(usage_d, dict):
                            if usage_d.get("prompt_tokens") is not None:
                                resp_prompt_toks = int(usage_d["prompt_tokens"])
                            if usage_d.get("completion_tokens") is not None:
                                resp_comp_toks = int(usage_d["completion_tokens"])

                    req_end_ns = time.monotonic_ns()
                    req_records[idx] = {
                        "request_id": resp_rid,
                        "role": tinfo["role"],
                        "turn": int(tinfo["turn_idx"]),
                        "start_ns": req_start_ns,
                        "end_ns": req_end_ns,
                        "input_tokens": resp_prompt_toks if resp_prompt_toks is not None else int(tinfo["prompt_tokens"]),
                        "output_tokens": resp_comp_toks if resp_comp_toks is not None else int(tinfo["completion_tokens"]),
                        "first_token_ns": first_tok_ns,
                        "server_metrics": server_metrics,
                        "status": "completed",
                    }
                    done_events[idx].set()

                await asyncio.wait_for(
                    asyncio.gather(*(_exec_turn(i, t) for i, t in enumerate(turns))),
                    timeout=timeout_s,
                )

            post_ns = int(plan.get("post_delay_ns") or 0)
            if post_ns > 0:
                tw_s = time.monotonic_ns()
                await _sleep_ns_async(post_ns)
                tw_e = time.monotonic_ns()
                tool_records.append(
                    {"turn": n_turns + 1, "start_ns": tw_s, "end_ns": tw_e, "simulated_tool_wait": True}
                )
        except (asyncio.TimeoutError, httpx.TimeoutException) as t_exc:
            final_status = "timeout"
            err_msg = f"ReplayTimeout: {t_exc}"
        except Exception as exc:
            final_status = "error"
            err_msg = f"{type(exc).__name__}: {exc}"

        agent_end_ns = time.monotonic_ns()
        post_online_ns = int(plan.get("post_agent_online_delay_ns") or 0)
        if final_status == "completed" and post_online_ns > 0:
            await _sleep_ns_async(post_online_ns)
        online_end_ns = time.monotonic_ns()

        res = OnlineRunResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=case_id,
            priority=priority,
            status=final_status,
            online_start_ns=online_start_ns,
            agent_start_ns=agent_start_ns,
            agent_end_ns=agent_end_ns,
            online_end_ns=online_end_ns,
            requests=[r for r in req_records if r is not None],
            tools=tool_records,
            events=[],
            tools_complete=bool(final_status == "completed" and plan.get("tools_complete", True)),
            error=err_msg,
            metadata={"replay": True},
        )
        atomic_write_json(workdir / "online-result.json", res.to_dict())
        return res

    def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
        g_raw = self.tasks_plan[run_task_id]["grade_result"] or {}
        online_ok = False
        op = workdir / "online-result.json"
        if op.is_file():
            od = json.loads(op.read_text(encoding="utf-8"))
            online_ok = od.get("status") == "completed"
        now_ns = time.monotonic_ns()
        passed = bool(online_ok and g_raw.get("passed", False))
        gres = GradeResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=case_id,
            grade_status="graded" if online_ok else "ungraded",
            score=g_raw.get("score") if online_ok else 0.0,
            passed=passed,
            grade_start_ns=now_ns,
            grade_end_ns=now_ns + 1000,
            details={"replayed_from_solo_64k": True, "solo_passed": bool(g_raw.get("passed", False))},
            error=None if online_ok else "Online replay did not complete",
        )
        atomic_write_json(workdir / "grade-result.json", gres.to_dict())
        return gres


def _mismatch_count(val: Any) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, int):
        return val
    return len(val)


def validate_replay_audits(
    *,
    engine: str,
    scenario: str,
    replay_mode: str,
    prompt_replay_mode: str,
    data_audit: dict[str, Any],
    worker_audit: dict[str, Any],
    max_moe_fallback_rate: float | None = None,
    router_stats: dict[str, Any] | None = None,
    expected_turns: int | None = None,
    expected_output_tokens: int | None = None,
    require_router_stats: bool = False,
    requests_http200: int | None = None,
    allow_unmatched_tokens: bool = False,
    allow_unconsumed_turns: bool = False,
) -> dict[str, Any]:
    """Validate Data-Path conservation audit, Engine Worker replay audit, and router stats across override/live modes."""
    if prompt_replay_mode not in VALID_PROMPT_REPLAY_MODES:
        raise ValueError(
            f"Unsupported prompt_replay_mode {prompt_replay_mode!r}; expected {VALID_PROMPT_REPLAY_MODES}"
        )

    for req_key in (
        "audit_passed",
        "privacy_boundary_verified",
        "three_way_id_match_http200",
        "token_usage_match_http200",
    ):
        if data_audit.get(req_key) is not True:
            raise RuntimeError(f"[{engine}/{scenario}] Data-Path Audit failed on {req_key}: {data_audit}")

    da_engine = data_audit.get("engine")
    if da_engine:
        from bench.harness.adapters.base import get_engine_adapter

        try:
            expects_worker = bool(get_engine_adapter(str(da_engine)).capabilities.has_worker_steps)
        except Exception:
            expects_worker = str(da_engine) in SUPPORTED_ENGINES
        if expects_worker and data_audit.get("audit_mode") != "4-way":
            raise RuntimeError(
                f"[{engine}/{scenario}] Expected audit_mode='4-way' for engine={da_engine!r} "
                f"(has_worker_steps=True), got {data_audit.get('audit_mode')!r}: {data_audit}"
            )
    if data_audit.get("audit_mode") == "4-way" and data_audit.get("four_way_id_match_http200") is not True:
        raise RuntimeError(f"[{engine}/{scenario}] 4-Way ID match failed: {data_audit}")

    if prompt_replay_mode == "override":
        if "token_drift_mismatches" in worker_audit and worker_audit["token_drift_mismatches"] is None:
            raise RuntimeError(f"[{engine}/{scenario}] Worker token_drift_mismatches is None: {worker_audit}")
        if _mismatch_count(worker_audit.get("token_drift_mismatches") or []) != 0:
            raise RuntimeError(f"[{engine}/{scenario}] Worker token_drift_mismatches != 0: {worker_audit}")
        if "output_token_drift_mismatches" in worker_audit:
            raw_otdm = worker_audit["output_token_drift_mismatches"]
            if raw_otdm is None:
                raise RuntimeError(f"[{engine}/{scenario}] Worker output_token_drift_mismatches is None: {worker_audit}")
            if _mismatch_count(raw_otdm) != 0:
                raise RuntimeError(f"[{engine}/{scenario}] Worker output_token_drift_mismatches != 0: {worker_audit}")
    else:
        if "output_token_drift_mismatches" in worker_audit:
            output_mismatches = worker_audit["output_token_drift_mismatches"]
            if output_mismatches is None:
                raise RuntimeError(
                    f"[{engine}/{scenario}] Worker output_token_drift_mismatches is None in live mode: {worker_audit}"
                )
        else:
            output_mismatches = worker_audit.get("token_drift_mismatches")
            if output_mismatches is None:
                raise RuntimeError(
                    f"[{engine}/{scenario}] Worker missing output_token_drift_mismatches in live mode: {worker_audit}"
                )
        if _mismatch_count(output_mismatches) != 0:
            raise RuntimeError(f"[{engine}/{scenario}] Worker output_token_drift_mismatches != 0: {worker_audit}")

    moe_steps_raw = int(worker_audit.get("replay_moe_steps") or 0)
    if replay_mode == "replay_moe" and moe_steps_raw <= 0:
        raise RuntimeError(
            f"[{engine}/{scenario}] Worker replay_moe_steps={moe_steps_raw} must be > 0 in replay_moe mode: {worker_audit}"
        )

    unmatched_toks = int(worker_audit.get("replay_moe_unmatched_tokens") or 0)
    if unmatched_toks > 0 and not allow_unmatched_tokens:
        raise RuntimeError(
            f"[{engine}/{scenario}] Worker replay_moe_unmatched_tokens={unmatched_toks} > 0: {worker_audit}"
        )

    overrun_toks = int(worker_audit.get("output_overrun_tokens") or 0)
    if overrun_toks > 0:
        raise RuntimeError(
            f"[{engine}/{scenario}] Worker output_overrun_tokens={overrun_toks} > 0: {worker_audit}"
        )

    fb_rows = int(worker_audit.get("replay_moe_fallback_rows") or 0)
    eff_max_fb = 0.0 if max_moe_fallback_rate is None else float(max_moe_fallback_rate)
    if fb_rows > 0:
        if eff_max_fb <= 0.0:
            raise RuntimeError(
                f"[{engine}/{scenario}] Worker replay_moe_fallback_rows={fb_rows} exceeds allowed rate {eff_max_fb}: {worker_audit}"
            )
        raw_total_toks = worker_audit.get("replay_moe_total_tokens")
        total_toks = int(raw_total_toks) if raw_total_toks is not None else 0
        if total_toks > 0:
            if (fb_rows / total_toks) > eff_max_fb:
                raise RuntimeError(
                    f"[{engine}/{scenario}] Worker replay_moe_fallback_rows={fb_rows} / replay_moe_total_tokens={total_toks} "
                    f"({fb_rows / total_toks:.6f}) exceeds allowed rate {eff_max_fb}: {worker_audit}"
                )
        else:
            raise RuntimeError(
                f"[{engine}/{scenario}] Worker replay_moe_total_tokens missing/<=0 ({raw_total_toks!r}) "
                f"while replay_moe_fallback_rows={fb_rows} > 0 (max_moe_fallback_rate={eff_max_fb}); "
                f"cannot verify token-level fallback rate: {worker_audit}"
            )

    verified_count = int(worker_audit.get("token_verified_count") or 0)
    if verified_count <= 0:
        raise RuntimeError(f"[{engine}/{scenario}] Worker token_verified_count == 0: {worker_audit}")

    raw_req_200 = requests_http200 if requests_http200 is not None else data_audit.get("requests_vllm_http200")
    eff_req_200 = int(raw_req_200) if raw_req_200 is not None else None
    if expected_turns is not None:
        if verified_count != int(expected_turns):
            raise RuntimeError(
                f"[{engine}/{scenario}] Worker token_verified_count={verified_count} != expected_turns={expected_turns}: {worker_audit}"
            )
    elif eff_req_200 is not None:
        if verified_count != eff_req_200:
            raise RuntimeError(
                f"[{engine}/{scenario}] Worker token_verified_count={verified_count} != requests_http200={eff_req_200}: {worker_audit}"
            )

    prompt_exact = int(worker_audit.get("prompt_exact_match_count") or 0)
    prompt_drift = int(worker_audit.get("prompt_drift_count") or 0)
    raw_ov = worker_audit.get("output_verified_count")
    if raw_ov is None:
        if expected_output_tokens is not None and int(expected_output_tokens) > 0:
            raise RuntimeError(
                f"[{engine}/{scenario}] Worker output_verified_count is None while expected_output_tokens={expected_output_tokens}: {worker_audit}"
            )
        output_verified: int | None = None
    else:
        output_verified = int(raw_ov)
        if output_verified < 0:
            raise RuntimeError(
                f"[{engine}/{scenario}] Worker output_verified_count={output_verified} < 0: {worker_audit}"
            )
        expects_outputs = (
            (expected_output_tokens is not None and int(expected_output_tokens) > 0)
            or (expected_output_tokens is None and eff_req_200 is not None and eff_req_200 > 0)
        )
        if output_verified == 0 and expects_outputs:
            raise RuntimeError(
                f"[{engine}/{scenario}] Worker output_verified_count == 0 while outputs/requests were expected "
                f"(expected_output_tokens={expected_output_tokens}, requests_http200={eff_req_200}): {worker_audit}"
            )

    if require_router_stats and router_stats is None:
        raise RuntimeError(f"[{engine}/{scenario}] Missing gateway replay router stats in live mode")
    if router_stats is not None:
        extra_turns = int(router_stats.get("total_unmatched_extra_turns") or 0)
        unconsumed_turns = int(router_stats.get("total_unconsumed_turns") or 0)
        if extra_turns > 0:
            raise RuntimeError(
                f"[{engine}/{scenario}] Gateway router total_unmatched_extra_turns={extra_turns} > 0: {router_stats}"
            )
        if unconsumed_turns > 0 and not allow_unconsumed_turns:
            raise RuntimeError(
                f"[{engine}/{scenario}] Gateway router total_unconsumed_turns={unconsumed_turns} > 0: {router_stats}"
            )

    if prompt_replay_mode == "live":
        logger.info(
            "[%s/%s] Live prompt replay audit: prompt_exact_match_count=%d prompt_drift_count=%d "
            "token_verified_count=%d output_verified_count=%s replay_moe_fallback_rows=%d",
            engine,
            scenario,
            prompt_exact,
            prompt_drift,
            verified_count,
            output_verified,
            fb_rows,
        )

    return {
        "prompt_replay_mode": prompt_replay_mode,
        "token_verified_count": verified_count,
        "output_verified_count": output_verified,
        "prompt_exact_match_count": prompt_exact,
        "prompt_drift_count": prompt_drift,
        "replay_moe_fallback_rows": fb_rows,
        "replay_moe_unmatched_tokens": unmatched_toks,
        "output_overrun_tokens": overrun_toks,
        "audit_passed": True,
    }


def execute_multi_engine_replay_run(
    *,
    engine: str = DEFAULT_ENGINE,
    replay_mode: str = "replay_moe",
    scenario: str | None = None,
    rate_per_min: float | None = None,
    batch_mode: str | None = None,
    policy_spec: str = "noop",
    policy_config: dict[str, Any] | str | Path | None = None,
    user: str | None = None,
    seed: int = 42,
    warmup_s: float | None = None,
    scored_s: float | None = None,
    guard_s: float | None = None,
    urgent_ratio: float = 0.15,
    bg_unsolved_ratio: float = 0.20,
    arrivals_csv: Path | None = None,
    gpu_index: int = 0,
    gpu_indices: Sequence[int] | None = None,
    tp_size: int | None = None,
    engram_offload: str | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    model_id: str = DEFAULT_MODEL_ID,
    gateway_port: int | None = None,
    vllm_port: int | None = None,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    max_num_seqs: int = 48,
    max_num_batched_tokens: int = 8192,
    gpu_memory_utilization: float | None = None,
    extra_engine_args: list[str] | None = None,
    keep_raw_traces: bool = False,
    task_timeout_s: float = 900.0,
    shm_work_dir: Path,
    traj_root: Path = DEFAULT_TRAJ_ROOT,
    export_dir: Path | None = None,
    max_moe_fallback_rate: float | None = None,
    tool_exec_mode: str = "simulated",
    prompt_replay_mode: str | None = None,
    live_grade: bool = False,
    tac_shared_mode: str = "live",
    skip_swe_baseline_pytest: bool = True,
    prepare_workers: int = 4,
    storage_layout_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a full M0–M6 concurrent replay run on any of the 4 engines with full conservation & SLO audit."""
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"Unsupported engine {engine!r}; expected {SUPPORTED_ENGINES}")
    if replay_mode not in ("replay_non_moe", "replay_moe"):
        raise ValueError(f"Unsupported replay_mode {replay_mode!r}")
    if tool_exec_mode not in VALID_TOOL_EXEC_MODES:
        raise ValueError(f"Unsupported tool_exec_mode {tool_exec_mode!r}; expected {VALID_TOOL_EXEC_MODES}")
    eff_prompt_replay_mode = (
        prompt_replay_mode
        if prompt_replay_mode is not None
        else ("live" if tool_exec_mode == "live" else "override")
    )
    if eff_prompt_replay_mode not in VALID_PROMPT_REPLAY_MODES:
        raise ValueError(
            f"Unsupported prompt_replay_mode {eff_prompt_replay_mode!r}; expected {VALID_PROMPT_REPLAY_MODES}"
        )
    if tac_shared_mode not in VALID_TAC_SHARED_MODES:
        raise ValueError(f"Unsupported tac_shared_mode {tac_shared_mode!r}; expected {VALID_TAC_SHARED_MODES}")
    eff_prepare_workers = max(1, int(prepare_workers))

    from bench.replay.trajectory_loader import unpack_trajectories_to_replay_bundle

    resolved_policy_cfg = parse_policy_config(policy_config)
    eff_user = (user or os.environ.get("BENCH_USER") or os.environ.get("USER") or "unknown").strip()
    eff_extra_args = list(extra_engine_args or [])

    shutil.rmtree(shm_work_dir, ignore_errors=True)
    run_dir = shm_work_dir / "run"
    trace_dir = shm_work_dir / "trace_bundle"
    run_dir.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir(parents=True, exist_ok=True)

    target_csv = run_dir / "arrivals.csv"
    companion_meta_path: Path | None = None
    if arrivals_csv is not None:
        comp_meta, companion_meta_path = resolve_companion_arrivals_meta(arrivals_csv)
        shutil.copyfile(arrivals_csv, target_csv)
        rows: list[ArrivalRow] = read_arrivals_csv(target_csv)
        scenario = str(scenario if scenario is not None else (comp_meta.get("scenario") or "M0"))
        batch_mode = str(batch_mode if batch_mode is not None else (comp_meta.get("batch_mode") or "none"))
        rate_per_min = float(
            rate_per_min
            if rate_per_min is not None
            else (comp_meta["rate_per_min"] if comp_meta.get("rate_per_min") is not None else 4.0)
        )
        eff_w = float(
            warmup_s
            if warmup_s is not None
            else (comp_meta["warmup_s"] if comp_meta.get("warmup_s") is not None else 0.0)
        )
        eff_g = float(
            guard_s
            if guard_s is not None
            else (comp_meta["guard_s"] if comp_meta.get("guard_s") is not None else 0.0)
        )
        if scored_s is not None:
            eff_s = float(scored_s)
        elif comp_meta.get("scored_s") is not None:
            eff_s = float(comp_meta["scored_s"])
        else:
            max_off = max((r.offset_s for r in rows), default=60.0)
            eff_s = max(1.0, max_off - eff_w)
        eff_dur = float(comp_meta["duration_s"]) if comp_meta.get("duration_s") is not None else (eff_w + eff_s + eff_g)
        if warmup_s is not None or scored_s is not None or guard_s is not None:
            eff_dur = eff_w + eff_s + eff_g
        arrivals_meta = dict(comp_meta)
        arrivals_meta.update(
            {
                "scenario": scenario,
                "rate_per_min": rate_per_min,
                "warmup_s": eff_w,
                "scored_s": eff_s,
                "guard_s": eff_g,
                "duration_s": eff_dur,
                "urgent_ratio": float(comp_meta.get("urgent_ratio", urgent_ratio)),
                "bg_unsolved_ratio": float(comp_meta.get("bg_unsolved_ratio", bg_unsolved_ratio)),
                "batch_mode": batch_mode,
                "total_arrivals": len(rows),
                "scored_arrivals": sum(r.is_scored for r in rows),
                "source_arrivals_csv": str(Path(arrivals_csv).resolve()),
                "source_companion_meta": str(companion_meta_path.resolve()) if companion_meta_path else None,
            }
        )
        atomic_write_json(run_dir / "arrivals_meta.json", arrivals_meta)
    else:
        scenario = str(scenario or "M0")
        rate_per_min = float(rate_per_min if rate_per_min is not None else 4.0)
        batch_mode = str(batch_mode or "none")
        from bench.replay.scenario_v2 import PAIRED_BATCH_SCENARIOS, SUPPORTED_V2_SCENARIOS, build_v2_replay_arrivals

        if scenario.upper() in SUPPORTED_V2_SCENARIOS:
            rows, arrivals_meta = build_v2_replay_arrivals(
                scenario.upper(),
                rate_per_min=rate_per_min,
                out_csv=target_csv,
                out_meta_json=run_dir / "arrivals_meta.json",
                seed=seed,
                warmup_s=warmup_s,
                scored_s=scored_s,
                guard_s=guard_s,
                urgent_ratio=urgent_ratio,
                bg_unsolved_ratio=bg_unsolved_ratio,
                batch_mode=batch_mode,
                traj_root=traj_root,
            )
        else:
            dur_val = None
            if warmup_s is not None and scored_s is not None and guard_s is not None:
                dur_val = warmup_s + scored_s + guard_s
            legacy_res = build_scenario_arrivals(
                scenario=scenario,
                out_csv=target_csv,
                seed=seed,
                duration_s=dur_val,
                warmup_s=warmup_s,
                guard_s=guard_s,
                rate_per_min=rate_per_min,
                urgent_ratio=urgent_ratio,
                batch_mode=batch_mode,
                solo_profiles_path=SOLO_PROFILES_PATH,
            )
            if isinstance(legacy_res, dict):
                arrivals_meta = legacy_res
                rows = read_arrivals_csv(target_csv)
            else:
                rows = list(legacy_res) if legacy_res is not None else read_arrivals_csv(target_csv)
                eff_w_l = float(warmup_s or 0.0)
                eff_g_l = float(guard_s or 0.0)
                scen_key = scenario.strip().upper()
                eff_dur_l = float(
                    dur_val if dur_val is not None else DEFAULT_SCENARIO_DURATIONS_S.get(scen_key, 300.0)
                )
                eff_s_l = float(scored_s if scored_s is not None else max(0.0, eff_dur_l - eff_w_l - eff_g_l))
                arrivals_meta = {
                    "scenario": scenario,
                    "rate_per_min": rate_per_min,
                    "warmup_s": eff_w_l,
                    "scored_s": eff_s_l,
                    "guard_s": eff_g_l,
                    "duration_s": eff_dur_l,
                    "batch_mode": batch_mode,
                    "total_arrivals": len(rows),
                    "scored_arrivals": sum(r.is_scored for r in rows),
                }

    arrivals_sha256 = hashlib.sha256(target_csv.read_bytes()).hexdigest()

    assignments = [(r.run_task_id, r.benchmark, r.case_id, r.priority) for r in rows]
    tasks_plan = unpack_trajectories_to_replay_bundle(
        traj_root, assignments, trace_dir, include_moe=(replay_mode == "replay_moe")
    )

    managed_env_keys = (
        POLICY_CONFIG_ENV_VAR,
        "MOE_PROBE_MODE",
        "MOE_PROMPT_REPLAY_MODE",
        "MOE_TRACE_DIR",
        "MOE_MAX_ROWS",
        "BENCH_WAIT_FOR_IDLE_GPU",
        "BENCH_LIVE_TOOL_REPLAY",
        "BENCH_GATEWAY_REPLAY_MAP",
        "BENCH_GATEWAY_REPLAY_STATS_OUT",
        "BENCH_SWE_SKIP_BASELINE_PYTEST",
        "VLLM_SERVER_DEV_MODE",
    )
    prev_env: dict[str, str | None] = {k: os.environ.get(k) for k in managed_env_keys}
    env_restored = False

    def _restore_env() -> None:
        nonlocal env_restored
        if env_restored:
            return
        env_restored = True
        for k, prev_v in prev_env.items():
            if prev_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev_v

    try:
        if engine == "vllm":
            from bench.probes.vllm_runtime import apply_nonintrusive_64k_runtime_patches
    
            apply_nonintrusive_64k_runtime_patches(max_model_len, shim_dir=shm_work_dir / 'waveform_v3')
            os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    
        os.environ["BENCH_WAIT_FOR_IDLE_GPU"] = "1"
        os.environ["MOE_PROBE_MODE"] = replay_mode
        os.environ["MOE_TRACE_DIR"] = str(trace_dir)
        os.environ["MOE_MAX_ROWS"] = str(max_model_len)
    
        base_port = 18200 + int(gpu_index) * 100
        eff_gw_port = gateway_port if gateway_port is not None else (base_port + 10)
        eff_eng_port = vllm_port if vllm_port is not None else (base_port + 20)
    
        plugins_cache: dict[str, BenchmarkPlugin] = {}
        plugins_cache_lock = threading.Lock()
    
        def _get_replay_plugin(family: str) -> BenchmarkPlugin:
            with plugins_cache_lock:
                if family not in plugins_cache:
                    if tool_exec_mode == "live":
                        from bench.plugins import get_plugin as get_live_plugin
                        from bench.replay.live_tool_plugin import LiveToolReplayPluginWrapper
    
                        inner = get_live_plugin(family)
                        fallback_plugin = (
                            ScenarioReplayPlugin(family, tasks_plan)
                            if (family == "tac" and tac_shared_mode == "simulated_fallback")
                            else None
                        )
                        plugins_cache[family] = LiveToolReplayPluginWrapper(
                            family=family,
                            inner_plugin=inner,
                            tasks_plan=tasks_plan,
                            prompt_replay_mode=eff_prompt_replay_mode,
                            live_grade=bool(live_grade),
                            rolling_cleanup=True,
                            skip_swe_baseline_pytest=bool(skip_swe_baseline_pytest),
                            tac_shared_mode=tac_shared_mode,
                            trace_dir=trace_dir,
                            simulated_fallback_plugin=fallback_plugin,
                        )
                    else:
                        plugins_cache[family] = ScenarioReplayPlugin(family, tasks_plan)
                return plugins_cache[family]
    
        tz_cn = timezone(timedelta(hours=8))
        now0 = datetime.now(timezone.utc)
        hostname = socket.gethostname()
        mw_doc: dict[str, Any] = {
            "engine": engine,
            "scenario": scenario,
            "rate_per_min": rate_per_min,
            "batch_mode": batch_mode,
            "replay_mode": replay_mode,
            "tool_exec_mode": tool_exec_mode,
            "prompt_replay_mode": eff_prompt_replay_mode,
            "live_grade": bool(live_grade),
            "tac_shared_mode": tac_shared_mode,
            "policy_spec": policy_spec,
            "gpu_index": gpu_index,
            "job_id": hostname.rsplit("-", 1)[0] if "-" in hostname else hostname,
            "pod_name": hostname,
            "start_utc": now0.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            "start_local": now0.astimezone(tz_cn).strftime("%Y-%m-%dT%H:%M:%S+08:00"),
            "start_ms": int(now0.timestamp() * 1000),
            "status": "running",
        }
        atomic_write_json(run_dir / "monitor_window.json", mw_doc)
    
        gw_replay_stats_path = run_dir / "gateway-replay-router-stats.json"
        os.environ[POLICY_CONFIG_ENV_VAR] = json.dumps(resolved_policy_cfg, ensure_ascii=False)
        os.environ["MOE_PROMPT_REPLAY_MODE"] = eff_prompt_replay_mode
        if tool_exec_mode == "live":
            os.environ["BENCH_LIVE_TOOL_REPLAY"] = "1"
            os.environ["BENCH_GATEWAY_REPLAY_MAP"] = str(trace_dir / "gateway_replay_router.json")
            os.environ["BENCH_GATEWAY_REPLAY_STATS_OUT"] = str(gw_replay_stats_path)
            os.environ["BENCH_SWE_SKIP_BASELINE_PYTEST"] = "1" if skip_swe_baseline_pytest else "0"
        else:
            os.environ.pop("BENCH_LIVE_TOOL_REPLAY", None)
            os.environ.pop("BENCH_GATEWAY_REPLAY_MAP", None)
            os.environ.pop("BENCH_GATEWAY_REPLAY_STATS_OUT", None)
            os.environ.pop("BENCH_SWE_SKIP_BASELINE_PYTEST", None)
    
        has_plan_turns = any(isinstance(p, dict) and "turns" in p for p in tasks_plan.values())
        if has_plan_turns:
            expected_turns: int | None = sum(
                len(p.get("turns") or []) for p in tasks_plan.values() if isinstance(p, dict)
            )
            expected_output_tokens: int | None = sum(
                int(t.get("completion_tokens") or 0)
                for p in tasks_plan.values()
                if isinstance(p, dict)
                for t in (p.get("turns") or [])
            )
        else:
            expected_turns = None
            expected_output_tokens = None
    
    except BaseException:
        _restore_env()
        raise

    run_succeeded = False
    run_error: str | None = None
    try:
        try:
            summary = run_benchmark(
                run_dir,
                arrivals_csv=target_csv,
                engine=engine,
                warmup_s=float(arrivals_meta.get("warmup_s") or 0.0),
                guard_s=float(arrivals_meta.get("guard_s") or 0.0),
                duration_s=float(arrivals_meta.get("duration_s") or 60.0),
                rate_per_min=float(rate_per_min),
                urgent_ratio=urgent_ratio,
                batch_mode=batch_mode if (arrivals_csv is not None or scenario.upper() in ("M1", "M3", "M6")) else "none",
                policy_spec=policy_spec,
                gpu_index=gpu_index,
                gpu_indices=gpu_indices,
                tp_size=tp_size,
                engram_offload=engram_offload,
                model_path=model_path,
                model_id=model_id,
                gateway_port=eff_gw_port,
                vllm_port=eff_eng_port,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
                extra_vllm_args=eff_extra_args,
                prepare_workers=eff_prepare_workers,
                grade_workers=4,
                task_timeout_s=task_timeout_s,
                cleanup_workspaces=True,
                plugin_getter=_get_replay_plugin,
            )
        finally:
            _restore_env()

        gateway_replay_router_stats: dict[str, Any] | None = None
        if gw_replay_stats_path.is_file():
            try:
                loaded_gw_stats = json.loads(gw_replay_stats_path.read_text(encoding="utf-8"))
                if isinstance(loaded_gw_stats, dict):
                    gateway_replay_router_stats = loaded_gw_stats
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", gw_replay_stats_path, exc)

        done_audit_file = trace_dir / f"WORKER_FLUSH_DONE_{replay_mode}"
        if not done_audit_file.is_file():
            alt_audit_file = trace_dir / f"WORKER_AUDIT_{replay_mode}.json"
            if alt_audit_file.is_file():
                done_audit_file = alt_audit_file
        worker_audit = json.loads(done_audit_file.read_text(encoding="utf-8")) if done_audit_file.is_file() else {}
        data_audit = json.loads((run_dir / FILE_DATA_AUDIT_JSON).read_text(encoding="utf-8"))

        validate_replay_audits(
            engine=engine,
            scenario=scenario,
            replay_mode=replay_mode,
            prompt_replay_mode=eff_prompt_replay_mode,
            data_audit=data_audit,
            worker_audit=worker_audit,
            max_moe_fallback_rate=max_moe_fallback_rate,
            router_stats=gateway_replay_router_stats,
            expected_turns=expected_turns,
            expected_output_tokens=expected_output_tokens,
            require_router_stats=(tool_exec_mode == "live"),
        )

        eff_storage_audit: dict[str, Any] | None = storage_layout_audit
        if export_dir is not None and eff_storage_audit is None:
            from bench.replay.storage_layout import audit_export_dir
            eff_storage_audit = audit_export_dir(export_dir).to_dict()

        traj_name = Path(traj_root).name if traj_root else ""
        if traj_name:
            solo_denom_ref = traj_name
        else:
            from bench.model_profile import resolve_model_profile

            _mp = resolve_model_profile(model_path)
            solo_denom_ref = getattr(_mp, "profile_id", None) or _mp.arch_family

        git_prov = collect_git_provenance(REPO_ROOT)
        rcfg_path = run_dir / FILE_RUN_CONFIG_JSON
        if rcfg_path.is_file():
            rcfg = json.loads(rcfg_path.read_text(encoding="utf-8"))
            rcfg.update(
                {
                    "engine": engine,
                    "replay_mode": replay_mode,
                    "tool_exec_mode": tool_exec_mode,
                    "prompt_replay_mode": eff_prompt_replay_mode,
                    "live_grade": bool(live_grade),
                    "tac_shared_mode": tac_shared_mode,
                    "user": eff_user,
                    "scenario": scenario,
                    "batch_mode": batch_mode,
                    "warmup_s": arrivals_meta.get("warmup_s"),
                    "scored_s": arrivals_meta.get("scored_s"),
                    "guard_s": arrivals_meta.get("guard_s"),
                    "duration_s": arrivals_meta.get("duration_s"),
                    "arrivals_sha256": arrivals_sha256,
                    "arrivals_source": str(Path(arrivals_csv).resolve()) if arrivals_csv else "generated_v2",
                    "policy_config": resolved_policy_cfg,
                    "max_num_seqs": max_num_seqs,
                    "max_num_batched_tokens": max_num_batched_tokens,
                    "gpu_memory_utilization": gpu_memory_utilization,
                    "extra_engine_args": eff_extra_args,
                    "keep_raw_traces": bool(keep_raw_traces),
                    "solo_denominator_ref": solo_denom_ref,
                    "git_provenance": git_prov,
                    "worker_replay_audit": worker_audit,
                    "gateway_replay_router_stats": gateway_replay_router_stats,
                }
            )
            if eff_storage_audit is not None:
                rcfg["storage_layout"] = eff_storage_audit
            atomic_write_json(rcfg_path, rcfg)

        slo_doc = json.loads((run_dir / "slo-evaluation.json").read_text(encoding="utf-8"))
        result = {
            "engine": engine,
            "replay_mode": replay_mode,
            "tool_exec_mode": tool_exec_mode,
            "prompt_replay_mode": eff_prompt_replay_mode,
            "live_grade": bool(live_grade),
            "tac_shared_mode": tac_shared_mode,
            "user": eff_user,
            "scenario": scenario,
            "batch_mode": batch_mode,
            "rate_per_min": rate_per_min,
            "arrivals_sha256": arrivals_sha256,
            "policy_spec": policy_spec,
            "policy_config": resolved_policy_cfg,
            "max_num_seqs": max_num_seqs,
            "max_num_batched_tokens": max_num_batched_tokens,
            "gpu_memory_utilization": gpu_memory_utilization,
            "extra_engine_args": eff_extra_args,
            "keep_raw_traces": bool(keep_raw_traces),
            "solo_denominator_ref": solo_denom_ref,
            "git_provenance": git_prov,
            "audit_passed": data_audit["audit_passed"],
            "audit_mode": data_audit.get("audit_mode"),
            "requests_http200": data_audit.get("requests_vllm_http200"),
            "worker_steps": data_audit.get("worker_steps"),
            "worker_replay_audit": worker_audit,
            "gateway_replay_router_stats": gateway_replay_router_stats,
            "urgent_slo": slo_doc.get("urgent"),
            "normal_slo": slo_doc.get("normal"),
            "service_cleanup": summary.get("service_cleanup"),
        }
        if eff_storage_audit is not None:
            result["storage_layout"] = eff_storage_audit
        atomic_write_json(run_dir / "multi-engine-replay-summary.json", result)
        run_succeeded = True
        return result
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _restore_env()
        now1 = datetime.now(timezone.utc)
        mw_doc["end_utc"] = now1.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        mw_doc["end_local"] = now1.astimezone(tz_cn).strftime("%Y-%m-%dT%H:%M:%S+08:00")
        mw_doc["end_ms"] = int(now1.timestamp() * 1000)
        mw_doc["status"] = "completed" if run_succeeded else "failed"
        if run_error is not None:
            mw_doc["error"] = run_error
        export_exc_to_raise: Exception | None = None
        if run_dir.is_dir():
            atomic_write_json(run_dir / "monitor_window.json", mw_doc)
            if export_dir is not None:
                try:
                    export_replay_artifacts(run_dir, export_dir, keep_raw_traces=bool(keep_raw_traces))
                except Exception as exp_exc:
                    if run_succeeded:
                        logger.error(
                            "Failed to export completed replay artifacts to %s; preserving shm_work_dir=%s: %s",
                            export_dir,
                            shm_work_dir,
                            exp_exc,
                        )
                        export_exc_to_raise = exp_exc
                    else:
                        logger.warning("Failed to export replay artifacts to %s: %s", export_dir, exp_exc)
        if export_exc_to_raise is not None:
            raise export_exc_to_raise
        shutil.rmtree(shm_work_dir, ignore_errors=True)
