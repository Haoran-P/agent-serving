"""Three-stage BenchmarkPlugin for Tau2 Retail (`tau`).

Separates:
1. `prepare`: Validates `case_id` in the pinned Retail dataset, ensures it has no
   closed-source `nl_assertions`, and initializes an isolated `workdir`.
2. `run_online`: Runs a single-task `tau2` Retail simulation via `TAU_PYTHON` against
   `{gateway_url}/v1`, tagging `X-Task-Role: agent` vs `user_simulator` via `role_context`,
   carrying `X-Task-Id` and `X-Task-Priority`, and skipping online `evaluate_simulation`.
3. `grade`: Loads `native/results.json` offline (network-blocked), calls
   `evaluate_simulation(..., strict_replay=True)`, writes back `reward_info`, and saves
   `grade-result.json`.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any
from urllib.parse import urlsplit

from bench.contracts import (
    DEFAULT_MODEL_ID,
    get_active_model_id,
    HDR_TASK_ID,
    HDR_TASK_PRIORITY,
    HDR_TASK_ROLE,
    BENCH_ASSETS_ROOT,
    SMOKE_DIR,
    TAU_PYTHON,
    VALID_PRIORITIES,
    BenchmarkPlugin,
    GradeResult,
    OnlineRunResult,
    RequestSpan,
    ToolSpan,
    atomic_write_json,
)

def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


TAU_DIR = Path(
    os.environ.get(
        "BENCH_TAU_DIR",
        str((BENCH_ASSETS_ROOT / "tau") if _safe_is_dir(BENCH_ASSETS_ROOT / "tau") else (SMOKE_DIR / "tau")),
    )
)
TAU_DATA_DIR = TAU_DIR / "source/upstream/data"
RETAIL_TASKS_PATH = TAU_DATA_DIR / "tau2/domains/retail/tasks.json"
SUPPORTED_TAU_DOMAINS: tuple[str, ...] = ("retail", "airline", "telecom", "banking_knowledge")


def parse_tau_case_id(case_id: str) -> tuple[str, str]:
    """Parse `<domain>/<task_id>` or legacy bare retail `<task_id>` into `(domain, inner_case_id)`."""
    raw = str(case_id).strip()
    if "/" in raw:
        dom, inner = raw.split("/", 1)
        if dom in SUPPORTED_TAU_DOMAINS and inner:
            return dom, inner
        raise ValueError(
            f"Unsupported Tau domain in case_id {case_id!r}; expected one of {SUPPORTED_TAU_DOMAINS}"
        )
    return "retail", raw


def _tau_tasks_path(domain: str) -> Path:
    if domain == "retail":
        return RETAIL_TASKS_PATH
    return TAU_DATA_DIR / "tau2/domains" / domain / "tasks.json"


def _normalize_gateway_base(gateway_url: str) -> str:
    raw = gateway_url.strip().rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-3].rstrip("/")
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid gateway_url: {gateway_url!r}")
    return raw


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _compute_tau_timeouts(timeout_s: float) -> tuple[int, int]:
    """Compute `(step_timeout_s, sim_timeout_s)` respecting `timeout_s` without artificial 90s/360s caps."""
    ceil_s = int(math.ceil(timeout_s))
    step_timeout_s = max(2, min(600, ceil_s))
    sim_timeout_s = max(2, ceil_s)
    return step_timeout_s, sim_timeout_s


_TAU_ONLINE_RUNNER = '''"""Single-case online Tau2 Retail simulation runner (evaluation skipped online)."""
from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import json
from pathlib import Path
import sys
from threading import Lock
from time import monotonic_ns
from urllib.parse import urlsplit

import httpx

CONFIG = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
OUT_DIR = Path(CONFIG["tau_root"]).resolve()
DOMAIN = str(CONFIG.get("domain") or "retail")
CASE_ID = str(CONFIG["case_id"])
MODEL = CONFIG["model"]
GATEWAY_BASE = CONFIG["gateway_base"]
RUN_TASK_ID = CONFIG["run_task_id"]
PRIORITY = CONFIG["priority"]
STEP_TIMEOUT_S = int(CONFIG["step_timeout_s"])
SIM_TIMEOUT_S = int(CONFIG["sim_timeout_s"])

GW_PARSED = urlsplit(GATEWAY_BASE)
SEED = 300

task_context: ContextVar[dict | None] = ContextVar("tau_task_context", default=None)
role_context: ContextVar[str | None] = ContextVar("tau_role_context", default=None)
emit_lock = Lock()


def emit(event: str, **fields) -> None:
    with emit_lock, (OUT_DIR / "events.jsonl").open("a", encoding="utf-8") as stream:
        row = {
            "event": event,
            "utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            "monotonic_ns": monotonic_ns(),
            **(task_context.get() or {}),
            "role": role_context.get(),
            **fields,
        }
        stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\\n")


def _active_wire_role() -> str:
    cur = role_context.get()
    return "user_simulator" if cur == "user_simulator" else "agent"


def install_http_hooks() -> None:
    def inspect_req(request: httpx.Request):
        if (
            request.url.scheme != GW_PARSED.scheme
            or request.url.host != GW_PARSED.hostname
            or request.url.port != GW_PARSED.port
        ):
            raise RuntimeError(f"Blocked unexpected external HTTP in Tau online run: {request.url}")
        wire_role = _active_wire_role()
        request.headers["X-Task-Id"] = RUN_TASK_ID
        request.headers["X-Task-Priority"] = PRIORITY
        request.headers["X-Task-Role"] = wire_role
        if request.method != "POST" or not request.url.path.rstrip("/").endswith("/chat/completions"):
            return None
        payload = json.loads(request.content)
        req_seq = monotonic_ns()
        emit(
            "model_request_start",
            request_seq=req_seq,
            wire_role=wire_role,
            model=payload.get("model"),
            messages=len(payload.get("messages", [])),
            stream=bool(payload.get("stream", False)),
            path=request.url.path,
        )
        return req_seq, bool(payload.get("stream", False)), wire_role

    def record_resp(state, response: httpx.Response, body: bytes | None) -> None:
        req_seq, _, wire_role = state
        try:
            payload = json.loads(body) if body is not None else {}
        except ValueError:
            payload = {}
        choices = payload.get("choices") or []
        first_choice = choices[0] if choices else {}
        metrics = payload.get("metrics") or (
            first_choice.get("metrics") if isinstance(first_choice, dict) else None
        )
        emit(
            "model_request_end",
            request_seq=req_seq,
            wire_role=wire_role,
            http_status=response.status_code,
            response_id=payload.get("id"),
            usage=payload.get("usage"),
            metrics=metrics,
        )

    orig_send = httpx.Client.send
    orig_async_send = httpx.AsyncClient.send

    @wraps(orig_send)
    def timed_send(client, request: httpx.Request, *args, **kwargs):
        state = inspect_req(request)
        if state is None:
            return orig_send(client, request, *args, **kwargs)
        try:
            response = orig_send(client, request, *args, **kwargs)
            record_resp(state, response, None if state[1] else response.read())
            return response
        except Exception as exc:
            emit("model_request_end", request_seq=state[0], wire_role=state[2], error=type(exc).__name__)
            raise

    @wraps(orig_async_send)
    async def timed_async_send(client, request: httpx.Request, *args, **kwargs):
        state = inspect_req(request)
        if state is None:
            return await orig_async_send(client, request, *args, **kwargs)
        try:
            response = await orig_async_send(client, request, *args, **kwargs)
            record_resp(state, response, None if state[1] else await response.aread())
            return response
        except Exception as exc:
            emit("model_request_end", request_seq=state[0], wire_role=state[2], error=type(exc).__name__)
            raise

    httpx.Client.send = timed_send
    httpx.AsyncClient.send = timed_async_send


def wrap_role(original, role_name: str):
    @wraps(original)
    def wrapped(*args, **kwargs):
        token = role_context.set(role_name)
        try:
            return original(*args, **kwargs)
        finally:
            role_context.reset(token)

    return wrapped


def install_tau_hooks() -> None:
    from tau2.agent.llm_agent import LLMAgent
    from tau2.environment.environment import Environment
    import tau2.metrics.agent_metrics as agent_metrics_mod
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner import batch, simulation
    from tau2.user.user_simulator import UserSimulator
    from tau2.utils.display import ConsoleDisplay

    LLMAgent.generate_next_message = wrap_role(LLMAgent.generate_next_message, "agent")
    UserSimulator.generate_next_message = wrap_role(
        UserSimulator.generate_next_message, "user_simulator"
    )

    # Strictly skip online evaluation as required by the 3-stage contract
    simulation.evaluate_simulation = lambda *a, **kw: None
    agent_metrics_mod.compute_metrics = lambda *a, **kw: None
    if hasattr(batch, "compute_metrics"):
        batch.compute_metrics = lambda *a, **kw: None
    ConsoleDisplay.display_agent_metrics = lambda *a, **kw: None

    def _run_simulation_online_only(orchestrator, **kwargs):
        call_context = orchestrator.call_context
        sim_res = orchestrator.run()
        if call_context is not None:
            from tau2.voice.voice_gender import VOICE_GENDER_CATALOG_REVISION

            sim_res.language_context = call_context.language
            sim_res.agent_voice = call_context.agent_voice
            sim_res.agent_voice_gender = call_context.agent_voice_gender
            if call_context.agent_voice or call_context.agent_voice_gender:
                sim_res.agent_voice_catalog = VOICE_GENDER_CATALOG_REVISION
        sim_res.policy = orchestrator.environment.get_policy()
        sim_res.reward_info = simulation.evaluate_simulation(simulation=sim_res)
        return sim_res

    simulation.run_simulation = _run_simulation_online_only
    batch.run_simulation = _run_simulation_online_only
    try:
        from tau2.runner import single as tau_single_mod

        if hasattr(tau_single_mod, "run_simulation"):
            tau_single_mod.run_simulation = _run_simulation_online_only
    except Exception:
        pass

    orig_orch_run = Orchestrator.run

    @wraps(orig_orch_run)
    def measured_orch_run(orchestrator, *args, **kwargs):
        emit("agent_phase_start")
        try:
            return orig_orch_run(orchestrator, *args, **kwargs)
        finally:
            emit("agent_phase_end")

    Orchestrator.run = measured_orch_run

    orig_run_unit = batch.run_unit
    orig_tool = Environment.get_response

    @wraps(orig_run_unit)
    def timed_unit(ctx, task, trial, seed, *args, **kwargs):
        token = task_context.set({"task_id": str(task.id), "trial": trial, "seed": seed})
        emit("task_start")
        try:
            res = orig_run_unit(ctx, task, trial, seed, *args, **kwargs)
            emit(
                "task_end",
                simulation_id=res.id,
                duration_seconds=res.duration,
                termination_reason=str(res.termination_reason),
            )
            return res
        except BaseException as exc:
            emit("task_end", error=type(exc).__name__)
            raise
        finally:
            task_context.reset(token)

    @wraps(orig_tool)
    def timed_tool(env, call):
        fields = {
            "tool_id": call.id,
            "tool": call.name,
            "requestor": call.requestor,
            "stage": "live",
        }
        emit("tool_start", **fields)
        try:
            res = orig_tool(env, call)
        except Exception as exc:
            emit("tool_end", **fields, error=type(exc).__name__)
            raise
        emit("tool_end", **fields, tool_error=res.error)
        return res

    batch.run_unit = timed_unit
    Environment.get_response = timed_tool


def install_domain_determinism_hooks() -> None:
    if DOMAIN == "telecom":
        # Deterministic uuid4 seed isolated strictly to tau2.domains.telecom.tools.uuid
        # (`B{uuid.uuid4().hex[:8]}`) so llm_utils/orchestrator uuid4 calls do not consume
        # PRNG state and desync offline strict_replay=True.
        import random as _det_random
        import uuid as _det_uuid
        import tau2.domains.telecom.tools as _telecom_tools

        _rng = _det_random.Random(20261209)

        class _TelecomUuidProxy:
            def uuid4(self):
                return _det_uuid.UUID(int=_rng.getrandbits(128), version=4)

            def __getattr__(self, name):
                return getattr(_det_uuid, name)

        _telecom_tools.uuid = _TelecomUuidProxy()  # type: ignore[assignment]
    elif DOMAIN == "banking_knowledge":
        # Offline grep_only uses only GrepRetriever; mark tau2.knowledge registered
        # before pipeline init so _ensure_registered() never pulls optional rank_bm25
        # or online OpenAI/OpenRouter embedders.
        import re as _det_re
        import tau2.knowledge as _det_tk
        from tau2.knowledge.retrievers.grep_retriever import GrepRetriever

        _det_tk._registered = True
        _det_tk._ensure_registered = lambda: None  # type: ignore[assignment]

        def _det_retrieve(self, input_data, state):
            query = input_data[self.query_key]
            doc_content_map = state[self.content_state_key]
            if not query.strip():
                return []
            flags = 0 if self.case_sensitive else _det_re.IGNORECASE
            try:
                pattern = _det_re.compile(query, flags)
            except _det_re.error:
                pattern = _det_re.compile(_det_re.escape(query), flags)
            results = []
            for doc_id, content in doc_content_map.items():
                matches = pattern.findall(content)
                if matches:
                    results.append((doc_id, float(len(matches))))
            results.sort(key=lambda x: (-x[1], str(x[0])))
            return results[: self.top_k]

        GrepRetriever.retrieve = _det_retrieve  # type: ignore[method-assign]


def main() -> None:
    install_http_hooks()
    install_tau_hooks()
    install_domain_determinism_hooks()
    from tau2.cli import main as tau_main

    model_args = json.dumps(
        {
            "api_base": f"{GATEWAY_BASE}/v1",
            "temperature": 0,
            "max_tokens": 2048,
            "timeout": STEP_TIMEOUT_S,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
    )
    extra_domain_args: list[str] = []
    if DOMAIN == "banking_knowledge":
        # Strictly offline grep_only retrieval (zero external embeddings/network calls)
        extra_domain_args.extend(["--retrieval-config", "grep_only"])
    sys.argv = [
        "tau2",
        "run",
        "--benchmark",
        "none",
        "--domain",
        DOMAIN,
        *extra_domain_args,
        "--task-ids",
        CASE_ID,
        "--num-trials",
        "1",
        "--max-retries",
        "0",
        "--agent-llm",
        f"openai/{MODEL}",
        "--user-llm",
        f"openai/{MODEL}",
        "--agent-llm-args",
        model_args,
        "--user-llm-args",
        model_args,
        "--max-concurrency",
        "1",
        "--max-steps",
        "32",
        "--timeout",
        str(SIM_TIMEOUT_S),
        "--seed",
        str(SEED),
        "--verbose-logs",
        "--llm-log-mode",
        "all",
        "--save-to",
        str(OUT_DIR / "native"),
    ]
    tau_main()


if __name__ == "__main__":
    main()
'''

_TAU_OFFLINE_GRADE = '''"""Offline deterministic grading for saved Tau2 Retail simulation trajectories."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys

CONFIG = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
RESULTS_PATH = Path(CONFIG["results_path"]).resolve()
CASE_ID = str(CONFIG["case_id"])
OUTPUT_JSON = Path(CONFIG["output_json"]).resolve()
DOMAIN = str(CONFIG.get("domain") or os.environ.get("TAU_DOMAIN") or "").strip()


def _deny_network(*_args, **_kwargs):
    raise RuntimeError("Network access is strictly forbidden during Tau offline grading")


socket.socket.connect = _deny_network  # type: ignore[method-assign]
socket.create_connection = _deny_network  # type: ignore[assignment]

from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
if DOMAIN == "banking_knowledge":
    import re as _det_re
    import tau2.knowledge as _grade_tk
    from tau2.knowledge.retrievers.grep_retriever import GrepRetriever

    _grade_tk._registered = True
    _grade_tk._ensure_registered = lambda: None  # type: ignore[assignment]

    def _det_retrieve(self, input_data, state):
        query = input_data[self.query_key]
        doc_content_map = state[self.content_state_key]
        if not query.strip():
            return []
        flags = 0 if self.case_sensitive else _det_re.IGNORECASE
        try:
            pattern = _det_re.compile(query, flags)
        except _det_re.error:
            pattern = _det_re.compile(_det_re.escape(query), flags)
        results = []
        for doc_id, content in doc_content_map.items():
            matches = pattern.findall(content)
            if matches:
                results.append((doc_id, float(len(matches))))
        results.sort(key=lambda x: (-x[1], str(x[0])))
        return results[: self.top_k]

    GrepRetriever.retrieve = _det_retrieve  # type: ignore[method-assign]
elif DOMAIN == "telecom":
    import random as _det_random
    import uuid as _det_uuid
    import tau2.domains.telecom.tools as _telecom_tools

    _rng = _det_random.Random(20261209)

    class _TelecomUuidProxy:
        def uuid4(self):
            return _det_uuid.UUID(int=_rng.getrandbits(128), version=4)

        def __getattr__(self, name):
            return getattr(_det_uuid, name)

    _telecom_tools.uuid = _TelecomUuidProxy()  # type: ignore[assignment]

from tau2.data_model.simulation import Results
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.scripts.evaluate_trajectories import (
    _build_eval_env_kwargs,
    _customer_language,
    _recorded_language,
    get_communication_mode,
    is_solo_mode,
)


def main() -> None:
    results = Results.load(RESULTS_PATH)
    domain = results.info.environment_info.domain_name
    solo_mode = is_solo_mode(results)
    tasks_by_id = {str(t.id): t for t in results.tasks}
    if CASE_ID not in tasks_by_id:
        raise ValueError(f"Task {CASE_ID} missing from saved Results.tasks")
    task = tasks_by_id[CASE_ID]

    sims = [s for s in results.simulations if str(s.task_id) == CASE_ID]
    if len(sims) != 1:
        raise ValueError(f"Expected 1 simulation for task {CASE_ID}, found {len(sims)}")
    sim = sims[0]

    loaded_language = _recorded_language(results)
    if task.evaluation_criteria and task.evaluation_criteria.communicate_info:
        scoring = CommunicateScoring(scorer=CommunicateScorer.SUBSTRING)
    else:
        scoring = results.info.effective_communicate_scoring

    from tau2.data_model.tasks import RewardType

    deferred_nl = False
    eval_task = task
    if (
        task.evaluation_criteria is not None
        and bool(task.evaluation_criteria.nl_assertions)
        and RewardType.NL_ASSERTION in (task.evaluation_criteria.reward_basis or [])
    ):
        # Never call external LLM judge during offline Stage 3 grading; grade deterministic criteria only.
        deferred_nl = True
        eval_task = task.model_copy(deep=True)
        eval_task.evaluation_criteria.reward_basis = [
            b for b in eval_task.evaluation_criteria.reward_basis if b != RewardType.NL_ASSERTION
        ]

    eval_env_kwargs = dict(
        _build_eval_env_kwargs(results, task, sim, loaded_language=loaded_language) or {}
    )
    if domain == "banking_knowledge":
        eval_env_kwargs["retrieval_variant"] = "grep_only"

    reward_info = evaluate_simulation(
        simulation=sim,
        task=eval_task,
        evaluation_type=EvaluationType.ALL,
        solo_mode=solo_mode,
        domain=domain,
        mode=get_communication_mode(results, sim),
        env_kwargs=eval_env_kwargs or None,
        strict_replay=True,
        communicate_scoring=scoring,
        customer_language=_customer_language(results, task.id),
    )
    sim.reward_info = reward_info
    results.save(RESULTS_PATH)

    tmp = OUTPUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(
            {
                "reward": float(reward_info.reward),
                "deferred_nl_assertions": deferred_nl,
                "termination_reason": str(sim.termination_reason),
                "reward_info": reward_info.model_dump(mode="json"),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\\n",
        encoding="utf-8",
    )
    tmp.replace(OUTPUT_JSON)


if __name__ == "__main__":
    main()
'''


class TauPlugin(BenchmarkPlugin):
    """Layer 1 3-stage adapter for Tau2 Retail."""

    family = "tau"

    def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
        if not TAU_PYTHON.is_file():
            raise FileNotFoundError(f"Tau Python environment not found: {TAU_PYTHON}")
        domain, inner_cid = parse_tau_case_id(case_id)
        tasks_path = _tau_tasks_path(domain)
        if not tasks_path.is_file():
            raise FileNotFoundError(f"Tau {domain} tasks file not found: {tasks_path}")

        tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
        cid = str(case_id)
        task = next((t for t in tasks if str(t.get("id")) == inner_cid), None)
        if task is None:
            raise ValueError(f"Tau {domain} case_id {case_id!r} does not exist in {tasks_path}")

        criteria = task.get("evaluation_criteria") or {}
        has_nl_assertions = bool(criteria.get("nl_assertions"))

        workdir = Path(workdir).resolve()
        tau_root = workdir / "tau"
        if (tau_root / "events.jsonl").exists() or (tau_root / "native/results.json").exists():
            raise FileExistsError(f"Tau workdir already contains execution output: {tau_root}")

        tau_root.mkdir(parents=True, exist_ok=True)
        meta = {
            "benchmark": self.family,
            "case_id": cid,
            "domain": domain,
            "inner_case_id": inner_cid,
            "has_nl_assertions": has_nl_assertions,
            "retrieval_variant": "grep_only" if domain == "banking_knowledge" else None,
            "source_file": str(tasks_path),
            "tau_root": str(tau_root),
            "python": str(TAU_PYTHON),
        }
        atomic_write_json(workdir / "prepare-meta.json", meta)
        return meta

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for proxy_key in (
            "http_proxy",
            "https_proxy",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "all_proxy",
            "ALL_PROXY",
        ):
            env.pop(proxy_key, None)
        env.update(
            {
                "OPENAI_API_KEY": "local-tau2",
                "NO_PROXY": "127.0.0.1,localhost,::1",
                "no_proxy": "127.0.0.1,localhost,::1",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TAU2_DATA_DIR": str(TAU_DATA_DIR),
                "HF_HUB_OFFLINE": "1",
            }
        )
        return env

    def run_online(
        self,
        run_task_id: str,
        case_id: str,
        priority: str,
        workdir: Path,
        gateway_url: str,
        timeout_s: float = 1800.0,
    ) -> OnlineRunResult:
        if priority not in VALID_PRIORITIES:
            raise ValueError(f"Invalid priority {priority!r}; expected one of {VALID_PRIORITIES}")
        if not run_task_id or not run_task_id.strip():
            raise ValueError("run_task_id must be non-empty")

        workdir = Path(workdir).resolve()
        tau_root = workdir / "tau"
        if not (workdir / "prepare-meta.json").is_file():
            raise RuntimeError(f"Tau workdir is not prepared (missing prepare-meta.json): {workdir}")

        cid = str(case_id)
        domain, inner_cid = parse_tau_case_id(cid)
        gateway_base = _normalize_gateway_base(gateway_url)

        step_timeout_s, sim_timeout_s = _compute_tau_timeouts(timeout_s)
        runner_script = tau_root / "_online_runner.py"
        runner_cfg = tau_root / "_online_config.json"
        runner_script.write_text(_TAU_ONLINE_RUNNER, encoding="utf-8")
        atomic_write_json(
            runner_cfg,
            {
                "tau_root": str(tau_root),
                "domain": domain,
                "case_id": inner_cid,
                "full_case_id": cid,
                "model": get_active_model_id(),
                "gateway_base": gateway_base,
                "run_task_id": run_task_id,
                "priority": priority,
                "step_timeout_s": step_timeout_s,
                "sim_timeout_s": sim_timeout_s,
            },
        )

        online_start_ns = time.monotonic_ns()
        status = "completed"
        error_msg: str | None = None
        log_path = tau_root / "online.log"

        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                [str(TAU_PYTHON), "-u", str(runner_script), str(runner_cfg)],
                cwd=tau_root,
                env=self._build_env(),
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass
                proc.wait()
                status = "timeout"
                error_msg = f"Tau online simulation timed out after {timeout_s}s"
            except BaseException:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass
                proc.wait()
                raise
            else:
                if rc != 0:
                    status = "error"
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                    error_msg = f"Tau online simulation exited with code {rc}: {tail.strip()}"

        events = _read_jsonl(tau_root / "events.jsonl")
        open_reqs: dict[Any, dict[str, Any]] = {}
        open_tools: dict[Any, dict[str, Any]] = {}
        requests_spans: list[RequestSpan] = []
        tool_spans: list[ToolSpan] = []
        bounds: dict[str, int] = {}

        for ev in events:
            if ev.get("task_id") is not None and str(ev.get("task_id")) != inner_cid:
                continue
            typ = ev.get("event", "")
            if typ == "agent_phase_start":
                bounds.setdefault("agent_phase_start", int(ev["monotonic_ns"]))
            elif typ == "agent_phase_end":
                bounds["agent_phase_end"] = int(ev["monotonic_ns"])
            elif typ == "model_request_start":
                open_reqs[ev["request_seq"]] = ev
            elif typ == "model_request_end":
                orig = open_reqs.pop(ev["request_seq"], None)
                if orig is None:
                    continue
                http_status = int(ev.get("http_status") or 0)
                usage = ev.get("usage") or {}
                role = str(orig.get("wire_role") or orig.get("role") or "agent")
                if role not in ("agent", "user_simulator"):
                    role = "agent"
                req_ok = http_status == 200 and not ev.get("error")
                if not req_ok and status == "completed":
                    status = "error"
                    error_msg = f"Tau model request failed: status={http_status}, error={ev.get('error')}"
                rid = str(ev.get("response_id") or f"{run_task_id}-tau-req-{len(requests_spans) + 1}")
                requests_spans.append(
                    RequestSpan(
                        request_id=rid,
                        role=role,
                        turn=len(requests_spans) + 1,
                        start_ns=int(orig["monotonic_ns"]),
                        end_ns=int(ev["monotonic_ns"]),
                        input_tokens=int(usage.get("prompt_tokens") or 0),
                        output_tokens=int(usage.get("completion_tokens") or 0),
                        first_token_ns=None,
                        server_metrics=dict(ev.get("metrics") or {}),
                        status="completed" if req_ok else "error",
                    )
                )
            elif (
                typ == "tool_start"
                and ev.get("stage") == "live"
                and ev.get("requestor") in ("assistant", "agent")
            ):
                open_tools[ev["tool_id"]] = ev
            elif (
                typ == "tool_end"
                and ev.get("stage") == "live"
                and ev.get("requestor") in ("assistant", "agent")
            ):
                orig_t = open_tools.pop(ev["tool_id"], None)
                if orig_t is None:
                    continue
                tool_spans.append(
                    ToolSpan(
                        name=str(ev.get("tool") or "tau_tool"),
                        role="agent",
                        start_ns=int(orig_t["monotonic_ns"]),
                        end_ns=int(ev["monotonic_ns"]),
                        blocking=True,
                        status="error" if (ev.get("tool_error") or ev.get("error")) else "ok",
                        dispatched=True,
                        metadata={"tool_id": str(ev.get("tool_id") or "")},
                    )
                )

        for unfinished_t in open_tools.values():
            tool_spans.append(
                ToolSpan(
                    name=str(unfinished_t.get("tool") or "tau_tool"),
                    role="agent",
                    start_ns=int(unfinished_t["monotonic_ns"]),
                    end_ns=None,
                    blocking=True,
                    status="error",
                    dispatched=True,
                )
            )

        results_file = tau_root / "native/results.json"
        termination_reason: str | None = None
        if status == "completed":
            if not results_file.is_file():
                status = "error"
                error_msg = "Tau simulation exited without saving native/results.json"
            else:
                sims = json.loads(results_file.read_text(encoding="utf-8")).get("simulations") or []
                sim = next((s for s in sims if str(s.get("task_id")) == inner_cid), None)
                if sim is None:
                    status = "error"
                    error_msg = f"Simulation for task {cid} ({inner_cid}) missing from native/results.json"
                else:
                    termination_reason = str(sim.get("termination_reason") or "")
                    if "infrastructure_error" in termination_reason.lower():
                        status = "error"
                        error_msg = f"Tau simulation ended in {termination_reason}"

        online_end_ns = time.monotonic_ns()
        agent_start_ns = max(
            online_start_ns,
            bounds.get(
                "agent_phase_start",
                requests_spans[0].start_ns if requests_spans else online_start_ns,
            ),
        )
        agent_end_ns = min(
            online_end_ns,
            max(
                agent_start_ns,
                bounds.get(
                    "agent_phase_end",
                    requests_spans[-1].end_ns if requests_spans else online_end_ns,
                ),
            ),
        )

        for sp in requests_spans:
            sp.start_ns = max(online_start_ns, sp.start_ns)
            sp.end_ns = min(online_end_ns, max(sp.start_ns, sp.end_ns))
        for tsp in tool_spans:
            tsp.start_ns = max(online_start_ns, tsp.start_ns)
            if tsp.end_ns is not None:
                tsp.end_ns = min(online_end_ns, max(tsp.start_ns, tsp.end_ns))

        online_res = OnlineRunResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=cid,
            priority=priority,
            status=status,
            online_start_ns=online_start_ns,
            agent_start_ns=agent_start_ns,
            agent_end_ns=agent_end_ns,
            online_end_ns=online_end_ns,
            requests=requests_spans,
            tools=tool_spans,
            events=[],
            tools_complete=len(open_tools) == 0,
            error=error_msg,
            metadata={
                "termination_reason": termination_reason,
                "results_path": str(results_file),
                "online_evaluation_skipped": True,
            },
        )
        atomic_write_json(workdir / "online-result.json", online_res.to_dict())
        return online_res

    def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
        workdir = Path(workdir).resolve()
        tau_root = workdir / "tau"
        cid = str(case_id)
        results_path = tau_root / "native/results.json"
        grade_start_ns = time.monotonic_ns()

        online_path = workdir / "online-result.json"
        online_data = (
            json.loads(online_path.read_text(encoding="utf-8")) if online_path.is_file() else {}
        )

        if not results_path.is_file():
            grade_end_ns = time.monotonic_ns()
            res = GradeResult(
                run_task_id=run_task_id,
                benchmark=self.family,
                case_id=cid,
                grade_status="ungraded",
                score=None,
                passed=False,
                grade_start_ns=grade_start_ns,
                grade_end_ns=grade_end_ns,
                details={"online_status": online_data.get("status")},
                error=online_data.get("error") or "Missing Tau native/results.json",
            )
            atomic_write_json(workdir / "grade-result.json", res.to_dict())
            return res

        _domain, inner_cid = parse_tau_case_id(cid)
        grade_script = tau_root / "_offline_grade.py"
        grade_cfg = tau_root / "_offline_grade_config.json"
        grade_out = tau_root / "offline-grade-output.json"
        grade_script.write_text(_TAU_OFFLINE_GRADE, encoding="utf-8")
        atomic_write_json(
            grade_cfg,
            {
                "results_path": str(results_path),
                "case_id": inner_cid,
                "domain": _domain,
                "output_json": str(grade_out),
            },
        )

        log_path = tau_root / "grade.log"
        try:
            with log_path.open("w", encoding="utf-8") as log_file:
                subprocess.run(
                    [str(TAU_PYTHON), "-u", str(grade_script), str(grade_cfg)],
                    cwd=tau_root,
                    env={**self._build_env(), "TAU_DOMAIN": _domain},
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    timeout=300,
                    check=True,
                )
            grade_payload = json.loads(grade_out.read_text(encoding="utf-8"))
            reward = float(grade_payload["reward"])
            deferred_nl = bool(grade_payload.get("deferred_nl_assertions", False))
            if deferred_nl:
                passed = False
                grade_status = "deferred_llm_judge"
            else:
                passed = reward == 1.0
                grade_status = "graded"
            err: str | None = None
            details: dict[str, Any] = {
                "reward": reward,
                "deferred_nl_assertions": deferred_nl,
                "termination_reason": grade_payload.get("termination_reason"),
                "reward_info": grade_payload.get("reward_info"),
                "strict_replay": True,
            }
        except Exception as exc:
            reward = None
            passed = False
            grade_status = "error"
            tail = ""
            if log_path.is_file():
                try:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:].strip()
                except OSError:
                    tail = ""
            err = f"{type(exc).__name__}: {exc}" + (f" | {tail}" if tail else "")
            details = {"grade_log": str(log_path), "grade_log_tail": tail}
        finally:
            self.cleanup(cid, workdir)

        grade_end_ns = time.monotonic_ns()
        res = GradeResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=cid,
            grade_status=grade_status,
            score=reward,
            passed=passed,
            grade_start_ns=grade_start_ns,
            grade_end_ns=grade_end_ns,
            details=details,
            error=err,
        )
        atomic_write_json(workdir / "grade-result.json", res.to_dict())
        return res

    def cleanup(self, case_id: str, workdir: Path) -> dict[str, Any]:
        return {"cleaned": True, "family": self.family, "case_id": str(case_id)}
