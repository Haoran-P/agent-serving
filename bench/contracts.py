"""Frozen Interface Contracts for the 3-Layer Agent Serving Benchmark.

DO NOT MODIFY THIS FILE INSIDE WORKTREES WITHOUT LEAD ARCHITECT APPROVAL.

Layer 1 (Outer): Pluggable Benchmark Harness (`bench.plugins` + `bench.harness`)
  - Owns task preparation (`prepare`), arrival schedule (`ArrivalRow`), priority labels
    (`urgent` / `normal`), online execution dispatch (`run_online`), offline batch grading (`grade`),
    SLO/Slowdown/Goodput evaluation, and waveform rendering.
  - Communicates ONLY with Layer 2 (`gateway_url`), NEVER directly with Layer 3 (`vllm_url`).

Layer 2 (Middle): Task Scheduling Gateway (`bench.gateway`)
  - Receives task lifecycle notifications (`/v1/tasks/start`, `/v1/tasks/end`) and OpenAI-compatible
    model requests (`/v1/chat/completions`, `/tokenize`, `/v1/models`, `/health`) carrying task headers.
  - Current milestone implements `NoOpPolicy` (zero-delay pass-through) while recording exact
    gateway arrival/forward/end timestamps (`gateway-requests.jsonl`, `gateway-tasks.jsonl`) and
    exposing `SchedulerPolicy` for next-stage scheduling research.

Layer 3 (Inner): vLLM Serving Engine
  - Dedicated single-GPU vLLM instance instrumented with `BatchTraceWorker` and `ChatTiming`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import json
import shutil as _shutil
_shutil._USE_CP_SENDFILE = False
import os
from pathlib import Path
import threading
from typing import Any, Literal

# ============================================================================
# 1. Host Environment & Canonical Asset Paths
# ============================================================================
REPO_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_GLUE_DIR = REPO_ROOT / "external_glue"

def safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


_safe_exists = safe_exists
_safe_is_file = safe_is_file


PHR_ROOT = Path(os.environ.get("BENCH_HOME", "/root/phr"))
BENCH_ASSETS_ROOT = Path(os.environ.get("BENCH_ASSETS_ROOT", str(PHR_ROOT / "assets")))
BENCH_RUNTIME_ROOT = Path(os.environ.get("BENCH_RUNTIME_ROOT", str(PHR_ROOT)))
BENCH_RUNTIME_TMP = Path(os.environ.get("BENCH_RUNTIME_TMP", "/tmp"))
BENCH_FAST_SEEDS_ROOT = Path(os.environ.get("BENCH_FAST_SEEDS_ROOT", str(BENCH_RUNTIME_ROOT / "seeds")))
BENCH_ENVS_ROOT = Path(os.environ.get("BENCH_ENVS_ROOT", "")) if os.environ.get("BENCH_ENVS_ROOT") else None

THUNDER_DIR = Path(os.environ.get("BENCH_THUNDER_DIR", str(PHR_ROOT / "thunderagent-env")))
CONDA_ENV_DIR = Path(
    os.environ.get(
        "BENCH_CONDA_ENV_DIR",
        str((BENCH_ENVS_ROOT / "thunderagent") if BENCH_ENVS_ROOT else (THUNDER_DIR / ".conda/envs/thunderagent")),
    )
)
GATEWAY_PYTHON = Path(os.environ.get("GATEWAY_PYTHON", str(CONDA_ENV_DIR / "bin/python")))
VLLM_BIN = Path(os.environ.get("VLLM_BIN", str(CONDA_ENV_DIR / "bin/vllm")))
DEFAULT_MODEL_PATH = Path(
    os.environ.get(
        "BENCH_MODEL_PATH",
        str((PHR_ROOT / "models/Qwen3.6-35B-A3B") if _safe_exists(PHR_ROOT / "models/Qwen3.6-35B-A3B") else (THUNDER_DIR / "models/Qwen3.6-35B-A3B")),
    )
)
DEFAULT_MODEL_ID = os.environ.get("BENCH_MODEL_ID", "Qwen3.6-35B-A3B")


def get_active_model_id() -> str:
    """Return the active BENCH_MODEL_ID env override if set, falling back to DEFAULT_MODEL_ID."""
    val = os.environ.get("BENCH_MODEL_ID", "").strip()
    return val if val else DEFAULT_MODEL_ID

PROOT_BIN = Path(os.environ.get("BENCH_PROOT_BIN", str(PHR_ROOT / "bin/proot")))
UMOCI_BIN_DEFAULT = Path(
    os.environ.get(
        "BENCH_UMOCI_BIN",
        str((PHR_ROOT / "bin/umoci") if _safe_is_file(PHR_ROOT / "bin/umoci") else (THUNDER_DIR / "tools/umoci/usr/bin/umoci")),
    )
)

SLO_OUTPUTS_DIR = PHR_ROOT / "outputs/agent_serving_slo"
WAVEFORM_LEGACY_DIR = Path(
    os.environ.get(
        "BENCH_WAVEFORM_DIR",
        str((EXTERNAL_GLUE_DIR / "waveform") if safe_is_dir(EXTERNAL_GLUE_DIR / "waveform") else (SLO_OUTPUTS_DIR / "task-waveform")),
    )
)
LEGACY_SOLO_PROFILES_4FAMILY_PATH = SLO_OUTPUTS_DIR / "solo-calibration-20261128/solo_profiles.json"
_DEFAULT_SOLO_REL = (
    "data/solo_profiles_6family_nscc_native.json"
    if safe_is_file(REPO_ROOT / "data/solo_profiles_6family_nscc_native.json")
    else (
        "data/solo_profiles_5family_nscc_native.json"
        if safe_is_file(REPO_ROOT / "data/solo_profiles_5family_nscc_native.json")
        else "data/solo_profiles_5family.json"
    )
)
SOLO_PROFILES_PATH = Path(
    os.environ.get("BENCH_SOLO_PROFILES_PATH", str(REPO_ROOT / _DEFAULT_SOLO_REL))
)

SMOKE_DIR = PHR_ROOT / "outputs/m0-smoke"
SAB_ROOT = Path(
    os.environ.get(
        "BENCH_SAB_GLUE_DIR",
        str((EXTERNAL_GLUE_DIR / "sab") if safe_is_dir(EXTERNAL_GLUE_DIR / "sab") else (PHR_ROOT / "sab")),
    )
)
SWE_PYTHON = Path(
    os.environ.get(
        "SWE_PYTHON",
        str((BENCH_ENVS_ROOT / "swe-eval/bin/python") if BENCH_ENVS_ROOT else (THUNDER_DIR / ".venvs/swe-eval/bin/python")),
    )
)
BFCL_PYTHON = Path(
    os.environ.get(
        "BFCL_PYTHON",
        str((BENCH_ENVS_ROOT / "bfcl-venv/bin/python") if BENCH_ENVS_ROOT else (SMOKE_DIR / "bfcl/full-v4-qwen36/bfcl-venv/bin/python")),
    )
)
TAU_PYTHON = Path(
    os.environ.get(
        "TAU_PYTHON",
        str((BENCH_ENVS_ROOT / "tau-venv/bin/python") if BENCH_ENVS_ROOT else (SMOKE_DIR / "tau/.venv/bin/python")),
    )
)
HOTPOT_PYTHON = Path(
    os.environ.get(
        "HOTPOT_PYTHON",
        str(
            (BENCH_ENVS_ROOT / "hotpot-venv/bin/python")
            if (BENCH_ENVS_ROOT and safe_is_file(BENCH_ENVS_ROOT / "hotpot-venv/bin/python"))
            else (
                (BENCH_ENVS_ROOT / "tau-venv/bin/python")
                if BENCH_ENVS_ROOT
                else (SMOKE_DIR / "via-hotpotqa-smoke/.venv/bin/python")
            )
        ),
    )
)
TAC_TURN30_DIR = Path(
    os.environ.get(
        "BENCH_TAC_TURN30_DIR",
        str((EXTERNAL_GLUE_DIR / "tac") if safe_is_dir(EXTERNAL_GLUE_DIR / "tac") else (SMOKE_DIR / "tac/qwen36-tac-turn30")),
    )
)
TAC_WORKER_ENV_REPAIR_DIR = Path(
    os.environ.get(
        "BENCH_TAC_WORKER_BUNDLE_DIR",
        str((EXTERNAL_GLUE_DIR / "tac/worker_bundle") if safe_is_dir(EXTERNAL_GLUE_DIR / "tac/worker_bundle") else (TAC_TURN30_DIR / "qwen36-tac-env-repair")),
    )
)
TAC_JUDGE_PYTHON = Path(
    os.environ.get(
        "TAC_JUDGE_PYTHON",
        str((BENCH_ENVS_ROOT / "cpython-3.12/bin/python3.12") if BENCH_ENVS_ROOT else "/root/.local/bin/python3.12"),
    )
)
SYSTEM_PYTHON = Path(os.environ.get("SYSTEM_PYTHON", "/usr/bin/python3"))

DEFAULT_GATEWAY_HOST = "127.0.0.1"
DEFAULT_GATEWAY_PORT = 18110
DEFAULT_VLLM_HOST = "127.0.0.1"
DEFAULT_VLLM_PORT = 18120
SUPPORTED_ENGINES: tuple[str, ...] = ("vllm", "sglang", "lmdeploy", "trtllm")
DEFAULT_ENGINE = "vllm"
DEFAULT_MAX_MODEL_LEN = 65536

# ============================================================================
# 2. Wire Protocol Constants (Layer 1 -> Layer 2)
# ============================================================================
PriorityLevel = Literal["urgent", "normal"]
VALID_PRIORITIES: tuple[str, ...] = ("urgent", "normal")

TaskRole = Literal["agent", "user_simulator"]
VALID_ROLES: tuple[str, ...] = ("agent", "user_simulator")

BenchmarkFamily = Literal["swe", "sab", "tau", "bfcl", "tac", "hotpotqa"]
ACTIVE_OFFLINE_FAMILIES: tuple[str, ...] = ("swe", "sab", "tau", "bfcl", "tac", "hotpotqa")
ALL_FAMILIES: tuple[str, ...] = ("swe", "sab", "tau", "bfcl", "tac", "hotpotqa")

# Mandatory HTTP headers attached by Layer 1 plugins on requests to Layer 2 Gateway
HDR_TASK_ID = "X-Task-Id"
HDR_TASK_PRIORITY = "X-Task-Priority"
HDR_TASK_ROLE = "X-Task-Role"

# Gateway HTTP Endpoints
ROUTE_TASK_START = "/v1/tasks/start"
ROUTE_TASK_END = "/v1/tasks/end"
ROUTE_CHAT_COMPLETIONS = "/v1/chat/completions"
ROUTE_TOKENIZE = "/tokenize"
ROUTE_MODELS = "/v1/models"
ROUTE_HEALTH = "/health"

# Standard trace filenames inside a benchmark `run_dir`
FILE_ARRIVALS_CSV = "arrivals.csv"
FILE_RUN_CONFIG_JSON = "run-config.json"
FILE_RUN_START_JSON = "run-start.json"
FILE_RUN_END_JSON = "run-end.json"
FILE_RUN_DEVICE_JSON = "run-device.json"
FILE_GATEWAY_TASKS_JSONL = "gateway-tasks.jsonl"
FILE_GATEWAY_REQUESTS_JSONL = "gateway-requests.jsonl"
FILE_VLLM_HTTP_JSONL = "http-requests.jsonl"
FILE_VLLM_WORKER_JSONL = "gpu-worker-steps.jsonl"
FILE_ENGINE_SAMPLES_JSONL = "engine-samples.jsonl"
FILE_GPU_SAMPLES_JSONL = "gpu-samples.jsonl"
FILE_METRICS_INITIAL_PROM = "metrics-initial.prom"
FILE_METRICS_FINAL_PROM = "metrics-final.prom"
FILE_DATA_AUDIT_JSON = "data-path-audit.json"
FILE_OBSERVATIONS_JSON = "agent-observations.json"
FILE_SLO_REPORT_JSON = "slo-evaluation.json"

DEFAULT_KAPPA_THRESHOLDS: tuple[float, ...] = (1.5, 2.0, 3.0, 5.0, 10.0)


# ============================================================================
# 3. Data Schemas (JSON / CSV Serializable)
# ============================================================================
def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via same-directory temp file rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


@dataclass
class ArrivalRow:
    """One row of the deterministic outer arrival schedule (`arrivals.csv`)."""

    seq_id: int
    run_task_id: str              # Globally unique within a run, e.g. "seq_0001"
    offset_s: float               # Nonnegative release offset relative to run-start monotonic origin
    benchmark: str                # One of ALL_FAMILIES
    case_id: str                  # Dataset-native task identifier (NEVER sent to Gateway!)
    priority: str                 # "urgent" | "normal"
    is_scored: int = 1            # 1 = scored window, 0 = warmup/drain background
    solo_agent_s: float = 0.0     # Calibrated Solo denominator (NEVER sent to Gateway!)
    deadline_s: float | None = None
    scenario_tag: str = ""

    def validate(self) -> None:
        if self.seq_id < 1 or not self.run_task_id.strip():
            raise ValueError(f"Invalid seq_id or run_task_id: {self}")
        if self.offset_s < 0:
            raise ValueError(f"Negative offset_s in {self.run_task_id}")
        if self.benchmark not in ALL_FAMILIES:
            raise ValueError(f"Unknown benchmark {self.benchmark!r}")
        if self.priority not in VALID_PRIORITIES:
            raise ValueError(f"Invalid priority {self.priority!r}")
        if self.is_scored not in (0, 1):
            raise ValueError(f"is_scored must be 0 or 1, got {self.is_scored}")
        if self.solo_agent_s <= 0:
            raise ValueError(f"solo_agent_s must be positive for {self.run_task_id}: {self.solo_agent_s}")


@dataclass
class TaskStartPayload:
    """Wire payload for `POST /v1/tasks/start` (strict information boundary!).

    IMPORTANT PRIVACY INVARIANT:
    `solo_agent_s` and dataset `case_id` MUST NEVER appear in this payload.
    `benchmark` is populated ONLY when `expose_benchmark_hint=True` in run config.
    """

    run_task_id: str
    priority: str
    submitted_ns: int
    deadline_s: float | None = None
    benchmark: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskEndPayload:
    """Wire payload for `POST /v1/tasks/end`."""

    run_task_id: str
    finished_ns: int
    status: str  # "completed" | "error" | "timeout"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RequestSpan:
    """Client-side observation of a single `/v1/chat/completions` call."""

    request_id: str
    role: str                     # "agent" | "user_simulator"
    turn: int
    start_ns: int
    end_ns: int
    input_tokens: int
    output_tokens: int
    first_token_ns: int | None = None
    server_metrics: dict[str, Any] = field(default_factory=dict)
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ToolSpan:
    """Client-side observation of a single tool invocation during online solving."""

    name: str
    role: str
    start_ns: int
    end_ns: int | None
    blocking: bool = True
    status: str = "ok"
    dispatched: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StageSpan:
    """Auxiliary non-tool span strictly inside `[online_start_ns, online_end_ns]`."""

    label: str
    category: str
    start_ns: int
    end_ns: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OnlineRunResult:
    """Output of `BenchmarkPlugin.run_online()` saved to `<workdir>/online-result.json`.

    Must satisfy monotonic bounds:
    `online_start_ns <= agent_start_ns <= agent_end_ns <= online_end_ns`,
    and every request/tool/event span must lie within `[online_start_ns, online_end_ns]`.
    """

    run_task_id: str
    benchmark: str
    case_id: str
    priority: str
    status: str                   # "completed" | "error" | "timeout"
    online_start_ns: int
    agent_start_ns: int
    agent_end_ns: int
    online_end_ns: int
    requests: list[RequestSpan] = field(default_factory=list)
    tools: list[ToolSpan] = field(default_factory=list)
    events: list[StageSpan] = field(default_factory=list)
    tools_complete: bool = True
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GradeResult:
    """Output of offline `BenchmarkPlugin.grade()` saved to `<workdir>/grade-result.json`."""

    run_task_id: str
    benchmark: str
    case_id: str
    grade_status: str             # "graded" | "ungraded" | "error"
    score: float | None           # Normalized [0.0, 1.0]
    passed: bool                  # True iff task fully succeeded per native benchmark criterion
    grade_start_ns: int
    grade_end_ns: int
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskContext:
    """In-memory Task Control Block (TCB) maintained by Layer 2 Gateway."""

    run_task_id: str
    priority: str
    submitted_ns: int
    gateway_registered_ns: int
    deadline_s: float | None = None
    benchmark: str | None = None
    turn_count: int = 0
    in_flight_requests: int = 0
    last_prompt_tokens: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    last_response_end_ns: int | None = None
    state: str = "ARRIVED"        # ARRIVED | IN_LLM | TOOL_WAITING | FINISHED
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class GatewayRequestRecord:
    """One JSONL record written by Layer 2 Gateway to `gateway-requests.jsonl`."""

    run_task_id: str
    priority: str
    role: str
    turn_index: int
    request_id: str | None
    streamed: bool
    http_status: int
    gateway_arrival_ns: int
    gateway_forward_ns: int
    gateway_first_byte_ns: int | None
    gateway_end_ns: int
    gateway_hold_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ============================================================================
# 4. Abstract Base Classes
# ============================================================================
class SchedulerPolicy(ABC):
    """Pluggable scheduling hook inside Layer 2 Gateway."""

    @abstractmethod
    async def on_task_start(self, ctx: TaskContext) -> None:
        """Called when Layer 1 registers a newly arrived task via `/v1/tasks/start`."""

    @abstractmethod
    async def before_llm_request(
        self,
        ctx: TaskContext,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Called upon `/v1/chat/completions` arrival before forwarding to Layer 3 vLLM.

        A real scheduler may `await` here to hold/queue a turn or inject vLLM `priority`.
        `NoOpPolicy` returns `(payload, headers)` immediately without blocking.
        """

    @abstractmethod
    async def after_llm_response(self, ctx: TaskContext, record: GatewayRequestRecord) -> None:
        """Called when the `/v1/chat/completions` response finishes streaming/returning."""

    @abstractmethod
    async def on_task_end(self, ctx: TaskContext, status: str) -> None:
        """Called when Layer 1 signals `/v1/tasks/end`."""


class BenchmarkPlugin(ABC):
    """Pluggable 3-stage adapter for a single benchmark family in Layer 1."""

    family: str

    @abstractmethod
    def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
        """Stage 1 (Pre-benchmark): Prepare isolated sandbox, inputs, and baseline checks.

        MUST NOT send any requests to the Gateway or vLLM.
        """

    @abstractmethod
    def run_online(
        self,
        run_task_id: str,
        case_id: str,
        priority: str,
        workdir: Path,
        gateway_url: str,
        timeout_s: float = 1800.0,
    ) -> OnlineRunResult:
        """Stage 2 (Live Serving Window): Execute native agent/tool loop against `gateway_url`.

        - Attach `X-Task-Id: <run_task_id>`, `X-Task-Priority: <priority>`, and
          `X-Task-Role: <agent|user_simulator>` on all HTTP calls to `gateway_url`.
        - Do NOT invoke `/v1/tasks/start` or `/v1/tasks/end` inside `run_online`
          (the central `orchestrator` wraps `run_online` with `/v1/tasks/start` and `/v1/tasks/end`).
        - Do NOT run offline official grading here; write `online-result.json` and return `OnlineRunResult`.
        """

    @abstractmethod
    def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
        """Stage 3 (Post-serving Batch Grading): Compute official native score offline.

        MUST NOT send any requests to the tested vLLM or Gateway.
        Writes `grade-result.json` and cleans up heavy temporary rootfs via `cleanup()`.
        """

    def cleanup(self, case_id: str, workdir: Path) -> dict[str, Any]:
        """Idempotently remove heavy unpacked rootfs directories while retaining artifacts."""
        return {"cleaned": True}

    def teardown_run(self) -> dict[str, Any]:
        """Optional run-level teardown invoked once by `orchestrator` after Stage 3 completes or aborts."""
        return {}
