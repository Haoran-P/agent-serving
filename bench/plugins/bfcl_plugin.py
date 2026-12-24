"""Three-stage BenchmarkPlugin for Berkeley Function Calling Leaderboard V4 (`bfcl`).

Separates:
1. `prepare`: Validates `case_id` against local BFCL V4 JSONL data and writes `input-id.json`.
2. `run_online`: Runs `adapter.py generate` via `BFCL_PYTHON` against `{gateway_url}/v1` with
   Gateway task headers (`X-Task-Id`, `X-Task-Priority`, `X-Task-Role: agent`) and interactive
   simulator tool-timing probes, without running `evaluate`.
3. `grade`: Runs `adapter.py evaluate --partial-eval` offline (network-blocked) and extracts
   official `correct_count`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any
from urllib.parse import urlsplit

from bench.contracts import (
    BENCH_ASSETS_ROOT,
    BFCL_PYTHON,
    EXTERNAL_GLUE_DIR,
    HDR_TASK_ID,
    HDR_TASK_PRIORITY,
    HDR_TASK_ROLE,
    SMOKE_DIR,
    VALID_PRIORITIES,
    BenchmarkPlugin,
    GradeResult,
    OnlineRunResult,
    RequestSpan,
    StageSpan,
    ToolSpan,
    atomic_write_json,
)

def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


BFCL_DIR = Path(
    os.environ.get(
        "BENCH_BFCL_GLUE_DIR",
        str((EXTERNAL_GLUE_DIR / "bfcl") if _safe_is_dir(EXTERNAL_GLUE_DIR / "bfcl") else (SMOKE_DIR / "bfcl/full-v4-qwen36")),
    )
)
BFCL_OFFICIAL = Path(
    os.environ.get(
        "BENCH_BFCL_OFFICIAL",
        str((BENCH_ASSETS_ROOT / "bfcl/official") if _safe_is_dir(BENCH_ASSETS_ROOT / "bfcl/official") else (SMOKE_DIR / "bfcl/official")),
    )
)
BFCL_DATA_DIR = BFCL_OFFICIAL / "bfcl_eval/data"
NON_SCORING_CATEGORIES = frozenset({"format_sensitivity", "memory", "web_search"})


def _normalize_gateway_base(gateway_url: str) -> str:
    raw = gateway_url.strip().rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-3].rstrip("/")
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid gateway_url: {gateway_url!r}")
    return raw


def _extract_bfcl_category(case_id: str) -> str:
    if "_" not in case_id:
        raise ValueError(f"Malformed BFCL case_id {case_id!r}")
    category = case_id.rsplit("_", 1)[0]
    if not category or category in NON_SCORING_CATEGORIES:
        raise ValueError(f"Unsupported or non-scoring BFCL category {category!r} for {case_id!r}")
    return category


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


_ONLINE_RUNNER_SOURCE = '''"""Isolated online generation runner for one BFCL V4 case."""
from __future__ import annotations

import ast
from functools import wraps
import importlib.util
from inspect import signature
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns
from urllib.parse import urlsplit

import httpx

CONFIG = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
RUN_ROOT = Path(CONFIG["bfcl_root"]).resolve()
CASE_ID = CONFIG["case_id"]
ENDPOINT = CONFIG["v1_endpoint"]
GATEWAY_BASE = CONFIG["gateway_base"]
HEADERS = CONFIG["headers"]
BFCL_DIR = Path(CONFIG["bfcl_dir"])
BFCL_OFFICIAL = Path(CONFIG["bfcl_official"])

GW_PARSED = urlsplit(GATEWAY_BASE)


def _atomic_write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    tmp.replace(path)


def _make_http_hooks(rows: list[dict]) -> dict:
    def on_request(request: httpx.Request) -> None:
        if (
            request.url.scheme != GW_PARSED.scheme
            or request.url.host != GW_PARSED.hostname
            or request.url.port != GW_PARSED.port
        ):
            raise RuntimeError(f"Blocked unexpected external HTTP call in BFCL online run: {request.url}")
        for k, v in HEADERS.items():
            request.headers[k] = v
        if request.url.path.rstrip("/").endswith("/chat/completions"):
            request.extensions["metrics_started_ns"] = monotonic_ns()

    def on_response(response: httpx.Response) -> None:
        begin = response.request.extensions.get("metrics_started_ns")
        if begin is None:
            return
        row: dict = {
            "start_ns": begin,
            "role": HEADERS.get("X-Task-Role", "agent"),
            "http_status": response.status_code,
            "client_request_id": response.request.headers.get("X-Request-Id"),
        }
        rows.append(row)

        def extract(obj: dict, at_ns: int) -> None:
            if obj.get("id"):
                row["request_id"] = obj["id"]
            usage = obj.get("usage")
            if isinstance(usage, dict):
                row["input_tokens"] = int(usage.get("prompt_tokens") or 0)
                row["output_tokens"] = int(usage.get("completion_tokens") or 0)
            choices = obj.get("choices") or []
            choice = choices[0] if choices else {}
            metrics = obj.get("metrics") or (choice.get("metrics") if isinstance(choice, dict) else None)
            if isinstance(metrics, dict):
                row["server_metrics"] = metrics
            delta = choice.get("delta") if isinstance(choice, dict) else None
            if isinstance(delta, dict) and any(
                delta.get(k) for k in ("content", "reasoning", "reasoning_content", "tool_calls")
            ):
                row.setdefault("first_token_ns", at_ns)

        underlying = response.stream
        streaming = "event-stream" in response.headers.get("content-type", "").lower()

        class ObservedStream(httpx.SyncByteStream):
            def __init__(self) -> None:
                self._underlying = underlying
                self._response = response
                self._row = row

            def __iter__(self):
                buf = b""
                stream_finished = False
                saw_done = False
                try:
                    for block in self._underlying:
                        buf += block
                        if streaming:
                            while b"\\n" in buf:
                                line, buf = buf.split(b"\\n", 1)
                                stripped = line.strip()
                                if stripped.startswith(b"data:"):
                                    data_part = stripped[5:].strip()
                                    if data_part == b"[DONE]":
                                        saw_done = True
                                    elif data_part:
                                        try:
                                            parsed = json.loads(data_part)
                                        except ValueError:
                                            parsed = None
                                        if isinstance(parsed, dict):
                                            extract(parsed, monotonic_ns())
                        yield block
                    if streaming and buf.strip():
                        stripped = buf.strip()
                        if stripped.startswith(b"data:"):
                            data_part = stripped[5:].strip()
                            if data_part == b"[DONE]":
                                saw_done = True
                            elif data_part:
                                try:
                                    parsed = json.loads(data_part)
                                except ValueError:
                                    parsed = None
                                if isinstance(parsed, dict):
                                    extract(parsed, monotonic_ns())
                    elif not streaming and self._response.is_success and buf.strip():
                        try:
                            parsed = json.loads(buf)
                        except ValueError:
                            parsed = None
                        if isinstance(parsed, dict):
                            extract(parsed, monotonic_ns())
                    stream_finished = True
                except GeneratorExit:
                    if streaming and saw_done:
                        stream_finished = True
                    raise
                finally:
                    if not stream_finished:
                        self._row["stream_error"] = True
                    self._row["end_ns"] = monotonic_ns()

            def close(self) -> None:
                self._underlying.close()

        response.stream = ObservedStream()

    return {"request": [on_request], "response": [on_response]}


def install_bfcl_tool_probe(base_handler_mod, tools: list[dict]) -> None:
    original = base_handler_mod.execute_multi_turn_func_call
    call_sig = signature(original)

    @wraps(original)
    def dispatch(func_call_list, *args, **kwargs):
        bound = call_sig.bind(func_call_list, *args, **kwargs).arguments
        if not func_call_list or bound.get("is_evaL_run"):
            return original(func_call_list, *args, **kwargs)
        spans: list[dict] = []

        class MeasuredCalls(list):
            def __iter__(self):
                for statement in super().__iter__():
                    try:
                        node = ast.parse(statement, mode="eval").body.func
                        name = ast.unparse(node)
                    except (ValueError, SyntaxError, AttributeError):
                        name = "unparsed BFCL call"
                    span = {
                        "name": name,
                        "role": "agent",
                        "blocking": True,
                        "dispatched": True,
                        "start_ns": monotonic_ns(),
                    }
                    spans.append(span)
                    try:
                        yield statement
                    finally:
                        span["end_ns"] = monotonic_ns()

        try:
            results, instances = original(MeasuredCalls(func_call_list), *args, **kwargs)
        except Exception:
            for sp in spans:
                sp["status"] = "error"
            raise
        else:
            for sp, res in zip(spans, results):
                sp["status"] = "error" if str(res).startswith("Error during execution:") else "ok"
            return results, instances
        finally:
            tools.extend(spans)

    base_handler_mod.execute_multi_turn_func_call = dispatch


def main() -> None:
    sys.path.insert(0, str(BFCL_OFFICIAL))
    from bfcl_eval.model_handler import base_handler
    from bfcl_eval.utils import contain_multi_turn_interaction

    calls: list[dict] = []
    tools: list[dict] = []
    hooks = _make_http_hooks(calls)
    old_init = httpx.Client.__init__

    @wraps(old_init)
    def patched_init(client, *args, **kwargs):
        configured = kwargs.get("event_hooks") or {}
        kwargs["event_hooks"] = {
            k: [*configured.get(k, []), *fns] for k, fns in hooks.items()
        }
        old_init(client, *args, **kwargs)

    httpx.Client.__init__ = patched_init
    install_bfcl_tool_probe(base_handler, tools)

    os.environ["BENCH_BFCL_OFFICIAL"] = str(BFCL_OFFICIAL)
    sys.path.insert(0, str(BFCL_DIR))
    spec = importlib.util.spec_from_file_location("bfcl_adapter", BFCL_DIR / "adapter.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)

    sys.argv = [
        "adapter.py",
        "generate",
        "--run-root",
        str(RUN_ROOT),
        "--id-file",
        str(RUN_ROOT / "input-id.json"),
        "--endpoint",
        ENDPOINT,
        "--threads",
        "1",
    ]
    try:
        adapter.main()
    finally:
        _atomic_write(
            RUN_ROOT / "adapter-http-tools.json",
            {
                "requests": calls,
                "tools": tools,
                "tool_execution_mode": (
                    "interactive_official_simulator"
                    if contain_multi_turn_interaction(CASE_ID)
                    else "single_turn_prediction_only"
                ),
            },
        )


if __name__ == "__main__":
    main()
'''

_OFFLINE_GRADE_SOURCE = '''"""Offline BFCL evaluator with strict network block."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import socket
import sys

CONFIG = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
RUN_ROOT = Path(CONFIG["bfcl_root"]).resolve()
BFCL_DIR = Path(CONFIG["bfcl_dir"])
BFCL_OFFICIAL = Path(CONFIG["bfcl_official"])


def _deny_network(*_args, **_kwargs):
    raise RuntimeError("Network access is strictly forbidden during BFCL offline grading")


socket.socket.connect = _deny_network  # type: ignore[method-assign]
socket.create_connection = _deny_network  # type: ignore[assignment]

os.environ["BENCH_BFCL_OFFICIAL"] = str(BFCL_OFFICIAL)
sys.path.insert(0, str(BFCL_OFFICIAL))
sys.path.insert(0, str(BFCL_DIR))
spec = importlib.util.spec_from_file_location("bfcl_adapter_grade", BFCL_DIR / "adapter.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)

sys.argv = [
    "adapter.py",
    "evaluate",
    "--partial-eval",
    "--run-root",
    str(RUN_ROOT),
    "--id-file",
    str(RUN_ROOT / "input-id.json"),
    "--endpoint",
    "http://127.0.0.1:18100/v1",
    "--threads",
    "1",
]
adapter.main()
'''


class BFCLPlugin(BenchmarkPlugin):
    """Layer 1 3-stage adapter for BFCL V4."""

    family = "bfcl"

    def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
        if not BFCL_PYTHON.is_file():
            raise FileNotFoundError(f"BFCL Python environment not found: {BFCL_PYTHON}")
        if not (BFCL_DIR / "adapter.py").is_file():
            raise FileNotFoundError(f"BFCL adapter not found: {BFCL_DIR / 'adapter.py'}")

        category = _extract_bfcl_category(case_id)
        data_file = BFCL_DATA_DIR / f"BFCL_v4_{category}.json"
        if not data_file.is_file():
            raise ValueError(f"BFCL data file missing for {case_id!r}: {data_file}")

        entries = _read_jsonl(data_file)
        matched = next((row for row in entries if row.get("id") == case_id), None)
        if matched is None:
            raise ValueError(f"BFCL case_id {case_id!r} not found in {data_file}")

        workdir = Path(workdir).resolve()
        bfcl_root = workdir / "bfcl"
        if (bfcl_root / "telemetry.jsonl").exists() or (bfcl_root / "result").exists():
            raise FileExistsError(f"BFCL workdir already contains execution state: {bfcl_root}")

        bfcl_root.mkdir(parents=True, exist_ok=True)
        id_payload = {category: [case_id]}
        atomic_write_json(bfcl_root / "input-id.json", id_payload)

        meta = {
            "benchmark": self.family,
            "case_id": case_id,
            "category": category,
            "source_file": str(data_file),
            "bfcl_root": str(bfcl_root),
            "python": str(BFCL_PYTHON),
        }
        atomic_write_json(workdir / "prepare-meta.json", meta)
        return meta

    def _build_env(self, bfcl_root: Path) -> dict[str, str]:
        hf_cache = (
            BFCL_OFFICIAL.parent / "hf-cache"
            if (BFCL_OFFICIAL.parent / "hf-cache").is_dir()
            else BFCL_DIR / "hf-cache"
        )
        return {
            **os.environ,
            "BENCH_BFCL_OFFICIAL": str(BFCL_OFFICIAL),
            "BENCH_BFCL_GLUE_DIR": str(BFCL_DIR),
            "OPENAI_API_KEY": "local-only",
            "NO_PROXY": "127.0.0.1,localhost,::1",
            "no_proxy": "127.0.0.1,localhost,::1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "HF_HOME": str(hf_cache),
            "BFCL_PROJECT_ROOT": str(bfcl_root),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }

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
        bfcl_root = workdir / "bfcl"
        if not (bfcl_root / "input-id.json").is_file():
            raise RuntimeError(f"BFCL workdir is not prepared (missing input-id.json): {workdir}")

        gateway_base = _normalize_gateway_base(gateway_url)
        v1_endpoint = f"{gateway_base}/v1"

        runner_script = bfcl_root / "_online_runner.py"
        runner_cfg = bfcl_root / "_online_config.json"
        runner_script.write_text(_ONLINE_RUNNER_SOURCE, encoding="utf-8")
        atomic_write_json(
            runner_cfg,
            {
                "bfcl_root": str(bfcl_root),
                "case_id": case_id,
                "gateway_base": gateway_base,
                "v1_endpoint": v1_endpoint,
                "bfcl_dir": str(BFCL_DIR),
                "bfcl_official": str(BFCL_OFFICIAL),
                "headers": {
                    HDR_TASK_ID: run_task_id,
                    HDR_TASK_PRIORITY: priority,
                    HDR_TASK_ROLE: "agent",
                },
            },
        )

        online_start_ns = time.monotonic_ns()
        status = "completed"
        error_msg: str | None = None
        log_path = bfcl_root / "generate.log"

        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                [str(BFCL_PYTHON), "-u", str(runner_script), str(runner_cfg)],
                cwd=bfcl_root,
                env=self._build_env(bfcl_root),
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
                error_msg = f"BFCL generate timed out after {timeout_s}s"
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
                    error_msg = f"BFCL generate exited with code {rc}: {tail.strip()}"

        telemetry = _read_jsonl(bfcl_root / "telemetry.jsonl")
        http_tools_path = bfcl_root / "adapter-http-tools.json"
        http_tools = (
            json.loads(http_tools_path.read_text(encoding="utf-8"))
            if http_tools_path.is_file()
            else {"requests": [], "tools": []}
        )

        case_starts = [
            r
            for r in telemetry
            if r.get("case_id") == case_id and r.get("kind") == "case" and r.get("event") == "start"
        ]
        case_ends = [
            r
            for r in telemetry
            if r.get("case_id") == case_id and r.get("kind") == "case" and r.get("event") == "end"
        ]
        tel_req_ends = [
            r
            for r in telemetry
            if r.get("case_id") == case_id and r.get("kind") == "request" and r.get("event") == "end"
        ]

        requests_spans: list[RequestSpan] = []
        raw_calls = http_tools.get("requests") or []
        for idx, call in enumerate(raw_calls, 1):
            c_start = int(call.get("start_ns") or online_start_ns)
            c_end = int(call.get("end_ns") or max(c_start, time.monotonic_ns()))
            http_status = int(call.get("http_status") or 0)
            req_status = "completed" if (http_status == 200 and not call.get("stream_error")) else "error"
            if req_status != "completed" and status == "completed":
                status = "error"
                if call.get("stream_error"):
                    error_msg = f"BFCL HTTP call {idx} failed mid-stream after status {http_status}"
                else:
                    error_msg = f"BFCL HTTP call {idx} returned status {http_status}"
            rid = str(call.get("request_id") or call.get("client_request_id") or f"{run_task_id}-req-{idx}")
            ft_ns = call.get("first_token_ns")
            if ft_ns is not None:
                ft_ns = max(c_start, min(int(ft_ns), c_end))
            requests_spans.append(
                RequestSpan(
                    request_id=rid,
                    role="agent",
                    turn=idx,
                    start_ns=c_start,
                    end_ns=c_end,
                    input_tokens=int(call.get("input_tokens") or 0),
                    output_tokens=int(call.get("output_tokens") or 0),
                    first_token_ns=ft_ns,
                    server_metrics=dict(call.get("server_metrics") or {}),
                    status=req_status,
                )
            )

        tool_spans: list[ToolSpan] = []
        for raw_t in http_tools.get("tools") or []:
            t_start = int(raw_t["start_ns"])
            t_end_raw = raw_t.get("end_ns")
            t_end = int(t_end_raw) if t_end_raw is not None else None
            tool_spans.append(
                ToolSpan(
                    name=str(raw_t.get("name") or "bfcl_tool"),
                    role="agent",
                    start_ns=t_start,
                    end_ns=t_end,
                    blocking=bool(raw_t.get("blocking", True)),
                    status=str(raw_t.get("status") or "ok"),
                    dispatched=bool(raw_t.get("dispatched", True)),
                )
            )

        # Detect silent inference errors swallowed by bfcl_eval worker threads
        if status == "completed":
            if not case_starts or not case_ends or case_ends[-1].get("status") != "ok":
                status = "error"
                error_msg = "BFCL case generation span missing or failed"
            elif any(r.get("status") != "ok" for r in tel_req_ends):
                status = "error"
                error_msg = "BFCL telemetry reported a failed model request"
            elif not requests_spans:
                status = "error"
                error_msg = "BFCL generation completed with zero observed HTTP requests"
            else:
                result_files = list((bfcl_root / "result").rglob("*.json"))
                if not result_files:
                    status = "error"
                    error_msg = "BFCL generation wrote no result JSON file"
                else:
                    gen_rows = _read_jsonl(result_files[0])
                    entry = next((r for r in gen_rows if r.get("id") == case_id), None)
                    if entry is None:
                        status = "error"
                        error_msg = f"BFCL result entry missing for {case_id}"
                    elif isinstance(entry.get("result"), str) and entry["result"].startswith(
                        "Error during inference:"
                    ):
                        status = "error"
                        error_msg = entry["result"]

        online_end_ns = time.monotonic_ns()
        if case_starts:
            agent_start_ns = max(online_start_ns, int(case_starts[0]["monotonic_ns"]))
        elif requests_spans:
            agent_start_ns = max(online_start_ns, requests_spans[0].start_ns)
        else:
            agent_start_ns = online_start_ns

        if case_ends:
            agent_end_ns = min(online_end_ns, max(agent_start_ns, int(case_ends[-1]["monotonic_ns"])))
        elif requests_spans:
            agent_end_ns = min(online_end_ns, max(agent_start_ns, requests_spans[-1].end_ns))
        else:
            agent_end_ns = online_end_ns

        # Ensure strict containment of spans inside [online_start_ns, online_end_ns]
        for sp in requests_spans:
            sp.start_ns = max(online_start_ns, sp.start_ns)
            sp.end_ns = min(online_end_ns, max(sp.start_ns, sp.end_ns))
            if sp.first_token_ns is not None:
                sp.first_token_ns = max(sp.start_ns, min(sp.first_token_ns, sp.end_ns))
        for tsp in tool_spans:
            tsp.start_ns = max(online_start_ns, tsp.start_ns)
            if tsp.end_ns is not None:
                tsp.end_ns = min(online_end_ns, max(tsp.start_ns, tsp.end_ns))

        online_res = OnlineRunResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=case_id,
            priority=priority,
            status=status,
            online_start_ns=online_start_ns,
            agent_start_ns=agent_start_ns,
            agent_end_ns=agent_end_ns,
            online_end_ns=online_end_ns,
            requests=requests_spans,
            tools=tool_spans,
            events=[],
            tools_complete=all(t.end_ns is not None for t in tool_spans),
            error=error_msg,
            metadata={
                "tool_execution_mode": http_tools.get("tool_execution_mode"),
                "bfcl_root": str(bfcl_root),
            },
        )
        atomic_write_json(workdir / "online-result.json", online_res.to_dict())
        return online_res

    def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
        workdir = Path(workdir).resolve()
        bfcl_root = workdir / "bfcl"
        grade_start_ns = time.monotonic_ns()

        online_path = workdir / "online-result.json"
        online_data = (
            json.loads(online_path.read_text(encoding="utf-8")) if online_path.is_file() else {}
        )
        result_files = list((bfcl_root / "result").rglob("*.json")) if (bfcl_root / "result").is_dir() else []

        if online_data.get("status") != "completed" or not result_files:
            grade_end_ns = time.monotonic_ns()
            res = GradeResult(
                run_task_id=run_task_id,
                benchmark=self.family,
                case_id=case_id,
                grade_status="ungraded",
                score=None,
                passed=False,
                grade_start_ns=grade_start_ns,
                grade_end_ns=grade_end_ns,
                details={"online_status": online_data.get("status")},
                error=online_data.get("error") or "Missing completed BFCL generation output",
            )
            atomic_write_json(workdir / "grade-result.json", res.to_dict())
            return res

        grade_script = bfcl_root / "_offline_grade.py"
        grade_cfg = bfcl_root / "_offline_grade_config.json"
        grade_script.write_text(_OFFLINE_GRADE_SOURCE, encoding="utf-8")
        atomic_write_json(
            grade_cfg,
            {
                "bfcl_root": str(bfcl_root),
                "bfcl_dir": str(BFCL_DIR),
                "bfcl_official": str(BFCL_OFFICIAL),
            },
        )

        log_path = bfcl_root / "grade.log"
        try:
            with log_path.open("w", encoding="utf-8") as log_file:
                subprocess.run(
                    [str(BFCL_PYTHON), "-u", str(grade_script), str(grade_cfg)],
                    cwd=bfcl_root,
                    env=self._build_env(bfcl_root),
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    timeout=300,
                    check=True,
                )
            score_files = sorted((bfcl_root / "score").rglob("*_score.json"))
            if len(score_files) != 1:
                raise RuntimeError(f"Expected exactly 1 BFCL score file, found {len(score_files)}")
            score_rows = _read_jsonl(score_files[0])
            if not score_rows:
                raise RuntimeError(f"Empty BFCL score file: {score_files[0]}")
            header = score_rows[0]
            total_count = int(header.get("total_count") or 0)
            if total_count != 1:
                raise RuntimeError(f"Expected total_count == 1 in BFCL partial eval, got {total_count}")
            correct_count = int(header.get("correct_count") or 0)
            score = float(correct_count) / float(total_count)
            passed = score == 1.0
            grade_status = "graded"
            err: str | None = None
            details: dict[str, Any] = {
                "correct_count": correct_count,
                "total_count": total_count,
                "score_file": str(score_files[0]),
            }
            if len(score_rows) > 1:
                details["failure_entry"] = score_rows[1]
        except Exception as exc:
            score = None
            passed = False
            grade_status = "error"
            err = f"{type(exc).__name__}: {exc}"
            details = {"grade_log": str(log_path)}
        finally:
            self.cleanup(case_id, workdir)

        grade_end_ns = time.monotonic_ns()
        res = GradeResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=case_id,
            grade_status=grade_status,
            score=score,
            passed=passed,
            grade_start_ns=grade_start_ns,
            grade_end_ns=grade_end_ns,
            details=details,
            error=err,
        )
        atomic_write_json(workdir / "grade-result.json", res.to_dict())
        return res

    def cleanup(self, case_id: str, workdir: Path) -> dict[str, Any]:
        return {"cleaned": True, "family": self.family, "case_id": case_id}
