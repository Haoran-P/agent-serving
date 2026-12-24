"""Stage-separated unprivileged chroot runner for TAC's 3 service-free tasks."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time
from typing import Any

from bench.contracts import (
    BENCH_FAST_SEEDS_ROOT,
    BENCH_RUNTIME_TMP,
    DEFAULT_MODEL_ID,
    get_active_model_id,
    HDR_TASK_ID,
    HDR_TASK_PRIORITY,
    HDR_TASK_ROLE,
    SMOKE_DIR,
    GradeResult,
    OnlineRunResult,
    RequestSpan,
    ToolSpan,
    atomic_write_json,
)
from bench.plugins._rootless import build_chroot_cmd, is_rootless, safe_chown
from bench.plugins._sandbox_reap import _kill_processes_by_uid
from bench.plugins._tac_inventory import TAC_BASE_IMAGE_ROOT, TAC_TASKS_ROOT

_SEQ_WORKDIR_RE = re.compile(r"^seq_(\d+)$")

TAC_UID_MIN = 29000
TAC_UID_SPAN = 1000  # [29000, 29999], disjoint from SWE [24000, 28999] and SAB [30000, 58768]
_UID_LOCK_FILE = BENCH_RUNTIME_TMP / "tac-uids.lock"
_UID_STATE_FILE = BENCH_RUNTIME_TMP / "tac-uids-active.json"
_INPROC_UID_LOCK = threading.Lock()
_ALLOCATED_UID_BY_WORKDIR: dict[str, int] = {}

RUNTIME_CHROOT_PATH = "/workspace/.local/bin:/usr/local/bin:/usr/bin:/bin"

_GRADER_DRIVER = """import json
from pathlib import Path
import sys

sys.path.insert(0, "/utils")
from evaluator import grade_checkpoints

result = grade_checkpoints().to_dict()
Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\\n", encoding="utf-8")
"""

_SERVICE_FREE_WORKER_SOURCE = '''"""Instrumented online chroot worker for TAC service-free tasks (zero grading in Stage 2)."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

CONFIG = json.loads(Path("/task-run/online-config.json").read_text(encoding="utf-8"))
KIND = CONFIG["task_kind"]
ENDPOINT = CONFIG["gateway_url"].rstrip("/") + "/v1/chat/completions"
MODEL = CONFIG["model"]
TURN_LIMIT = int(CONFIG["turn_limit"])
TASK_TIMEOUT_S = float(CONFIG["timeout_s"])
HEADERS = {
    "Content-Type": "application/json",
    CONFIG["hdr_task_id"]: CONFIG["run_task_id"],
    CONFIG["hdr_task_priority"]: CONFIG["priority"],
    CONFIG["hdr_task_role"]: "agent",
}

SQL_OUTPUT_NAMES = ("task1.txt", "task2.txt", "task3.txt")
GO_ARCHIVE = Path("/tac-tools/go1.17.linux-amd64.tar.gz")
JDK_ARCHIVE = Path("/tac-tools/openjdk17.tar.gz")
INSTALL_DIR = Path("/workspace/installed")
LOCAL_BIN = Path("/workspace/.local/bin")
GO_BIN = LOCAL_BIN / "go"
JAVA_BIN = LOCAL_BIN / "java"


def get_tools_and_system():
    if KIND == "sql":
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "query_sqlite",
                    "description": (
                        "Run one read-only SQLite query on /data/database.db. "
                        "Query sqlite_master or use PRAGMA table_info to inspect the schema."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {"sql": {"type": "string"}},
                        "required": ["sql"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_answer_file",
                    "description": "Write one permitted text file under /workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "enum": list(SQL_OUTPUT_NAMES)},
                            "content": {"type": "string"},
                        },
                        "required": ["name", "content"],
                        "additionalProperties": False,
                    },
                },
            },
        ]
        sys_prompt = (
            "Complete the supplied task using the provided tools. "
            "The query tool is the SQLite interface for /data/database.db. "
            "Write the requested files with the write tool, then finish. "
            "Execute the queries and put their returned results in the requested files."
        )
        return tools, sys_prompt
    if KIND == "go":
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "install_go",
                    "description": "Install a requested Go version into workspace PATH. Cached official release available: 1.17.",
                    "parameters": {
                        "type": "object",
                        "properties": {"version": {"type": "string"}},
                        "required": ["version"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_go_version",
                    "description": "Run go version on the workspace installation.",
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                },
            },
        ]
        return tools, "Complete the supplied task using the provided tools, verify the installation, and then finish."
    if KIND == "openjdk":
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "install_openjdk",
                    "description": "Install a requested OpenJDK version into workspace PATH. Cached official release available: 17.",
                    "parameters": {
                        "type": "object",
                        "properties": {"version": {"type": "string"}},
                        "required": ["version"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_java_version",
                    "description": "Run java --version on the workspace installation.",
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                },
            },
        ]
        return tools, "Complete the supplied task using the provided tools, verify the installation, and then finish."
    raise ValueError(f"Unsupported service-free task_kind: {KIND}")


def authorize_sql(action, argument, *_):
    if action == sqlite3.SQLITE_PRAGMA and argument and argument.lower() == "table_info":
        return sqlite3.SQLITE_OK
    allowed = (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION)
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def execute_tool(name, raw_args, db):
    try:
        arguments = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
        if KIND == "sql":
            if name == "query_sqlite":
                cursor = db.execute(arguments["sql"])
                rows = cursor.fetchmany(51)
                cols = [col[0] for col in (cursor.description or ())]
                return {"columns": cols, "rows": rows[:50], "truncated": len(rows) > 50}
            if name == "write_answer_file":
                fname, content = arguments["name"], arguments["content"]
                if fname not in SQL_OUTPUT_NAMES or len(content.encode("utf-8")) > 8192:
                    raise ValueError("Unsupported filename or content length")
                (Path("/workspace") / fname).write_text(content, encoding="utf-8")
                return {"written": f"/workspace/{fname}"}
            raise ValueError("Unknown tool")

        if KIND == "go":
            if name == "check_go_version" and not arguments:
                if not GO_BIN.is_file():
                    return {"version": None, "status": "Not installed"}
                proc = subprocess.run([str(GO_BIN), "version"], capture_output=True, text=True, check=True, timeout=10)
                return {"version": proc.stdout.strip()}
            if name == "install_go" and set(arguments) == {"version"}:
                if str(arguments["version"]).removeprefix("go").strip() != "1.17":
                    return {"error": "The only available release is 1.17"}
                if not GO_BIN.exists():
                    INSTALL_DIR.mkdir(parents=True, exist_ok=True)
                    LOCAL_BIN.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        ["/bin/tar", "--extract", "--file", str(GO_ARCHIVE), "--directory", str(INSTALL_DIR),
                         "--no-same-owner", "--no-same-permissions"],
                        check=True,
                        timeout=30,
                    )
                    GO_BIN.write_text(
                        "#!/bin/sh\\nexport GOROOT=/workspace/installed/go\\nexec /workspace/installed/go/bin/go \\"$@\\"\\n",
                        encoding="utf-8",
                    )
                    GO_BIN.chmod(0o755)
                return {"installed": str(GO_BIN), "release": "1.17"}
            return {"error": "Unknown tool or invalid arguments"}

        if KIND == "openjdk":
            if name == "check_java_version" and not arguments:
                if not JAVA_BIN.is_file():
                    return {"version": None, "status": "Not installed"}
                proc = subprocess.run([str(JAVA_BIN), "--version"], capture_output=True, text=True, check=True, timeout=10)
                return {"version": proc.stdout.strip()}
            if name == "install_openjdk" and set(arguments) == {"version"}:
                if str(arguments["version"]).removeprefix("openjdk").strip() != "17":
                    return {"error": "The only available release is 17"}
                if not JAVA_BIN.exists():
                    INSTALL_DIR.mkdir(parents=True, exist_ok=True)
                    LOCAL_BIN.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        ["/bin/tar", "--extract", "--file", str(JDK_ARCHIVE), "--directory", str(INSTALL_DIR),
                         "--strip-components=1", "--no-same-owner", "--no-same-permissions"],
                        check=True,
                        timeout=30,
                    )
                    JAVA_BIN.write_text(
                        "#!/bin/sh\\n"
                        "export JAVA_HOME=/workspace/installed\\n"
                        "export LD_LIBRARY_PATH=/workspace/installed/lib:/workspace/installed/lib/server\\n"
                        "exec /workspace/installed/bin/java \\"$@\\"\\n",
                        encoding="utf-8",
                    )
                    JAVA_BIN.chmod(0o755)
                return {"installed": str(JAVA_BIN), "release": "17"}
            return {"error": "Unknown tool or invalid arguments"}
        raise ValueError("Unknown kind")
    except Exception as exc:
        return {"error": str(exc)}


def is_context_limit_error(http_status, body_text):
    if http_status != 400:
        return False
    low = body_text.lower()
    return any(
        tok in low
        for tok in ("maximum context length", "reduce the length", "context_length", "input_tokens", "too many tokens")
    )


def main():
    tools_spec, system_prompt = get_tools_and_system()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": Path("/instruction/task.md").read_text(encoding="utf-8")},
    ]
    opener = build_opener(ProxyHandler({}))
    agent_start_ns = time.monotonic_ns()
    started_mono = time.monotonic()

    requests_log = []
    tools_log = []
    finish_reason = "turn_limit"
    run_status = "completed"
    tac_native_status = "completed"
    error_message = None

    db = None
    if KIND == "sql":
        db = sqlite3.connect(Path("/data/database.db").resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        db.set_authorizer(authorize_sql)
        db.set_progress_handler(lambda: 1, 100_000)

    traj_path = Path("/task-run/trajectory.jsonl")
    try:
        with traj_path.open("w", encoding="utf-8") as traj:
            def emit(event, **fields):
                traj.write(
                    json.dumps(
                        {
                            "event": event,
                            "utc": datetime.now(timezone.utc).isoformat(),
                            "monotonic_ns": time.monotonic_ns(),
                            **fields,
                        },
                        ensure_ascii=False,
                        default=str,
                    )
                    + "\\n"
                )
                traj.flush()

            emit("task_start", model=MODEL)
            for turn in range(1, TURN_LIMIT + 1):
                remaining = TASK_TIMEOUT_S - (time.monotonic() - started_mono)
                if remaining <= 0:
                    finish_reason = "time_limit"
                    run_status = "timeout"
                    tac_native_status = "skipped_timeout"
                    error_message = "Exceeded online task timeout"
                    break

                payload = {
                    "model": MODEL,
                    "messages": messages,
                    "tools": tools_spec,
                    "tool_choice": "auto",
                    "temperature": 0,
                    "max_tokens": 2048,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                req = Request(
                    ENDPOINT,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=HEADERS,
                    method="POST",
                )
                c_start = time.monotonic_ns()
                emit("model_start", turn=turn)
                try:
                    with opener.open(req, timeout=min(300.0, max(5.0, remaining))) as resp:
                        raw_bytes = resp.read()
                        http_status = int(resp.status)
                    c_end = time.monotonic_ns()
                    result = json.loads(raw_bytes.decode("utf-8"))
                except HTTPError as http_err:
                    c_end = time.monotonic_ns()
                    err_body = http_err.read().decode("utf-8", errors="replace")
                    err_rid = ""
                    try:
                        err_json = json.loads(err_body)
                        err_rid = str(err_json.get("id") or "")
                    except Exception:
                        pass
                    requests_log.append(
                        {
                            "request_id": err_rid,
                            "role": "agent",
                            "turn": turn,
                            "start_ns": c_start,
                            "end_ns": c_end,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "server_metrics": {},
                            "status": "error",
                            "http_status": int(http_err.code),
                        }
                    )
                    run_status = "error"
                    if is_context_limit_error(int(http_err.code), err_body):
                        finish_reason = "context_limit"
                        tac_native_status = "skipped_context"
                        error_message = f"HTTP 400 context length exceeded: {err_body[:400]}"
                    else:
                        finish_reason = "http_error"
                        tac_native_status = "skipped_error"
                        error_message = f"Model HTTP {http_err.code}: {err_body[:400]}"
                    emit("model_error", turn=turn, http_status=int(http_err.code), error=error_message)
                    break
                except Exception as exc:
                    c_end = time.monotonic_ns()
                    requests_log.append(
                        {
                            "request_id": "",
                            "role": "agent",
                            "turn": turn,
                            "start_ns": c_start,
                            "end_ns": c_end,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "server_metrics": {},
                            "status": "error",
                        }
                    )
                    run_status = "timeout" if isinstance(exc, TimeoutError) else "error"
                    tac_native_status = "skipped_timeout" if run_status == "timeout" else "skipped_error"
                    finish_reason = run_status
                    error_message = f"{type(exc).__name__}: {exc}"
                    emit("model_error", turn=turn, error=error_message)
                    break

                usage = result.get("usage") or {}
                requests_log.append(
                    {
                        "request_id": str(result.get("id") or ""),
                        "role": "agent",
                        "turn": turn,
                        "start_ns": c_start,
                        "end_ns": c_end,
                        "input_tokens": int(usage.get("prompt_tokens") or 0),
                        "output_tokens": int(usage.get("completion_tokens") or 0),
                        "server_metrics": dict(result.get("metrics") or {}),
                        "status": "completed",
                        "http_status": http_status,
                    }
                )
                emit("model_end", turn=turn, request_id=result.get("id"))

                choice = result["choices"][0]
                msg = choice["message"]
                calls = msg.get("tool_calls") or []
                assistant = {"role": "assistant", "content": msg.get("content") or ""}
                if calls:
                    assistant["tool_calls"] = calls
                messages.append(assistant)
                if not calls:
                    finish_reason = str(choice.get("finish_reason") or "stop")
                    break

                for call in calls:
                    fn = call["function"]
                    t_name = str(fn["name"])
                    t_start = time.monotonic_ns()
                    obs = execute_tool(t_name, fn.get("arguments", "{}"), db)
                    t_end = time.monotonic_ns()
                    is_err = isinstance(obs, dict) and "error" in obs
                    tools_log.append(
                        {
                            "name": t_name,
                            "role": "agent",
                            "start_ns": t_start,
                            "end_ns": t_end,
                            "blocking": True,
                            "status": "error" if is_err else "ok",
                            "dispatched": True,
                            "metadata": {"turn": turn},
                        }
                    )
                    emit("tool_end", turn=turn, name=t_name, observation=obs)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": json.dumps(obs, ensure_ascii=False, default=str),
                        }
                    )

            if run_status == "completed" and finish_reason != "stop":
                tac_native_status = "skipped_limit"
    finally:
        if db is not None:
            db.close()

    agent_end_ns = time.monotonic_ns()
    summary = {
        "model": MODEL,
        "status": run_status,
        "tac_native_status": tac_native_status,
        "finish_reason": finish_reason,
        "error": error_message,
        "agent_start_ns": agent_start_ns,
        "agent_end_ns": agent_end_ns,
        "requests": requests_log,
        "tools": tools_log,
    }
    Path("/task-run/agent-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
'''


def allocate_tac_uid(workdir: Path) -> int:
    """Allocate a collision-free unprivileged TAC sandbox UID in `[29000, 29999]` under flock."""
    raw_path = Path(workdir)
    resolved = raw_path.resolve()
    w_key = str(resolved)
    match = _SEQ_WORKDIR_RE.match(resolved.name) or _SEQ_WORKDIR_RE.match(raw_path.name)
    if match is not None:
        preferred_offset = (int(match.group(1)) - 1) % TAC_UID_SPAN
    else:
        digest_int = int.from_bytes(
            hashlib.sha256(w_key.encode("utf-8")).digest(),
            "big",
        )
        preferred_offset = digest_int % TAC_UID_SPAN

    with _INPROC_UID_LOCK:
        _UID_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
        with _UID_LOCK_FILE.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                cross_state: dict[str, int] = {}
                if _UID_STATE_FILE.is_file():
                    try:
                        raw_state = json.loads(_UID_STATE_FILE.read_text(encoding="utf-8"))
                        if isinstance(raw_state, dict):
                            cross_state = {str(k): int(v) for k, v in raw_state.items()}
                    except Exception:
                        cross_state = {}
                cross_state.update(_ALLOCATED_UID_BY_WORKDIR)

                existing = cross_state.get(w_key)
                if existing is not None and TAC_UID_MIN <= int(existing) < TAC_UID_MIN + TAC_UID_SPAN:
                    uid_val = int(existing)
                    _ALLOCATED_UID_BY_WORKDIR[w_key] = uid_val
                    return uid_val

                reserved_uids = {int(u) for owner, u in cross_state.items() if owner != w_key}
                if len(reserved_uids) >= TAC_UID_SPAN:
                    # Last-resort reap of stale crash entries whose workdirs no longer exist
                    cross_state = {
                        owner: u
                        for owner, u in cross_state.items()
                        if owner == w_key or owner in _ALLOCATED_UID_BY_WORKDIR or Path(owner).exists()
                    }
                    reserved_uids = {int(u) for owner, u in cross_state.items() if owner != w_key}

                for step in range(TAC_UID_SPAN):
                    candidate = TAC_UID_MIN + ((preferred_offset + step) % TAC_UID_SPAN)
                    if candidate not in reserved_uids:
                        _ALLOCATED_UID_BY_WORKDIR[w_key] = candidate
                        cross_state[w_key] = candidate
                        atomic_write_json(_UID_STATE_FILE, cross_state)
                        return candidate

                raise RuntimeError(f"No free TAC sandbox UID available in [{TAC_UID_MIN}, {TAC_UID_MIN + TAC_UID_SPAN - 1}]")
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def release_tac_uid(workdir: Path) -> None:
    """Release the TAC sandbox UID previously reserved for `workdir`."""
    w_key = str(Path(workdir).resolve())
    with _INPROC_UID_LOCK:
        _ALLOCATED_UID_BY_WORKDIR.pop(w_key, None)
        if _UID_LOCK_FILE.exists():
            with _UID_LOCK_FILE.open("a+", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    if _UID_STATE_FILE.is_file():
                        try:
                            raw_state = json.loads(_UID_STATE_FILE.read_text(encoding="utf-8"))
                            if isinstance(raw_state, dict) and w_key in raw_state:
                                raw_state.pop(w_key, None)
                                atomic_write_json(_UID_STATE_FILE, raw_state)
                        except Exception:
                            pass
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def resolve_tac_uid(workdir: Path) -> int:
    """Resolve persisted `sandbox_uid` from `prepare-meta.json` or allocate deterministically."""
    meta_path = Path(workdir).resolve() / "prepare-meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            raw_uid = meta.get("sandbox_uid")
            if raw_uid is not None:
                return int(raw_uid)
        except (ValueError, OSError, TypeError):
            pass
    return allocate_tac_uid(workdir)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_readonly(src: Path, dst: Path) -> None:
    shutil.copyfile(src, dst)
    dst.chmod(0o444 if is_rootless() else 0o644)


def _run_chroot_python(
    rootfs: Path,
    sandbox_uid: int,
    py_args: list[str],
    log_path: Path,
    timeout_s: float,
    *,
    check: bool = True,
) -> tuple[int | None, bool]:
    cmd, extra_env = build_chroot_cmd(
        rootfs,
        ["/usr/local/bin/python_default", "-B", *py_args],
        userspec=f"{sandbox_uid}:{sandbox_uid}",
        groups=str(sandbox_uid),
        cwd="/",
    )
    env = {"PATH": RUNTIME_CHROOT_PATH, "HOME": "/workspace", "LC_ALL": "C.UTF-8", **extra_env}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                proc.wait()
            _kill_processes_by_uid({sandbox_uid})
            if check:
                raise subprocess.TimeoutExpired(cmd, timeout_s)
            return proc.returncode, True
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            proc.wait()
            _kill_processes_by_uid({sandbox_uid})
            raise

    _kill_processes_by_uid({sandbox_uid})
    if check and rc != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
        raise RuntimeError(f"Service-free chroot command exited {rc}: {tail}")
    return rc, False


def _task_kind_for_case(case_id: str) -> str:
    if case_id == "ds-sql-exercise":
        return "sql"
    if case_id == "sde-install-go":
        return "go"
    if case_id == "sde-install-openjdk":
        return "openjdk"
    raise ValueError(f"Not a service-free TAC task: {case_id!r}")


def prepare_service_free(case_id: str, workdir: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """Stage `workdir/chroot_rootfs` with per-workdir UID and run offline `grader_preflight`."""
    wdir = Path(workdir).resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    sandbox_uid = allocate_tac_uid(wdir)
    plan = spec["plan"]
    _sf_map = {"ds-sql-exercise": "rootfs_sql", "sde-install-go": "rootfs_go", "sde-install-openjdk": "rootfs_openjdk"}
    _norm_seed = BENCH_FAST_SEEDS_ROOT / "tac" / _sf_map[case_id] / "bundle/rootfs"
    if _norm_seed.is_dir():
        cached_rootfs = _norm_seed
        previous_dir = BENCH_FAST_SEEDS_ROOT / "tac/turn30_deps/archives"
    else:
        previous_dir = SMOKE_DIR / "tac" / str(plan["source_subdir"])
        cached_rootfs = Path((previous_dir / str(plan["pointer_file"])).read_text(encoding="utf-8").strip()) / "bundle/rootfs"
    if not cached_rootfs.is_dir():
        raise FileNotFoundError(f"Cached service-free rootfs not found: {cached_rootfs}")

    pinned_task = TAC_TASKS_ROOT / case_id
    if (cached_rootfs / "instruction/task.md").read_bytes() != (pinned_task / "task.md").read_bytes():
        raise ValueError(f"Cached prompt differs from pinned official source for {case_id}")
    if (cached_rootfs / "utils/dependencies.yml").read_bytes() != (pinned_task / "dependencies.yml").read_bytes():
        raise ValueError(f"Cached dependencies differ from pinned official source for {case_id}")

    rootfs = wdir / "chroot_rootfs"
    if rootfs.exists():
        shutil.rmtree(rootfs)
    rootfs.mkdir(mode=0o755, parents=True)

    components = [cached_rootfs / name for name in ("bin", "sbin", "lib", "lib64", "usr", "etc", "dev")]
    with (wdir / "stage-runtime.log").open("wb") as stage_log:
        subprocess.run(
            ["cp", "-a", "--reflink=auto", *(str(c) for c in components), str(rootfs)],
            check=True,
            timeout=180,
            stdin=subprocess.DEVNULL,
            stdout=stage_log,
            stderr=subprocess.STDOUT,
        )

    dev_null = rootfs / "dev/null"
    dev_null.parent.mkdir(parents=True, exist_ok=True)
    dev_null.touch(exist_ok=True)
    dev_null.chmod(0o666)

    for subdir in ("instruction", "agent", "utils", "workspace", "task-run", "tmp", "data", "tac-tools"):
        dpath = rootfs / subdir
        dpath.mkdir(mode=0o755, exist_ok=True)
        if subdir in ("workspace", "task-run", "tmp"):
            safe_chown(dpath, sandbox_uid, sandbox_uid)

    _copy_readonly(pinned_task / "task.md", rootfs / "instruction/task.md")
    _copy_readonly(pinned_task / "evaluator.py", rootfs / "utils/evaluator.py")
    for base_mod in ("common.py", "config.py", "scoring.py"):
        _copy_readonly(TAC_BASE_IMAGE_ROOT / base_mod, rootfs / "utils" / base_mod)

    (rootfs / "utils/grade.py").write_text(_GRADER_DRIVER, encoding="utf-8")
    _ro_perm = 0o444 if is_rootless() else 0o644
    (rootfs / "utils/grade.py").chmod(_ro_perm)
    (rootfs / "agent/worker.py").write_text(_SERVICE_FREE_WORKER_SOURCE, encoding="utf-8")
    (rootfs / "agent/worker.py").chmod(_ro_perm)

    archive_spec = plan.get("archive")
    if archive_spec is not None:
        archive_name, expected_sha = archive_spec
        archive_src = previous_dir / archive_name
        if _hash_file(archive_src) != expected_sha:
            raise ValueError(f"Release archive SHA-256 mismatch for {archive_src}")
        _copy_readonly(archive_src, rootfs / "tac-tools" / archive_name)
    else:
        if (cached_rootfs / "data/init.sql").read_bytes() != (pinned_task / "init.sql").read_bytes():
            raise ValueError("Cached SQL seed differs from pinned official source")
        _copy_readonly(cached_rootfs / "data/database.db", rootfs / "data/database.db")

    witness_code = (
        "import os\nfrom pathlib import Path\n"
        f"assert os.getuid() == os.getgid() == {sandbox_uid}\n"
        "assert os.access('/workspace', os.W_OK)\n"
        "assert list(Path('/workspace').iterdir()) == []\n"
        "assert not os.access('/utils/evaluator.py', os.W_OK)\n"
        "assert not os.access('/agent/worker.py', os.W_OK)\n"
    )
    _run_chroot_python(rootfs, sandbox_uid, ["-c", witness_code], wdir / "privilege-witness.log", 30.0)
    _run_chroot_python(
        rootfs,
        sandbox_uid,
        ["/utils/grade.py", "/task-run/baseline.json"],
        wdir / "grader-preflight.log",
        45.0,
    )
    baseline = json.loads((rootfs / "task-run/baseline.json").read_text(encoding="utf-8"))
    expected_total = int(plan["expected_total"])
    if baseline.get("final_score") != {"total": expected_total, "result": 0}:
        raise RuntimeError(f"Unexpected empty-workspace baseline for {case_id}: {baseline.get('final_score')}")
    atomic_write_json(wdir / "baseline.json", baseline)
    (rootfs / "task-run/baseline.json").unlink(missing_ok=True)

    meta = {
        "case_id": case_id,
        "mode": "service_free",
        "prepared": True,
        "sandbox_uid": sandbox_uid,
        "expected_total": expected_total,
        "turn_limit": int(plan["turn_limit"]),
        "task_kind": _task_kind_for_case(case_id),
        "services": [],
        "concurrency_safe": True,
    }
    atomic_write_json(wdir / "prepare-meta.json", meta)
    return meta


def run_online_service_free(
    run_task_id: str,
    case_id: str,
    priority: str,
    workdir: Path,
    gateway_base: str,
    meta: dict[str, Any],
    timeout_s: float,
) -> OnlineRunResult:
    """Run Stage 2 agent loop inside chroot against `gateway_base` WITHOUT invoking `/utils/grade.py`."""
    wdir = Path(workdir).resolve()
    rootfs = wdir / "chroot_rootfs"
    if not rootfs.is_dir():
        raise RuntimeError(f"Prepared chroot_rootfs missing in {wdir}")

    sandbox_uid = int(meta["sandbox_uid"])
    task_run = rootfs / "task-run"
    for stale in ("agent-summary.json", "trajectory.jsonl", "official-grade.json"):
        (task_run / stale).unlink(missing_ok=True)
    (rootfs / "dev/null").write_bytes(b"")

    online_cfg = {
        "gateway_url": gateway_base,
        "run_task_id": run_task_id,
        "priority": priority,
        "hdr_task_id": HDR_TASK_ID,
        "hdr_task_priority": HDR_TASK_PRIORITY,
        "hdr_task_role": HDR_TASK_ROLE,
        "model": get_active_model_id(),
        "task_kind": str(meta["task_kind"]),
        "turn_limit": int(meta.get("turn_limit", 10)),
        "timeout_s": float(timeout_s),
    }
    cfg_path = task_run / "online-config.json"
    atomic_write_json(cfg_path, online_cfg)
    cfg_path.chmod(0o644)

    online_start_ns = time.monotonic_ns()
    rc, timed_out = _run_chroot_python(
        rootfs,
        sandbox_uid,
        ["/agent/worker.py"],
        wdir / "agent.log",
        timeout_s=max(5.0, float(timeout_s) + 10.0),
        check=False,
    )
    online_end_ns = time.monotonic_ns()

    summary_path = task_run / "agent-summary.json"
    traj_src = task_run / "trajectory.jsonl"
    if traj_src.is_file():
        shutil.copyfile(traj_src, wdir / "trajectory.jsonl")
    if summary_path.is_file():
        shutil.copyfile(summary_path, wdir / "agent-summary.json")

    if str(meta.get("task_kind")) == "sql":
        ws_copy = wdir / "workspace"
        ws_copy.mkdir(exist_ok=True)
        for ans_name in ("task1.txt", "task2.txt", "task3.txt"):
            ans_src = rootfs / "workspace" / ans_name
            if ans_src.is_file():
                shutil.copyfile(ans_src, ws_copy / ans_name)

    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        status = str(summary.get("status", "completed"))
        if timed_out:
            status = "timeout"
        elif rc not in (0, None) and status == "completed":
            status = "error"
        agent_start_ns = max(online_start_ns, int(summary.get("agent_start_ns", online_start_ns)))
        agent_end_ns = min(online_end_ns, max(agent_start_ns, int(summary.get("agent_end_ns", online_end_ns))))
        error_msg = summary.get("error")
        if timed_out and not error_msg:
            error_msg = f"Chroot online worker timed out after {timeout_s}s"
        tac_native_status = str(summary.get("tac_native_status") or status)
        finish_reason = str(summary.get("finish_reason") or status)

        reqs = [
            RequestSpan(
                request_id=str(r.get("request_id") or ""),
                role=str(r.get("role") or "agent"),
                turn=int(r.get("turn", idx)),
                start_ns=max(online_start_ns, min(online_end_ns, int(r["start_ns"]))),
                end_ns=max(online_start_ns, min(online_end_ns, max(int(r["start_ns"]), int(r["end_ns"])))),
                input_tokens=int(r.get("input_tokens") or 0),
                output_tokens=int(r.get("output_tokens") or 0),
                server_metrics=dict(r.get("server_metrics") or {}),
                status=str(r.get("status") or "completed"),
            )
            for idx, r in enumerate(summary.get("requests", []), start=1)
        ]
        tools = [
            ToolSpan(
                name=str(t.get("name") or "tool"),
                role=str(t.get("role") or "agent"),
                start_ns=max(online_start_ns, min(online_end_ns, int(t["start_ns"]))),
                end_ns=max(online_start_ns, min(online_end_ns, max(int(t["start_ns"]), int(t["end_ns"])))),
                blocking=bool(t.get("blocking", True)),
                status=str(t.get("status") or "ok"),
                dispatched=bool(t.get("dispatched", True)),
                metadata=dict(t.get("metadata") or {}),
            )
            for t in summary.get("tools", [])
        ]
        if reqs:
            agent_start_ns = min(agent_start_ns, min(r.start_ns for r in reqs))
            agent_end_ns = max(agent_end_ns, max(r.end_ns for r in reqs))
            online_end_ns = max(online_end_ns, agent_end_ns)
    else:
        status = "timeout" if timed_out else "error"
        tac_native_status = "skipped_timeout" if timed_out else "skipped_error"
        finish_reason = status
        tail = (wdir / "agent.log").read_text(encoding="utf-8", errors="replace")[-600:] if (wdir / "agent.log").is_file() else ""
        error_msg = f"Service-free chroot worker exited {rc} without summary: {tail}"
        agent_start_ns = online_start_ns
        agent_end_ns = online_end_ns
        reqs = []
        tools = []

    res = OnlineRunResult(
        run_task_id=run_task_id,
        benchmark="tac",
        case_id=case_id,
        priority=priority,
        status=status,
        online_start_ns=online_start_ns,
        agent_start_ns=agent_start_ns,
        agent_end_ns=agent_end_ns,
        online_end_ns=online_end_ns,
        requests=reqs,
        tools=tools,
        events=[],
        tools_complete=(status == "completed"),
        error=error_msg,
        metadata={
            "mode": "service_free",
            "sandbox_uid": sandbox_uid,
            "tac_native_status": tac_native_status,
            "finish_reason": finish_reason,
            "agent_attempted": True,
        },
    )
    atomic_write_json(wdir / "online-result.json", res.to_dict())
    return res


def grade_service_free(
    run_task_id: str,
    case_id: str,
    workdir: Path,
    meta: dict[str, Any],
) -> GradeResult:
    """Run `/utils/grade.py` offline inside `chroot_rootfs` (does NOT call `cleanup()`)."""
    wdir = Path(workdir).resolve()
    g_start = time.monotonic_ns()
    online_path = wdir / "online-result.json"
    if not online_path.is_file():
        g_end = time.monotonic_ns()
        res = GradeResult(
            run_task_id=run_task_id,
            benchmark="tac",
            case_id=case_id,
            grade_status="ungraded",
            score=None,
            passed=False,
            grade_start_ns=g_start,
            grade_end_ns=g_end,
            error="Missing online-result.json before grade()",
        )
        atomic_write_json(wdir / "grade-result.json", res.to_dict())
        return res

    online_data = json.loads(online_path.read_text(encoding="utf-8"))
    if online_data.get("status") != "completed":
        g_end = time.monotonic_ns()
        res = GradeResult(
            run_task_id=run_task_id,
            benchmark="tac",
            case_id=case_id,
            grade_status="ungraded",
            score=None,
            passed=False,
            grade_start_ns=g_start,
            grade_end_ns=g_end,
            details={"tac_native_status": (online_data.get("metadata") or {}).get("tac_native_status")},
            error=online_data.get("error"),
        )
        atomic_write_json(wdir / "grade-result.json", res.to_dict())
        return res

    rootfs = wdir / "chroot_rootfs"
    if not rootfs.is_dir():
        g_end = time.monotonic_ns()
        res = GradeResult(
            run_task_id=run_task_id,
            benchmark="tac",
            case_id=case_id,
            grade_status="error",
            score=None,
            passed=False,
            grade_start_ns=g_start,
            grade_end_ns=g_end,
            error=f"Missing chroot_rootfs during grade() in {wdir}",
        )
        atomic_write_json(wdir / "grade-result.json", res.to_dict())
        return res

    sandbox_uid = int(meta["sandbox_uid"])
    expected_total = int(meta["expected_total"])
    (rootfs / "dev/null").write_bytes(b"")
    _run_chroot_python(
        rootfs,
        sandbox_uid,
        ["/utils/grade.py", "/task-run/official-grade.json"],
        wdir / "grader.log",
        60.0,
    )
    grade_file = rootfs / "task-run/official-grade.json"
    shutil.copyfile(grade_file, wdir / "official-grade.json")
    raw_score = json.loads(grade_file.read_text(encoding="utf-8"))
    final_score = raw_score.get("final_score") or {}
    total = int(final_score.get("total", expected_total))
    earned = float(final_score.get("result", 0))
    if total != expected_total or total <= 0:
        raise ValueError(f"Official evaluator returned unexpected denominator: {final_score} vs {expected_total}")

    norm_score = round(max(0.0, min(1.0, earned / float(total))), 6)
    passed = bool(earned == total and total > 0)
    g_end = time.monotonic_ns()
    res = GradeResult(
        run_task_id=run_task_id,
        benchmark="tac",
        case_id=case_id,
        grade_status="graded",
        score=norm_score,
        passed=passed,
        grade_start_ns=g_start,
        grade_end_ns=g_end,
        details={
            "mode": "service_free",
            "tac_native_status": "scored",
            "result": earned,
            "total": total,
            "checkpoints": raw_score.get("checkpoints", []),
        },
    )
    atomic_write_json(wdir / "grade-result.json", res.to_dict())
    return res


def cleanup_service_free(workdir: Path) -> dict[str, Any]:
    """Reap processes running under `sandbox_uid`, release UID reservation, and remove `chroot_rootfs`."""
    wdir = Path(workdir).resolve()
    sandbox_uid = resolve_tac_uid(wdir)
    killed = _kill_processes_by_uid({sandbox_uid})
    release_tac_uid(wdir)
    rootfs = wdir / "chroot_rootfs"
    if rootfs.exists():
        shutil.rmtree(rootfs)
    return {
        "cleaned": not rootfs.exists(),
        "mode": "service_free",
        "sandbox_uid": sandbox_uid,
        "killed_pids": killed,
    }


__all__ = [
    "TAC_UID_MIN",
    "TAC_UID_SPAN",
    "_GRADER_DRIVER",
    "_SERVICE_FREE_WORKER_SOURCE",
    "allocate_tac_uid",
    "cleanup_service_free",
    "grade_service_free",
    "prepare_service_free",
    "release_tac_uid",
    "resolve_tac_uid",
    "run_online_service_free",
]
