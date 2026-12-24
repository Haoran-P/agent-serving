"""Three-stage BenchmarkPlugin for SWE-bench Lite (`swe`).

Separates:
1. `prepare`: Unpacks the pinned rootless OCI image via `umoci`, installs `chroot_exec.py` and
   `agent-config`, performs `env.setup()` (`chown` to per-workdir isolated `sandbox_uid` +
   `git reset --hard base_commit`), verifies unprivileged seccomp socket-denial, runs the official
   `swebench` `baseline` pytest control (`PASS_TO_PASS` passes, `FAIL_TO_PASS` fails), and resets
   `/testbed` again — with ZERO requests to Gateway/vLLM.
2. `run_online`: Runs `DefaultAgent` via `SWE_PYTHON` against `{gateway_url}/tokenize` and streaming
   `{gateway_url}/v1/chat/completions` carrying `X-Task-Id`, `X-Task-Priority`, `X-Task-Role: agent`
   on `requests.Session`, saves `prediction.patch`, and writes `online-result.json`.
3. `grade`: Resets `/testbed` offline, applies `prediction.patch` (`git apply --whitespace=nowarn -`)
   if non-empty, runs official `swebench` `evaluate` pytest to obtain `resolved`, and writes
   `grade-result.json` (workspace `rootfs` cleanup is delegated to `cleanup()`).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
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
    EXTERNAL_GLUE_DIR,
    SLO_OUTPUTS_DIR,
    SMOKE_DIR,
    SWE_PYTHON,
    THUNDER_DIR,
    UMOCI_BIN_DEFAULT,
    VALID_PRIORITIES,
    BenchmarkPlugin,
    GradeResult,
    OnlineRunResult,
    RequestSpan,
    StageSpan,
    ToolSpan,
    atomic_write_json,
)
from bench.plugins._sandbox_reap import _allocate_swe_uid, _kill_processes_by_uid

def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


SWE_DATASET_PATH = Path(
    os.environ.get(
        "BENCH_SWE_DATASET_PATH",
        str(
            (BENCH_ASSETS_ROOT / "swe/datasets/SWE-bench_Lite-48/test.jsonl")
            if _safe_is_file(BENCH_ASSETS_ROOT / "swe/datasets/SWE-bench_Lite-48/test.jsonl")
            else (THUNDER_DIR / "datasets/SWE-bench_Lite-48/test.jsonl")
        ),
    )
)
SWE_OCI_DIR = Path(
    os.environ.get(
        "BENCH_SWE_OCI_DIR",
        str((BENCH_ASSETS_ROOT / "swe/oci") if _safe_is_dir(BENCH_ASSETS_ROOT / "swe/oci") else (THUNDER_DIR / "runs/slowdown-48/oci")),
    )
)
SWE_ENV_DESCRIPTORS_DIR = Path(
    os.environ.get(
        "BENCH_SWE_DESCRIPTORS_DIR",
        str(
            (BENCH_ASSETS_ROOT / "swe/environments")
            if _safe_is_dir(BENCH_ASSETS_ROOT / "swe/environments")
            else (THUNDER_DIR / "runs/slowdown-48/environments")
        ),
    )
)
SWE_MIXED_SOURCE_DIR = SLO_OUTPUTS_DIR / "mixed-qwen-60-20261124/swe"
UMOCI_BIN = UMOCI_BIN_DEFAULT
MINI_SWE_SRC = Path(
    os.environ.get(
        "BENCH_MINI_SWE_SRC",
        str(
            (EXTERNAL_GLUE_DIR / "swe/mini_swe_src")
            if _safe_is_dir(EXTERNAL_GLUE_DIR / "swe/mini_swe_src")
            else (THUNDER_DIR / "ThunderAgent/examples/inference/mini-swe-agent/src")
        ),
    )
)
CHROOT_EXEC_TEMPLATE = Path(
    os.environ.get(
        "BENCH_SWE_CHROOT_TEMPLATE",
        str((EXTERNAL_GLUE_DIR / "swe/chroot_exec.py") if _safe_is_file(EXTERNAL_GLUE_DIR / "swe/chroot_exec.py") else (SMOKE_DIR / "swe/chroot_exec.py")),
    )
)
SWE_CHROOT_INNER_TEMPLATE = EXTERNAL_GLUE_DIR / "swe/swe_chroot_exec.py"
SWE_EXPANDED_ASSETS_ROOT = Path(
    os.environ.get(
        "BENCH_SWE_EXPANDED_ASSETS_ROOT",
        "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/swe_expanded_assets",
    )
)


def _resolve_swe_sandbox_uid(workdir: Path) -> int:
    meta_path = Path(workdir).resolve() / "prepare-meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            raw_uid = meta.get("sandbox_uid") or meta.get("uid")
            if raw_uid is not None:
                return int(raw_uid)
        except (ValueError, OSError, TypeError):
            pass
    return _allocate_swe_uid(workdir)


def _env_flag_enabled(name: str, env: dict[str, str] | None = None) -> bool:
    src = os.environ if env is None else env
    return str(src.get(name, "")).strip().lower() in ("1", "true", "yes")


def _should_skip_baseline_pytest(env: dict[str, str] | None = None) -> bool:
    return _env_flag_enabled("BENCH_SWE_SKIP_BASELINE_PYTEST", env)


def _compute_swe_token_budget(
    count: int,
    max_model_len: int = 65536,
    *,
    live_tool_replay: bool = False,
) -> int | None:
    """Compute SWE completion token budget; returns None if context length is exceeded."""
    budget = min(8192, max_model_len - count - 64)
    if budget < 512:
        if live_tool_replay and (max_model_len - count) > 16:
            return max_model_len - count - 16
        return None
    return budget


def _run_swe_stage(
    args: list[str],
    *,
    cwd: Path,
    log_path: Path,
    timeout_s: float,
    sandbox_uid: int,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> tuple[int | None, bool]:
    """Run `_swe_stage.py` in a dedicated session and reap child PGIDs + sandbox UID on timeout."""
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            args,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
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
                raise subprocess.TimeoutExpired(args, timeout_s)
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
        raise subprocess.CalledProcessError(rc, args)
    return rc, False


def _normalize_gateway_base(gateway_url: str) -> str:
    raw = gateway_url.strip().rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-3].rstrip("/")
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid gateway_url: {gateway_url!r}")
    return raw


def _candidate_swe_dataset_paths() -> list[Path]:
    cands: list[Path] = [SWE_DATASET_PATH]
    for rel in (
        "datasets/SWE-bench_Lite-300/test.jsonl",
        "datasets/SWE-bench_Lite-286/test.jsonl",
        "datasets/SWE-bench_Lite/test.jsonl",
        "datasets/test.jsonl",
    ):
        p = SWE_EXPANDED_ASSETS_ROOT / rel
        if p.is_file() and p not in cands:
            cands.append(p)
    ds_root = SWE_EXPANDED_ASSETS_ROOT / "datasets"
    if ds_root.is_dir():
        for p in sorted(ds_root.rglob("*.jsonl")):
            if p.is_file() and p not in cands:
                cands.append(p)
    return cands


def _load_swe_task(case_id: str) -> dict[str, Any]:
    searched: list[Path] = []
    for ds_path in _candidate_swe_dataset_paths():
        if not ds_path.is_file():
            continue
        searched.append(ds_path)
        for line in ds_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("instance_id") == case_id:
                return row
    if not searched:
        raise FileNotFoundError(f"SWE-bench dataset not found: {SWE_DATASET_PATH}")
    raise ValueError(f"Unknown SWE-bench Lite case_id: {case_id!r} (searched {[str(p) for p in searched]})")


def _resolve_descriptor_path(case_id: str) -> Path:
    mixed_candidate = SWE_MIXED_SOURCE_DIR / case_id / case_id / "umoci.json"
    if mixed_candidate.is_file():
        return mixed_candidate
    env_candidate = SWE_ENV_DESCRIPTORS_DIR / case_id / "umoci.json"
    if env_candidate.is_file():
        return env_candidate
    expanded_candidate = SWE_EXPANDED_ASSETS_ROOT / "environments" / case_id / "umoci.json"
    if expanded_candidate.is_file():
        return expanded_candidate
    raise FileNotFoundError(f"Missing SWE OCI descriptor umoci.json for {case_id!r}")


def _resolve_oci_dir_for_descriptor(desc: dict[str, Any], case_id: str) -> Path:
    cands: list[Path] = [SWE_OCI_DIR]
    exp_oci = SWE_EXPANDED_ASSETS_ROOT / "oci"
    if exp_oci.is_dir() and exp_oci not in cands:
        cands.append(exp_oci)
    for oci_dir in cands:
        idx_path = oci_dir / "index.json"
        if not idx_path.is_file():
            continue
        manifests = json.loads(idx_path.read_text(encoding="utf-8")).get("manifests") or []
        if desc in manifests:
            return oci_dir
    raise ValueError(
        f"SWE OCI descriptor for {case_id!r} missing from {[str(p / 'index.json') for p in cands]}"
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


_CHROOT_EXEC_FALLBACK = '''"""Use the historical SWE executor with an additional network syscall filter."""
import ctypes
import errno
import runpy

libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(38, 1, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")

seccomp = ctypes.CDLL("libseccomp.so.2")
seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
seccomp.seccomp_init.restype = ctypes.c_void_p
seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
seccomp.seccomp_rule_add.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
]
seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
context = seccomp.seccomp_init(0x7FFF0000)
if not context:
    raise RuntimeError("seccomp initialization failed")
try:
    for name in (b"socket", b"connect", b"socketcall", b"io_uring_setup"):
        syscall = seccomp.seccomp_syscall_resolve_name(name)
        if syscall == -1 or seccomp.seccomp_rule_add(context, 0x00050000 | errno.EPERM, syscall, 0) != 0:
            raise RuntimeError(f"seccomp rule failed for {name.decode()}")
    if seccomp.seccomp_load(context) != 0:
        raise RuntimeError("seccomp activation failed")
finally:
    seccomp.seccomp_release(context)

import os as _os; runpy.run_path(_os.environ.get("BENCH_SWE_CHROOT_EXEC", str( __import__("pathlib").Path(__file__).resolve().parent / "swe_chroot_exec.py" )), run_name="__main__")
'''

_SWE_STAGE_SCRIPT = '''"""Isolated SWE helper for offline `prepare` / `grade` and online `run_online`."""
from __future__ import annotations

from datetime import datetime, timezone
import itertools
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from uuid import uuid4

_ACTIVE_CHILD_PGIDS: set[int] = set()


def _reap_active_children_and_exit(_signum: int, _frame: object) -> None:
    for cpgid in list(_ACTIVE_CHILD_PGIDS):
        try:
            os.killpg(cpgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    os._exit(143)


signal.signal(signal.SIGTERM, _reap_active_children_and_exit)
signal.signal(signal.SIGINT, _reap_active_children_and_exit)

CONFIG = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
STAGE = CONFIG["stage"]
CASE_DIR = Path(CONFIG["case_dir"]).resolve()
WORKDIR = Path(CONFIG["workdir"]).resolve()
IID = CONFIG["case_id"]
ROOTFS = CASE_DIR / IID / "rootfs"
UID = int(CONFIG["uid"])
MODEL = CONFIG["model"]
MINI = Path(CONFIG["mini_swe_src"])
TASK = CONFIG["task"]

os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(CASE_DIR / "agent-config")
os.environ["MSWEA_SILENT_STARTUP"] = "1"
sys.path.insert(0, str(MINI))

event_ids = itertools.count(1)


def _atomic_write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    tmp.replace(path)


def stamp() -> dict:
    wall_ns = time.time_ns()
    return {
        "wall_time_ns": wall_ns,
        "utc": datetime.fromtimestamp(wall_ns / 1e9, timezone.utc).isoformat(),
        "monotonic_ns": time.monotonic_ns(),
    }


def emit_event(kind: str, phase: str, **fields) -> int:
    st = stamp()
    with (CASE_DIR / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps({"task_id": IID, "kind": kind, "phase": phase, **st, **fields}, ensure_ascii=False)
            + "\\n"
        )
    return int(st["monotonic_ns"])


class Environment:
    def __init__(self) -> None:
        self.record_agent_tools = False
        self.tool_spans: list[dict] = []

    def get_template_vars(self) -> dict:
        return {"cwd": "/testbed", "timeout": 120}

    def execute(self, command: str, cwd: str = "", timeout: int = 120, input_text: str | None = None) -> dict:
        if cwd not in ("", "/testbed"):
            raise ValueError(f"Unsupported cwd: {cwd!r}")
        (ROOTFS / "dev/null").write_bytes(b"")
        ev_id = next(event_ids)
        t_start = emit_event("tool", "start", event_id=ev_id, command=command)
        args = [sys.executable, str(CASE_DIR / "chroot_exec.py"), str(ROOTFS), str(UID), command]
        proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        _ACTIVE_CHILD_PGIDS.add(proc.pid)
        try:
            output, _ = proc.communicate(input=input_text, timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            output, _ = proc.communicate()
            t_end = emit_event(
                "tool",
                "end",
                event_id=ev_id,
                outcome="timeout",
                returncode=proc.returncode,
                output_bytes=len(output.encode("utf-8", errors="replace")),
            )
            if self.record_agent_tools:
                self.tool_spans.append(
                    {
                        "name": "bash",
                        "role": "agent",
                        "start_ns": t_start,
                        "end_ns": t_end,
                        "blocking": True,
                        "status": "error",
                        "dispatched": True,
                        "metadata": {"event_id": ev_id, "returncode": proc.returncode, "outcome": "timeout"},
                    }
                )
            raise subprocess.TimeoutExpired(args, timeout, output=output.encode("utf-8", errors="replace"))
        finally:
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                proc.wait()
            _ACTIVE_CHILD_PGIDS.discard(proc.pid)

        t_end = emit_event(
            "tool",
            "end",
            event_id=ev_id,
            outcome="completed",
            returncode=proc.returncode,
            output_bytes=len(output.encode("utf-8", errors="replace")),
        )
        if self.record_agent_tools:
            self.tool_spans.append(
                {
                    "name": "bash",
                    "role": "agent",
                    "start_ns": t_start,
                    "end_ns": t_end,
                    "blocking": True,
                    "status": "ok" if proc.returncode == 0 else "error",
                    "dispatched": True,
                    "metadata": {"event_id": ev_id, "returncode": proc.returncode},
                }
            )
        return {"output": output, "returncode": proc.returncode}

    def setup(self) -> None:
        home = ROOTFS / "home/swe-agent"
        home.mkdir(parents=True, exist_ok=True)
        (ROOTFS / "dev").mkdir(parents=True, exist_ok=True)
        sink = ROOTFS / "dev/null"
        sink.touch(exist_ok=True)
        sink.chmod(0o666)
        for tree in (ROOTFS / "testbed", home, ROOTFS / "opt/miniconda3/envs/testbed"):
            if not tree.exists():
                continue
            if os.geteuid() == 0 and os.environ.get("BENCH_FORCE_PROOT") != "1":
                for parent, _, files in os.walk(tree):
                    os.chown(parent, UID, UID)
                    for name in files:
                        os.lchown(Path(parent) / name, UID, UID)
        self.reset()

    def reset(self) -> None:
        res = self.execute(f"git reset --hard {TASK['base_commit']} && git clean -fd && git rev-parse HEAD")
        if res["returncode"] != 0 or TASK["base_commit"] not in res["output"]:
            raise RuntimeError("Repository reset failed: " + res["output"])


def run_swebench_eval(env: Environment, label: str, patch: str) -> dict:
    from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS
    from swebench.harness.grading import get_eval_report
    from swebench.harness.test_spec.python import make_eval_script_list_py
    from swebench.harness.test_spec.test_spec import TestSpec

    specs = MAP_REPO_VERSION_TO_SPECS[TASK["repo"]][TASK["version"]]
    commands = make_eval_script_list_py(
        TASK, specs, "testbed", "/testbed", TASK["base_commit"], TASK["test_patch"]
    )
    pre_install_seds = [
        cmd for cmd in (specs.get("pre_install") or [])
        if cmd.lstrip().startswith("sed -i ")
    ]
    if pre_install_seds:
        try:
            insert_at = commands.index("cd /testbed") + 1
        except ValueError:
            insert_at = 0
        commands = [*commands[:insert_at], *pre_install_seds, *commands[insert_at:]]
    spec = TestSpec(
        instance_id=IID,
        repo=TASK["repo"],
        version=TASK["version"],
        repo_script_list=[],
        eval_script_list=commands,
        env_script_list=[],
        arch="x86_64",
        FAIL_TO_PASS=json.loads(TASK["FAIL_TO_PASS"]),
        PASS_TO_PASS=json.loads(TASK["PASS_TO_PASS"]),
        language="py",
        docker_specs={},
        namespace=None,
    )
    emit_event("grader", "start", label=label)
    try:
        output = env.execute("/bin/bash -s", timeout=1200, input_text=spec.eval_script)
        log = CASE_DIR / f"{label}.log"
        log.write_text(output["output"], encoding="utf-8")
        prediction = {"instance_id": IID, "model_name_or_path": MODEL, "model_patch": patch}
        report = get_eval_report(spec, prediction, str(log), include_tests_status=True)[IID]
        _atomic_write(CASE_DIR / f"{label}.json", report)
    except Exception as exc:
        emit_event("grader", "end", label=label, outcome="error", error=str(exc))
        raise
    emit_event(
        "grader",
        "end",
        label=label,
        outcome="completed",
        resolved=bool(report.get("resolved")),
        returncode=output["returncode"],
    )
    return report


def do_prepare() -> None:
    def _deny_net(*_a, **_kw):
        raise RuntimeError("Network forbidden during SWE prepare")

    socket.socket.connect = _deny_net  # type: ignore[method-assign]
    env = Environment()
    emit_event("task", "setup_start")
    env.setup()
    env.execute("find /testbed -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null; find /testbed -name '*.pyc' -delete 2>/dev/null; true")
    _rootfs = globals().get("ROOTFS")
    if _rootfs is not None and (
        (_rootfs / "testbed/lib/matplotlib").is_dir()
        or list(_rootfs.glob("opt/miniconda3/envs/testbed/lib/python*/site-packages/matplotlib"))
    ):
        try:
            env.execute(
                "MPLBACKEND=Agg python -B -c 'import matplotlib.font_manager as fm; _ = fm.fontManager'",
                timeout=60,
            )
        except Exception:
            pass
    control = env.execute("id -u; python -c 'import socket; socket.socket()'")
    first_line = control["output"].splitlines()[0] if control["output"].splitlines() else ""
    if (
        control["returncode"] == 0
        or first_line != str(UID)
        or "PermissionError" not in control["output"]
    ):
        raise RuntimeError(f"SWE chroot isolation control failed: {control}")
    skip_baseline = bool(CONFIG.get("skip_baseline_pytest")) or (
        str(os.environ.get("BENCH_SWE_SKIP_BASELINE_PYTEST", "")).strip().lower()
        in ("1", "true", "yes")
    )
    if skip_baseline:
        emit_event("task", "setup_done", baseline_pytest_skipped=True)
        _atomic_write(
            CASE_DIR / "prepare-baseline.json",
            {
                "uid_verified": UID,
                "socket_blocked": True,
                "baseline_pytest_skipped": True,
                "baseline_patch_applied": False,
                "pass_to_pass_failures": 0,
                "fail_to_pass_failures": 0,
            },
        )
        return
    baseline = run_swebench_eval(env, "baseline", "baseline-check")
    tests = baseline.get("tests_status", {})
    if (
        not baseline.get("patch_successfully_applied")
        or tests.get("PASS_TO_PASS", {}).get("failure")
        or not tests.get("FAIL_TO_PASS", {}).get("failure")
    ):
        raise RuntimeError(f"Official SWE grader baseline control failed: {baseline}")
    env.reset()
    env.execute("find /testbed -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null; find /testbed -name '*.pyc' -delete 2>/dev/null; true")
    emit_event("task", "setup_done")
    _atomic_write(
        CASE_DIR / "prepare-baseline.json",
        {
            "uid_verified": UID,
            "socket_blocked": True,
            "baseline_patch_applied": True,
            "pass_to_pass_failures": len(tests.get("PASS_TO_PASS", {}).get("failure") or []),
            "fail_to_pass_failures": len(tests.get("FAIL_TO_PASS", {}).get("failure") or []),
        },
    )


def do_online() -> None:
    import requests
    import yaml
    from minisweagent.agents.default import ContextLengthExceeded, DefaultAgent

    gateway_base = CONFIG["gateway_base"]
    run_task_id = CONFIG["run_task_id"]
    headers = CONFIG["headers"]
    job_timeout_s = max(5, int(math.ceil(float(CONFIG["timeout_s"]))) + 30)

    class GatewayModel:
        n_calls = 0
        cost = 0.0

        def __init__(self) -> None:
            self.session = requests.Session()
            self.session.trust_env = False
            self.session.headers.update(headers)
            self.requests_spans: list[dict] = []
            self.stage_spans: list[dict] = []

        def get_template_vars(self) -> dict:
            return {"model_name": MODEL}

        def query_stream_timed(self, messages: list[dict]):
            msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
            call = self.n_calls + 1
            options = {"enable_thinking": True, "preserve_thinking": False}
            tok_start = emit_event("tokenize", "start", call=call)
            try:
                tok_resp = self.session.post(
                    f"{gateway_base}/tokenize",
                    json={
                        "model": MODEL,
                        "messages": msgs,
                        "add_generation_prompt": True,
                        "chat_template_kwargs": options,
                    },
                    timeout=30,
                )
                tok_resp.raise_for_status()
                tok_data = tok_resp.json()
                count = int(tok_data["count"])
            except Exception as exc:
                tok_end = emit_event("tokenize", "end", call=call, outcome="error", error=str(exc))
                self.stage_spans.append(
                    {"label": "输入分词", "category": "tokenize", "start_ns": tok_start, "end_ns": tok_end}
                )
                raise
            tok_end = emit_event("tokenize", "end", call=call, outcome="completed", prompt_tokens=count)
            self.stage_spans.append(
                {"label": "输入分词", "category": "tokenize", "start_ns": tok_start, "end_ns": tok_end}
            )

            raw_rem_minus_64 = 65536 - count - 64
            if tok_data.get("max_model_len"):
                raw_rem_minus_64 = int(tok_data["max_model_len"]) - count - 64
            budget = min(8192, raw_rem_minus_64)
            if budget < 512:
                live_tool_replay = str(os.environ.get("BENCH_LIVE_TOOL_REPLAY", "")).strip().lower() in (
                    "1",
                    "true",
                    "yes",
                )
                eff_rem = raw_rem_minus_64 + 64
                if live_tool_replay and eff_rem > 16:
                    budget = eff_rem - 16
                else:
                    raise ContextLengthExceeded(f"Prompt reached {count} tokens")

            self.n_calls = call
            client_req_id = f"swe-{run_task_id}-c{call}-{uuid4().hex[:8]}"
            first_stamp = None
            last_stamp = None
            contents: list[str] = []
            reasoning: list[str] = []
            request_id: str | None = None
            usage: dict | None = None
            server_metrics: dict | None = None
            finish_reason: str | None = None

            m_start = emit_event("model", "start", call=call, prompt_tokens=count, max_tokens=budget)
            try:
                with self.session.post(
                    f"{gateway_base}/v1/chat/completions",
                    headers={"X-Request-Id": client_req_id},
                    json={
                        "model": MODEL,
                        "messages": msgs,
                        "max_tokens": budget,
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "top_k": 20,
                        "seed": 42,
                        "chat_template_kwargs": options,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                    stream=True,
                    timeout=float(os.environ.get("BENCH_SWE_HTTP_TIMEOUT_S", "600")),
                ) as response:
                    response.raise_for_status()
                    ctype = response.headers.get("Content-Type", "").lower()
                    if "event-stream" in ctype or not ctype.startswith("application/json"):
                        saw_done = False
                        for line in response.iter_lines(chunk_size=64):
                            if saw_done or not line.startswith(b"data:"):
                                continue
                            data = line[5:].strip()
                            if not data:
                                continue
                            if data == b"[DONE]":
                                saw_done = True
                                continue
                            chunk = json.loads(data)
                            request_id = chunk.get("id", request_id)
                            usage = chunk.get("usage") or usage
                            choice = next(iter(chunk.get("choices") or ()), {})
                            server_metrics = chunk.get("metrics") or choice.get("metrics") or server_metrics
                            finish_reason = choice.get("finish_reason") or finish_reason
                            delta = choice.get("delta") or {}
                            c_piece = delta.get("content") or ""
                            r_piece = delta.get("reasoning") or delta.get("reasoning_content") or ""
                            if c_piece or r_piece:
                                last_stamp = stamp()
                                if first_stamp is None:
                                    first_stamp = last_stamp
                                    emit_event(
                                        "model",
                                        "first_token",
                                        call=call,
                                        request_id=request_id,
                                        token_stamp=first_stamp,
                                    )
                                contents.append(c_piece)
                                reasoning.append(r_piece)
                    else:
                        body_obj = response.json()
                        request_id = body_obj.get("id", request_id)
                        usage = body_obj.get("usage") or usage
                        choice = next(iter(body_obj.get("choices") or ()), {})
                        server_metrics = body_obj.get("metrics") or choice.get("metrics") or server_metrics
                        finish_reason = choice.get("finish_reason") or finish_reason
                        msg = choice.get("message") or {}
                        c_piece = msg.get("content") or ""
                        r_piece = msg.get("reasoning") or msg.get("reasoning_content") or ""
                        if c_piece or r_piece:
                            first_stamp = last_stamp = stamp()
                            contents.append(c_piece)
                            reasoning.append(r_piece)
            except Exception as exc:
                m_end = emit_event(
                    "model", "end", call=call, outcome="error", request_id=request_id, error=str(exc)
                )
                self.requests_spans.append(
                    {
                        "request_id": str(request_id or client_req_id),
                        "role": "agent",
                        "turn": call,
                        "start_ns": m_start,
                        "end_ns": m_end,
                        "input_tokens": count,
                        "output_tokens": int((usage or {}).get("completion_tokens") or 0),
                        "first_token_ns": first_stamp["monotonic_ns"] if first_stamp else None,
                        "server_metrics": dict(server_metrics or {}),
                        "status": "error",
                    }
                )
                raise

            m_end = emit_event(
                "model",
                "end",
                call=call,
                outcome="completed",
                request_id=request_id,
                usage=usage,
                finish_reason=finish_reason,
                last_token=last_stamp,
                server_metrics=server_metrics,
            )
            u_dict = usage or {}
            self.requests_spans.append(
                {
                    "request_id": str(request_id or client_req_id),
                    "role": "agent",
                    "turn": call,
                    "start_ns": m_start,
                    "end_ns": m_end,
                    "input_tokens": int(u_dict.get("prompt_tokens") or count),
                    "output_tokens": int(u_dict.get("completion_tokens") or 0),
                    "first_token_ns": first_stamp["monotonic_ns"] if first_stamp else None,
                    "server_metrics": dict(server_metrics or {}),
                    "status": "completed",
                }
            )
            with (CASE_DIR / "model.jsonl").open("a", encoding="utf-8") as mf:
                mf.write(
                    json.dumps(
                        {
                            "call": call,
                            "request_id": request_id,
                            "prompt_tokens": count,
                            "max_tokens": budget,
                            "completion_usage": usage,
                            "finish_reason": finish_reason,
                            "server_metrics": server_metrics,
                            "content": "".join(contents),
                            "reasoning": "".join(reasoning),
                        },
                        ensure_ascii=False,
                    )
                    + "\\n"
                )
            return {"content": "".join(contents)}, {
                "first_token_ts": first_stamp["wall_time_ns"] / 1e9 if first_stamp else None,
                "last_token_ts": last_stamp["wall_time_ns"] / 1e9 if last_stamp else None,
            }

    env = Environment()
    model = GatewayModel()
    agent = None
    agent_start_ns = time.monotonic_ns()
    agent_end_ns = agent_start_ns
    exit_status = "error"
    err_str: str | None = None

    try:
        cfg = yaml.safe_load((MINI / "minisweagent/config/extra/swebench.yaml").read_text(encoding="utf-8"))[
            "agent"
        ]
        cfg.update(step_limit=75, cost_limit=0, job_timeout=job_timeout_s)
        agent = DefaultAgent(model, env, **cfg)
        agent_start_ns = emit_event("task", "start")
        env.record_agent_tools = True
        try:
            exit_status, _ = agent.run(TASK["problem_statement"])
        finally:
            env.record_agent_tools = False
            agent_end_ns = emit_event(
                "task", "agent_end", outcome=str(exit_status), model_calls=model.n_calls
            )

        diff = env.execute("git diff " + TASK["base_commit"])
        if diff["returncode"] != 0:
            raise RuntimeError("Failed to collect git diff patch: " + diff["output"])
        patch = diff["output"]
        (CASE_DIR / "prediction.patch").write_text(patch, encoding="utf-8")
        (WORKDIR / "prediction.patch").write_text(patch, encoding="utf-8")
    except Exception as exc:
        err_str = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if agent is not None:
            _atomic_write(
                CASE_DIR / "trajectory.json",
                {"messages": agent.messages, "step_timings": agent.step_timings},
            )
        _atomic_write(
            CASE_DIR / "_online_trace.json",
            {
                "agent_start_ns": agent_start_ns,
                "agent_end_ns": max(agent_start_ns, agent_end_ns),
                "exit_status": str(exit_status),
                "model_calls": model.n_calls,
                "requests": model.requests_spans,
                "tools": env.tool_spans,
                "events": model.stage_spans,
                "error": err_str,
            },
        )
        model.session.close()


def do_grade() -> None:
    def _deny_net(*_a, **_kw):
        raise RuntimeError("Network forbidden during SWE offline grade")

    socket.socket.connect = _deny_net  # type: ignore[method-assign]
    patch_path = Path(CONFIG["patch_path"])
    patch = patch_path.read_text(encoding="utf-8") if patch_path.is_file() else ""
    env = Environment()
    env.reset()
    if patch.strip():
        applied = env.execute("git apply --whitespace=nowarn -", input_text=patch)
        if applied["returncode"] != 0:
            (CASE_DIR / "patch-apply.log").write_text(applied["output"], encoding="utf-8")
            report = {
                "resolved": False,
                "patch_successfully_applied": False,
                "reason": "patch_apply_failed",
            }
        else:
            report = run_swebench_eval(env, "evaluation", patch)
    else:
        report = {
            "resolved": False,
            "patch_successfully_applied": False,
            "reason": "empty patch",
        }
    _atomic_write(CASE_DIR / "grade-report.json", report)


if __name__ == "__main__":
    {"prepare": do_prepare, "online": do_online, "grade": do_grade}[STAGE]()
'''


def _salvage_swe_events(
    raw_events: list[dict[str, Any]],
    *,
    run_task_id: str,
    online_start_ns: int,
    online_end_ns: int,
) -> tuple[list[RequestSpan], list[ToolSpan], list[StageSpan], int, int, str | None]:
    """Salvage completed and unclosed spans from `events.jsonl` after crash/timeout."""
    history = [
        ev for ev in raw_events if int(ev.get("monotonic_ns") or 0) >= online_start_ns
    ]
    pending: dict[tuple[Any, Any], dict[str, Any]] = {}
    first_tok: dict[tuple[Any, Any], int] = {}
    requests_spans: list[RequestSpan] = []
    tool_spans: list[ToolSpan] = []
    stage_spans: list[StageSpan] = []
    raw_agent_start = online_start_ns
    raw_agent_end = online_end_ns
    exit_status: str | None = None

    for ev in history:
        kind, phase, mono = ev.get("kind"), ev.get("phase"), int(ev["monotonic_ns"])
        if kind == "task":
            if phase == "start":
                raw_agent_start = mono
            elif phase == "agent_end":
                raw_agent_end = mono
                if ev.get("outcome") is not None:
                    exit_status = str(ev["outcome"])
            continue
        key = (kind, ev.get("call", ev.get("event_id", ev.get("label"))))
        if phase == "start":
            pending[key] = ev
        elif kind == "model" and phase == "first_token":
            first_tok[key] = int((ev.get("token_stamp") or {}).get("monotonic_ns") or mono)
        elif phase == "end" and key in pending:
            begin = int(pending.pop(key)["monotonic_ns"])
            if kind == "model":
                u = ev.get("usage") or {}
                requests_spans.append(
                    RequestSpan(
                        request_id=str(
                            ev.get("request_id") or f"{run_task_id}-swe-c{ev.get('call')}"
                        ),
                        role="agent",
                        turn=int(ev.get("call") or len(requests_spans) + 1),
                        start_ns=begin,
                        end_ns=mono,
                        input_tokens=int(u.get("prompt_tokens") or 0),
                        output_tokens=int(u.get("completion_tokens") or 0),
                        first_token_ns=first_tok.get(key),
                        server_metrics=dict(ev.get("server_metrics") or {}),
                        status="completed" if ev.get("outcome") == "completed" else "error",
                    )
                )
            elif kind == "tool":
                tool_spans.append(
                    ToolSpan(
                        name="bash",
                        role="agent",
                        start_ns=begin,
                        end_ns=mono,
                        blocking=True,
                        status=(
                            "ok"
                            if ev.get("outcome") == "completed" and ev.get("returncode") == 0
                            else "error"
                        ),
                        dispatched=True,
                        metadata={"event_id": ev.get("event_id"), "returncode": ev.get("returncode")},
                    )
                )
            elif kind == "tokenize":
                stage_spans.append(
                    StageSpan(label="输入分词", category="tokenize", start_ns=begin, end_ns=mono)
                )

    for key, ev in sorted(pending.items(), key=lambda kv: int(kv[1].get("monotonic_ns") or 0)):
        kind = ev.get("kind")
        begin = int(ev["monotonic_ns"])
        if kind == "tool":
            meta: dict[str, Any] = {}
            if ev.get("event_id") is not None:
                meta["event_id"] = ev.get("event_id")
            tool_spans.append(
                ToolSpan(
                    name="bash",
                    role="agent",
                    start_ns=begin,
                    end_ns=None,
                    blocking=True,
                    status="error",
                    dispatched=True,
                    metadata=meta,
                )
            )
        elif kind == "model":
            call_num = int(ev.get("call") or len(requests_spans) + 1)
            requests_spans.append(
                RequestSpan(
                    request_id=str(
                        ev.get("request_id") or f"{run_task_id}-swe-c{call_num}"
                    ),
                    role="agent",
                    turn=call_num,
                    start_ns=begin,
                    end_ns=online_end_ns,
                    input_tokens=0,
                    output_tokens=0,
                    first_token_ns=first_tok.get(key),
                    server_metrics={},
                    status="error",
                )
            )

    return requests_spans, tool_spans, stage_spans, raw_agent_start, raw_agent_end, exit_status


class SWEPlugin(BenchmarkPlugin):
    """Layer 1 3-stage adapter for SWE-bench Lite (`swe`)."""

    family = "swe"

    def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
        if not SWE_PYTHON.is_file():
            raise FileNotFoundError(f"SWE Python environment not found: {SWE_PYTHON}")
        if not UMOCI_BIN.is_file():
            raise FileNotFoundError(f"umoci binary not found: {UMOCI_BIN}")
        if not SWE_OCI_DIR.is_dir() and not (SWE_EXPANDED_ASSETS_ROOT / "oci").is_dir():
            raise FileNotFoundError(f"SWE OCI image store not found: {SWE_OCI_DIR}")

        task = _load_swe_task(case_id)
        descriptor_path = _resolve_descriptor_path(case_id)
        desc = json.loads(descriptor_path.read_text(encoding="utf-8"))["from_descriptor_path"][
            "descriptor_walk"
        ][0]
        oci_dir = _resolve_oci_dir_for_descriptor(desc, case_id)
        image_name = desc["annotations"]["org.opencontainers.image.ref.name"]

        workdir = Path(workdir).resolve()
        case_dir = workdir / "swe" / case_id
        bundle_dir = case_dir / case_id
        if bundle_dir.exists() or bundle_dir.is_symlink():
            raise FileExistsError(f"SWE bundle directory already exists: {bundle_dir}")

        sandbox_uid = _allocate_swe_uid(workdir)
        shutil.rmtree(Path(f"/dev/shm/swe_shm_{os.getuid()}_{sandbox_uid}"), ignore_errors=True)
        try:
            case_dir.mkdir(parents=True, exist_ok=True)
            (case_dir / "agent-config").mkdir(exist_ok=True)

            if CHROOT_EXEC_TEMPLATE.is_file():
                shutil.copyfile(CHROOT_EXEC_TEMPLATE, case_dir / "chroot_exec.py")
            else:
                (case_dir / "chroot_exec.py").write_text(_CHROOT_EXEC_FALLBACK, encoding="utf-8")
            if SWE_CHROOT_INNER_TEMPLATE.is_file():
                shutil.copyfile(SWE_CHROOT_INNER_TEMPLATE, case_dir / "swe_chroot_exec.py")

            with (case_dir / "unpack.log").open("w", encoding="utf-8") as unpack_log:
                subprocess.run(
                    [
                        str(UMOCI_BIN),
                        "unpack",
                        "--rootless",
                        "--image",
                        f"{oci_dir}:{image_name}",
                        str(bundle_dir),
                    ],
                    stdout=unpack_log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )

            unpacked_desc = json.loads((bundle_dir / "umoci.json").read_text(encoding="utf-8"))[
                "from_descriptor_path"
            ]["descriptor_walk"][0]
            if unpacked_desc != desc:
                raise RuntimeError(f"Unpacked OCI descriptor mismatch for {case_id}")

            stage_script = case_dir / "_swe_stage.py"
            prep_cfg = case_dir / "_prepare_config.json"
            stage_script.write_text(_SWE_STAGE_SCRIPT, encoding="utf-8")
            atomic_write_json(
                prep_cfg,
                {
                    "stage": "prepare",
                    "case_dir": str(case_dir),
                    "workdir": str(workdir),
                    "case_id": case_id,
                    "uid": sandbox_uid,
                    "model": get_active_model_id(),
                    "mini_swe_src": str(MINI_SWE_SRC),
                    "task": task,
                    "skip_baseline_pytest": _should_skip_baseline_pytest(),
                },
            )

            _run_swe_stage(
                [str(SWE_PYTHON), "-u", str(stage_script), str(prep_cfg)],
                cwd=case_dir,
                log_path=case_dir / "prepare.log",
                timeout_s=1500.0,
                sandbox_uid=sandbox_uid,
                check=True,
            )

            baseline_check = json.loads(
                (case_dir / "prepare-baseline.json").read_text(encoding="utf-8")
            )
            meta = {
                "benchmark": self.family,
                "case_id": case_id,
                "image": image_name,
                "image_digest": desc["digest"],
                "base_commit": task["base_commit"],
                "case_dir": str(case_dir),
                "rootfs": str(bundle_dir / "rootfs"),
                "uid": sandbox_uid,
                "sandbox_uid": sandbox_uid,
                "baseline_control": baseline_check,
            }
            atomic_write_json(workdir / "prepare-meta.json", meta)
            return meta
        except BaseException:
            try:
                self.cleanup(case_id, workdir)
            except Exception:
                pass
            raise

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
        case_dir = workdir / "swe" / case_id
        rootfs = case_dir / case_id / "rootfs"
        if not (workdir / "prepare-meta.json").is_file() or not rootfs.is_dir():
            raise RuntimeError(f"SWE workdir is not prepared (missing rootfs): {workdir}")

        sandbox_uid = _resolve_swe_sandbox_uid(workdir)
        task = _load_swe_task(case_id)
        gateway_base = _normalize_gateway_base(gateway_url)
        job_timeout_s = max(5, int(math.ceil(timeout_s)) + 30)

        stage_script = case_dir / "_swe_stage.py"
        if not stage_script.is_file():
            stage_script.write_text(_SWE_STAGE_SCRIPT, encoding="utf-8")
        online_cfg = case_dir / "_online_config.json"
        atomic_write_json(
            online_cfg,
            {
                "stage": "online",
                "case_dir": str(case_dir),
                "workdir": str(workdir),
                "case_id": case_id,
                "uid": sandbox_uid,
                "model": get_active_model_id(),
                "mini_swe_src": str(MINI_SWE_SRC),
                "task": task,
                "gateway_base": gateway_base,
                "run_task_id": run_task_id,
                "timeout_s": timeout_s,
                "job_timeout_s": job_timeout_s,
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
        log_path = case_dir / "online.log"

        env = {
            **os.environ,
            "NO_PROXY": "127.0.0.1,localhost,::1",
            "no_proxy": "127.0.0.1,localhost,::1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

        rc, timed_out = _run_swe_stage(
            [str(SWE_PYTHON), "-u", str(stage_script), str(online_cfg)],
            cwd=case_dir,
            log_path=log_path,
            timeout_s=timeout_s,
            sandbox_uid=sandbox_uid,
            env=env,
            check=False,
        )
        if timed_out:
            status = "timeout"
            error_msg = f"SWE online runner timed out after {timeout_s}s"
        elif rc != 0:
            status = "error"
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            error_msg = f"SWE online runner exited with code {rc}: {tail.strip()}"

        online_end_ns = time.monotonic_ns()
        trace_path = case_dir / "_online_trace.json"
        requests_spans: list[RequestSpan] = []
        tool_spans: list[ToolSpan] = []
        stage_spans: list[StageSpan] = []
        exit_status: str | None = None

        if trace_path.is_file():
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            exit_status = trace.get("exit_status")
            if exit_status == "JobTimeoutError":
                status = "timeout"
                if not error_msg:
                    error_msg = f"SWE agent hit JobTimeoutError (timeout_s={timeout_s}s)"
            elif trace.get("error") and status == "completed":
                status = "error"
                error_msg = str(trace["error"])
            for r in trace.get("requests") or []:
                requests_spans.append(
                    RequestSpan(
                        request_id=str(r["request_id"]),
                        role=str(r.get("role") or "agent"),
                        turn=int(r["turn"]),
                        start_ns=int(r["start_ns"]),
                        end_ns=int(r["end_ns"]),
                        input_tokens=int(r.get("input_tokens") or 0),
                        output_tokens=int(r.get("output_tokens") or 0),
                        first_token_ns=(
                            int(r["first_token_ns"]) if r.get("first_token_ns") is not None else None
                        ),
                        server_metrics=dict(r.get("server_metrics") or {}),
                        status=str(r.get("status") or "completed"),
                    )
                )
            for t in trace.get("tools") or []:
                tool_spans.append(
                    ToolSpan(
                        name=str(t.get("name") or "bash"),
                        role=str(t.get("role") or "agent"),
                        start_ns=int(t["start_ns"]),
                        end_ns=int(t["end_ns"]) if t.get("end_ns") is not None else None,
                        blocking=bool(t.get("blocking", True)),
                        status=str(t.get("status") or "ok"),
                        dispatched=bool(t.get("dispatched", True)),
                        metadata=dict(t.get("metadata") or {}),
                    )
                )
            for s in trace.get("events") or []:
                stage_spans.append(
                    StageSpan(
                        label=str(s["label"]),
                        category=str(s["category"]),
                        start_ns=int(s["start_ns"]),
                        end_ns=int(s["end_ns"]),
                    )
                )
            raw_agent_start = int(trace.get("agent_start_ns") or online_start_ns)
            raw_agent_end = int(trace.get("agent_end_ns") or raw_agent_start)
        else:
            (
                requests_spans,
                tool_spans,
                stage_spans,
                raw_agent_start,
                raw_agent_end,
                exit_status,
            ) = _salvage_swe_events(
                _read_jsonl(case_dir / "events.jsonl"),
                run_task_id=run_task_id,
                online_start_ns=online_start_ns,
                online_end_ns=online_end_ns,
            )
            if exit_status == "JobTimeoutError":
                status = "timeout"
                if not error_msg:
                    error_msg = f"SWE agent hit JobTimeoutError (timeout_s={timeout_s}s)"

        agent_start_ns = max(online_start_ns, min(raw_agent_start, online_end_ns))
        agent_end_ns = max(agent_start_ns, min(raw_agent_end, online_end_ns))

        for sp in requests_spans:
            sp.start_ns = max(online_start_ns, sp.start_ns)
            sp.end_ns = min(online_end_ns, max(sp.start_ns, sp.end_ns))
            if sp.first_token_ns is not None:
                sp.first_token_ns = max(sp.start_ns, min(sp.first_token_ns, sp.end_ns))
        for tsp in tool_spans:
            tsp.start_ns = max(online_start_ns, tsp.start_ns)
            if tsp.end_ns is not None:
                tsp.end_ns = min(online_end_ns, max(tsp.start_ns, tsp.end_ns))
        for esp in stage_spans:
            esp.start_ns = max(online_start_ns, esp.start_ns)
            esp.end_ns = min(online_end_ns, max(esp.start_ns, esp.end_ns))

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
            events=stage_spans,
            tools_complete=all(t.end_ns is not None for t in tool_spans),
            error=error_msg,
            metadata={
                "agent_exit": exit_status,
                "prediction_patch": str(workdir / "prediction.patch"),
                "sandbox_uid": sandbox_uid,
            },
        )
        atomic_write_json(workdir / "online-result.json", online_res.to_dict())
        return online_res

    def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
        workdir = Path(workdir).resolve()
        case_dir = workdir / "swe" / case_id
        rootfs = case_dir / case_id / "rootfs"
        grade_start_ns = time.monotonic_ns()
        sandbox_uid = _resolve_swe_sandbox_uid(workdir)

        online_path = workdir / "online-result.json"
        online_data = (
            json.loads(online_path.read_text(encoding="utf-8")) if online_path.is_file() else {}
        )
        patch_path = workdir / "prediction.patch"
        if not patch_path.is_file() and (case_dir / "prediction.patch").is_file():
            patch_path = case_dir / "prediction.patch"

        grade_status = "error"
        score: float | None = None
        passed = False
        err: str | None = None
        details: dict[str, Any] = {}

        try:
            if not patch_path.is_file() or not rootfs.is_dir():
                grade_status = "ungraded"
                score = None
                passed = False
                err = online_data.get("error") or "Missing SWE prediction.patch or prepared rootfs"
                details = {"online_status": online_data.get("status")}
            else:
                task = _load_swe_task(case_id)
                stage_script = case_dir / "_swe_stage.py"
                if not stage_script.is_file():
                    stage_script.write_text(_SWE_STAGE_SCRIPT, encoding="utf-8")
                grade_cfg = case_dir / "_grade_config.json"
                atomic_write_json(
                    grade_cfg,
                    {
                        "stage": "grade",
                        "case_dir": str(case_dir),
                        "workdir": str(workdir),
                        "case_id": case_id,
                        "uid": sandbox_uid,
                        "model": get_active_model_id(),
                        "mini_swe_src": str(MINI_SWE_SRC),
                        "task": task,
                        "patch_path": str(patch_path),
                    },
                )
                _run_swe_stage(
                    [str(SWE_PYTHON), "-u", str(stage_script), str(grade_cfg)],
                    cwd=case_dir,
                    log_path=case_dir / "grade.log",
                    timeout_s=1500.0,
                    sandbox_uid=sandbox_uid,
                    check=True,
                )
                report = json.loads((case_dir / "grade-report.json").read_text(encoding="utf-8"))
                resolved = bool(report.get("resolved", False))
                grade_status = "graded"
                score = 1.0 if resolved else 0.0
                passed = resolved
                details = {"resolved": resolved, "report": report}
        except Exception as exc:
            grade_status = "error"
            score = None
            passed = False
            err = f"{type(exc).__name__}: {exc}"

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
        workdir = Path(workdir).resolve()
        sandbox_uid = _resolve_swe_sandbox_uid(workdir)
        _kill_processes_by_uid({sandbox_uid})
        shutil.rmtree(Path(f"/dev/shm/swe_shm_{os.getuid()}_{sandbox_uid}"), ignore_errors=True)
        rootfs = workdir / "swe" / case_id / case_id / "rootfs"
        removed = False
        if rootfs.is_symlink():
            raise RuntimeError(f"Refusing to remove symlinked SWE rootfs: {rootfs}")
        if rootfs.exists():
            if not rootfs.resolve().is_relative_to(workdir):
                raise RuntimeError(f"Refusing to remove SWE rootfs outside workdir: {rootfs}")
            shutil.rmtree(rootfs)
            removed = True
        return {"cleaned": not rootfs.exists(), "removed": removed, "family": self.family}
