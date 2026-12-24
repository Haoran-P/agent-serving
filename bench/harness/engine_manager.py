"""Multi-Engine Layer 3 Server, Layer 2 Gateway, NVML & Prometheus Lifecycle Manager."""
from __future__ import annotations

import atexit
import json
import logging
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time
from typing import Any, Sequence
from urllib.request import ProxyHandler, Request, build_opener

from bench.contracts import (
    CONDA_ENV_DIR,
    DEFAULT_ENGINE,
    DEFAULT_GATEWAY_HOST,
    DEFAULT_GATEWAY_PORT,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_PATH,
    DEFAULT_VLLM_HOST,
    DEFAULT_VLLM_PORT,
    FILE_ENGINE_SAMPLES_JSONL,
    FILE_GPU_SAMPLES_JSONL,
    FILE_METRICS_FINAL_PROM,
    FILE_METRICS_INITIAL_PROM,
    FILE_RUN_DEVICE_JSON,
    FILE_VLLM_HTTP_JSONL,
    FILE_VLLM_WORKER_JSONL,
    GATEWAY_PYTHON,
    THUNDER_DIR,
    VLLM_BIN,
    WAVEFORM_LEGACY_DIR,
    atomic_write_json,
)
from bench.harness.adapters.base import (
    PROM_COUNTERS,
    BaseEngineAdapter,
    get_engine_adapter,
    parse_vllm_kv_capacity,
    values_from_vllm_metrics,
)
from bench.harness.lock_guard import verify_cluster_execution_lock
from bench.model_profile import MODEL_PROFILE_ENV_VAR, ModelProfile, resolve_model_profile

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[2]
NO_PROXY_OPENER = build_opener(ProxyHandler({}))
_ORIG_SAMPLE_GPU_PY = (WAVEFORM_LEGACY_DIR / "sample_gpu.py").resolve()
GATEWAY_REPLAY_ENV_VARS: tuple[str, ...] = (
    "BENCH_LIVE_TOOL_REPLAY",
    "BENCH_GATEWAY_REPLAY_MAP",
    "BENCH_GATEWAY_REPLAY_STATS_OUT",
)


def values_from_metrics(body: str, engine: str | None = None) -> dict[str, float]:
    """Backward-compatible wrapper for vLLM & multi-engine Prometheus metric extraction."""
    if engine is not None and str(engine).strip():
        norm = str(engine).strip().lower()
        if norm == "vllm":
            return values_from_vllm_metrics(body)
        return get_engine_adapter(norm).parse_metrics(body)
    if "sglang:" in body and "vllm:" not in body:
        try:
            return get_engine_adapter("sglang").parse_metrics(body)
        except Exception:
            pass
    if "lmdeploy:" in body and "vllm:" not in body:
        try:
            return get_engine_adapter("lmdeploy").parse_metrics(body)
        except Exception:
            pass
    return values_from_vllm_metrics(body)


def http_get_text(url: str, timeout: float = 5.0) -> tuple[int, str]:
    req = Request(url, method="GET")
    with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def query_gpus() -> dict[int, dict[str, Any]]:
    """Query physical GPUs via `nvidia-smi`."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    gpus: dict[int, dict[str, Any]] = {}
    for raw_line in out.strip().splitlines():
        if not raw_line.strip():
            continue
        idx, uuid, name, used, total, util = [part.strip() for part in raw_line.split(",")]
        gpu_idx = int(idx)
        gpus[gpu_idx] = {
            "gpu_index": gpu_idx,
            "gpu_uuid": uuid,
            "gpu_name": name,
            "memory_used_mib": int(float(used)),
            "memory_total_mib": int(float(total)),
            "utilization_pct": int(float(util)),
        }
    return gpus


def select_idle_gpu(gpu_index: int | None = None, max_used_mib: int = 500) -> dict[str, Any]:
    """Select an idle A800 GPU or validate a requested `gpu_index` has `memory.used <= max_used_mib`."""
    gpus = query_gpus()
    if not gpus:
        raise RuntimeError("No NVIDIA GPUs detected via nvidia-smi")
    if gpu_index is not None:
        info = gpus.get(gpu_index)
        if info is None:
            raise RuntimeError(f"Requested GPU index {gpu_index} not found; available: {sorted(gpus)}")
        if info["memory_used_mib"] > max_used_mib:
            raise RuntimeError(
                f"GPU {gpu_index} ({info['gpu_uuid']}) is not idle: "
                f"memory.used={info['memory_used_mib']} MiB > {max_used_mib} MiB"
            )
        return info

    candidates = [g for g in gpus.values() if g["memory_used_mib"] <= max_used_mib]
    if not candidates:
        summary = ", ".join(f"GPU{i}:{g['memory_used_mib']}MiB" for i, g in sorted(gpus.items()))
        raise RuntimeError(f"No idle GPU with memory.used <= {max_used_mib} MiB found ({summary})")
    candidates.sort(
        key=lambda g: (
            0 if "A800" in g["gpu_name"].upper() else 1,
            g["memory_used_mib"],
            g["utilization_pct"],
            g["gpu_index"],
        )
    )
    return candidates[0]


def parse_gpu_list(spec: str | Sequence[int] | None) -> list[int]:
    """Parse a comma-separated GPU spec string (e.g. '0,1,2,3') or int sequence into unique ints."""
    if spec is None:
        return []
    if isinstance(spec, str):
        parts = [tok.strip() for tok in spec.split(",") if tok.strip()]
        vals = [int(tok) for tok in parts]
    else:
        vals = [int(x) for x in spec]
    out: list[int] = []
    for g in vals:
        if g not in out:
            out.append(g)
    return out


def select_idle_gpus(
    gpu_indices: Sequence[int] | None = None,
    count: int = 1,
    max_used_mib: int = 500,
) -> list[dict[str, Any]]:
    """Select `count` idle GPUs (preserving exact single-GPU behavior when `count == 1`)."""
    eff_count = max(1, int(count))
    if eff_count == 1 and (gpu_indices is None or len(gpu_indices) <= 1):
        req_idx = int(gpu_indices[0]) if (gpu_indices and len(gpu_indices) == 1) else None
        return [select_idle_gpu(req_idx, max_used_mib=max_used_mib)]

    gpus = query_gpus()
    if not gpus:
        raise RuntimeError("No NVIDIA GPUs detected via nvidia-smi")

    if gpu_indices is not None and len(gpu_indices) > 0:
        req_list = [int(i) for i in gpu_indices]
        if len(set(req_list)) != len(req_list):
            raise RuntimeError(f"Duplicate GPU indices requested: {req_list}")
        if len(req_list) != eff_count:
            raise RuntimeError(
                f"Requested gpu_indices={req_list} (len={len(req_list)}) does not match tp_size={eff_count}"
            )
        selected: list[dict[str, Any]] = []
        for idx in req_list:
            info = gpus.get(idx)
            if info is None:
                raise RuntimeError(f"Requested GPU index {idx} not found; available: {sorted(gpus)}")
            if info["memory_used_mib"] > max_used_mib:
                raise RuntimeError(
                    f"GPU {idx} ({info['gpu_uuid']}) is not idle: "
                    f"memory.used={info['memory_used_mib']} MiB > {max_used_mib} MiB"
                )
            selected.append(info)
        return selected

    candidates = [g for g in gpus.values() if g["memory_used_mib"] <= max_used_mib]
    if len(candidates) < eff_count:
        summary = ", ".join(f"GPU{i}:{g['memory_used_mib']}MiB" for i, g in sorted(gpus.items()))
        raise RuntimeError(
            f"Need {eff_count} idle GPUs with memory.used <= {max_used_mib} MiB, "
            f"found only {len(candidates)} ({summary})"
        )
    candidates.sort(
        key=lambda g: (
            0 if ("H100" in g["gpu_name"].upper() or "A800" in g["gpu_name"].upper()) else 1,
            g["gpu_index"],
            g["memory_used_mib"],
            g["utilization_pct"],
        )
    )
    return sorted(candidates[:eff_count], key=lambda g: g["gpu_index"])


def wait_for_idle_gpu(gpu_index: int | None = None, max_used_mib: int = 500) -> dict[str, Any]:
    """Wait politely until an A800 GPU stays `<= max_used_mib` across two consecutive checks 5s apart."""
    logged = False
    while True:
        try:
            cand = select_idle_gpu(gpu_index, max_used_mib=max_used_mib)
            cand_idx = int(cand["gpu_index"])
            time.sleep(5.0)
            return select_idle_gpu(cand_idx, max_used_mib=max_used_mib)
        except RuntimeError as exc:
            if not logged:
                print(f"[EngineManager] Waiting politely for idle GPU (<= {max_used_mib} MiB): {exc}", flush=True)
                logged = True
            time.sleep(12.0)


def wait_for_idle_gpus(
    gpu_indices: Sequence[int] | None = None,
    count: int = 1,
    max_used_mib: int = 500,
) -> list[dict[str, Any]]:
    """Wait politely until `count` GPUs stay `<= max_used_mib` across two consecutive checks 5s apart."""
    eff_count = max(1, int(count))
    if eff_count == 1 and (gpu_indices is None or len(gpu_indices) <= 1):
        req_idx = int(gpu_indices[0]) if (gpu_indices and len(gpu_indices) == 1) else None
        return [wait_for_idle_gpu(req_idx, max_used_mib=max_used_mib)]
    logged = False
    while True:
        try:
            cands = select_idle_gpus(gpu_indices, count=eff_count, max_used_mib=max_used_mib)
            cand_ids = [int(c["gpu_index"]) for c in cands]
            time.sleep(5.0)
            return select_idle_gpus(cand_ids, count=eff_count, max_used_mib=max_used_mib)
        except RuntimeError as exc:
            if not logged:
                print(
                    f"[EngineManager] Waiting politely for {eff_count} idle GPUs (<= {max_used_mib} MiB): {exc}",
                    flush=True,
                )
                logged = True
            time.sleep(12.0)


def is_port_free(host: str, port: int) -> bool:
    if port <= 0 or port > 65535:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.3)
        if probe.connect_ex((host, port)) == 0:
            return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as bind_sock:
        bind_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            bind_sock.bind((host, port))
            return True
        except OSError:
            return False


def pick_free_port(
    host: str,
    preferred_port: int | None,
    default_port: int,
    *,
    exclude: set[int] | None = None,
    allow_fallback: bool = True,
) -> int:
    blocked = exclude or set()
    start_port = preferred_port if (preferred_port is not None and preferred_port > 0) else default_port
    if start_port not in blocked and is_port_free(host, start_port):
        return start_port
    if preferred_port is not None and preferred_port > 0 and not allow_fallback:
        raise RuntimeError(f"Port {host}:{preferred_port} is already in use")
    for candidate in range(default_port, default_port + 200):
        if candidate not in blocked and is_port_free(host, candidate):
            return candidate
    held_sockets: list[socket.socket] = []
    try:
        for _ in range(max(16, len(blocked) + 16)):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, 0))
            port = int(sock.getsockname()[1])
            if port not in blocked:
                sock.close()
                return port
            held_sockets.append(sock)
        raise RuntimeError(f"Unable to allocate free ephemeral port on {host} excluding {sorted(blocked)}")
    finally:
        for held in held_sockets:
            try:
                held.close()
            except OSError:
                pass


def _pgid_alive(pgid: int) -> bool:
    if pgid <= 0:
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_process_group(proc: subprocess.Popen[Any] | None, timeout_s: float = 30.0) -> None:
    if proc is None:
        return
    pid = proc.pid
    own_pgrp = os.getpgrp()
    try:
        pgid = os.getpgid(pid)
    except OSError:
        pgid = pid
    use_pgid = pgid > 0 and pgid != own_pgrp

    if proc.poll() is not None and (not use_pgid or not _pgid_alive(pgid)):
        return

    if use_pgid:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except OSError:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
    elif proc.poll() is None:
        try:
            proc.terminate()
        except OSError:
            pass

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        leader_done = proc.poll() is not None
        group_alive = _pgid_alive(pgid) if use_pgid else (not leader_done)
        if leader_done and not group_alive:
            return
        time.sleep(0.05)

    if use_pgid and _pgid_alive(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass

    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass

    if use_pgid and _pgid_alive(pgid):
        kill_deadline = time.monotonic() + 5.0
        while time.monotonic() < kill_deadline and _pgid_alive(pgid):
            time.sleep(0.05)


class EngineManager:
    """Manages Layer 3 Engine (`vllm`/`sglang`/`lmdeploy`/`trtllm`), Layer 2 Gateway, NVML & `/metrics`."""

    def __init__(
        self,
        run_dir: Path,
        *,
        engine: str | None = None,
        gpu_index: int | None = None,
        gpu_indices: Sequence[int] | None = None,
        tp_size: int | None = None,
        engram_offload: str | None = None,
        model_path: Path = DEFAULT_MODEL_PATH,
        model_id: str = DEFAULT_MODEL_ID,
        gateway_host: str = DEFAULT_GATEWAY_HOST,
        gateway_port: int | None = DEFAULT_GATEWAY_PORT,
        vllm_host: str = DEFAULT_VLLM_HOST,
        vllm_port: int | None = DEFAULT_VLLM_PORT,
        policy_spec: str = "noop",
        max_model_len: int = DEFAULT_MAX_MODEL_LEN,
        gpu_memory_utilization: float | None = None,
        max_num_seqs: int = 48,
        max_num_batched_tokens: int = 8192,
        extra_vllm_args: list[str] | None = None,
        metrics_interval_s: float = 0.5,
        startup_timeout_s: float = 1200.0,
        allow_port_fallback: bool = True,
    ) -> None:
        resolved_engine = (engine or os.environ.get("BENCH_ENGINE") or DEFAULT_ENGINE).strip().lower()
        self.adapter: BaseEngineAdapter = get_engine_adapter(resolved_engine)
        self.engine: str = self.adapter.name

        self.run_dir = Path(run_dir).resolve()
        self.model_path = Path(model_path)
        self.model_id = model_id
        self.model_profile: ModelProfile = resolve_model_profile(self.model_path)
        self.model_profile.validate_engine(self.engine)

        req_gpus: list[int] | None = [int(i) for i in gpu_indices] if gpu_indices else None
        if req_gpus is None and gpu_index is not None:
            if tp_size is None or int(tp_size) <= 1:
                req_gpus = [int(gpu_index)]
        self.requested_gpu_indices: list[int] | None = req_gpus
        self.requested_gpu_index: int | None = req_gpus[0] if req_gpus else gpu_index
        if tp_size is not None:
            self.tp_size = max(1, int(tp_size))
        elif req_gpus is not None and len(req_gpus) > 1:
            self.tp_size = len(req_gpus)
        else:
            self.tp_size = max(1, int(self.model_profile.default_tp_size))
        self.engram_offload: str | None = (
            engram_offload if engram_offload is not None else self.model_profile.default_engram_offload
        )

        self.gateway_host = gateway_host
        self.requested_gateway_port = gateway_port
        self.vllm_host = vllm_host
        self.requested_vllm_port = vllm_port
        self.policy_spec = policy_spec
        self.max_model_len = int(max_model_len)
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.extra_vllm_args = list(extra_vllm_args or [])
        self.metrics_interval_s = metrics_interval_s
        eff_timeout = float(startup_timeout_s)
        if self.tp_size > 1 and eff_timeout == 1200.0:
            eff_timeout = 1800.0
        self.startup_timeout_s = eff_timeout
        self.allow_port_fallback = allow_port_fallback

        self.gpu_infos: list[dict[str, Any]] = []
        self.gpu_info: dict[str, Any] | None = None
        self.vllm_port: int = 0
        self.gateway_port: int = 0

        self.vllm_proc: subprocess.Popen[Any] | None = None
        self.gateway_proc: subprocess.Popen[Any] | None = None
        self.gpu_sampler_proc: subprocess.Popen[Any] | None = None

        self._metrics_stop = threading.Event()
        self._metrics_ready = threading.Event()
        self._metrics_thread: threading.Thread | None = None
        self.metrics_failures: list[str] = []
        self._samplers_stopped = False
        self._engine_ready = False
        self._stopped = False
        self._cleanup_result: dict[str, Any] | None = None
        self._stop_lock = threading.Lock()
        atexit.register(self.stop_all)

    @property
    def gpu_index(self) -> int | None:
        if self.gpu_info is not None and self.gpu_info.get("gpu_index") is not None:
            return int(self.gpu_info["gpu_index"])
        return self.requested_gpu_index

    @property
    def gpu_indices(self) -> list[int]:
        if self.gpu_infos:
            return [int(g["gpu_index"]) for g in self.gpu_infos]
        if self.gpu_info is not None and self.gpu_info.get("gpu_index") is not None:
            return [int(self.gpu_info["gpu_index"])]
        if self.requested_gpu_indices:
            return list(self.requested_gpu_indices)
        return [int(self.requested_gpu_index)] if self.requested_gpu_index is not None else []

    @property
    def cuda_visible_devices(self) -> str:
        if self.gpu_infos:
            return ",".join(str(g["gpu_uuid"]) for g in self.gpu_infos)
        assert self.gpu_info is not None
        return str(self.gpu_info["gpu_uuid"])

    @property
    def vllm_url(self) -> str:
        return f"http://{self.vllm_host}:{self.vllm_port}"

    @property
    def engine_url(self) -> str:
        return self.vllm_url

    @property
    def gateway_url(self) -> str:
        return f"http://{self.gateway_host}:{self.gateway_port}"

    def reset_prefix_cache(self, timeout_s: float = 20.0) -> tuple[int, str]:
        """Reset engine prefix/KV cache between Solo tasks via the active EngineAdapter."""
        return self.adapter.reset_prefix_cache(self.vllm_url, timeout_s=timeout_s)

    def start_engine(self) -> None:
        """Launch dedicated single-GPU Layer 3 engine via `self.adapter` (zero warmup requests!)."""
        verify_cluster_execution_lock()
        self._engine_ready = False
        self._stopped = False
        self._cleanup_result = None
        self.run_dir.mkdir(parents=True, exist_ok=True)
        http_trace = self.run_dir / FILE_VLLM_HTTP_JSONL
        batch_trace = self.run_dir / FILE_VLLM_WORKER_JSONL
        if http_trace.exists() or batch_trace.exists():
            raise FileExistsError(
                f"Refusing to start {self.engine} in non-clean run_dir containing trace files: {self.run_dir}"
            )

        if self.tp_size == 1 and (self.requested_gpu_indices is None or len(self.requested_gpu_indices) <= 1):
            req_single = self.requested_gpu_indices[0] if self.requested_gpu_indices else self.requested_gpu_index
            if os.environ.get("BENCH_WAIT_FOR_IDLE_GPU") == "1":
                self.gpu_info = wait_for_idle_gpu(req_single, max_used_mib=500)
            else:
                self.gpu_info = select_idle_gpu(req_single, max_used_mib=500)
            self.gpu_infos = [self.gpu_info]
        else:
            if os.environ.get("BENCH_WAIT_FOR_IDLE_GPU") == "1":
                self.gpu_infos = wait_for_idle_gpus(
                    self.requested_gpu_indices, count=self.tp_size, max_used_mib=500
                )
            else:
                self.gpu_infos = select_idle_gpus(
                    self.requested_gpu_indices, count=self.tp_size, max_used_mib=500
                )
            self.gpu_info = self.gpu_infos[0]
        self.vllm_port = pick_free_port(
            self.vllm_host,
            self.requested_vllm_port,
            DEFAULT_VLLM_PORT,
            allow_fallback=self.allow_port_fallback,
        )
        self.gateway_port = pick_free_port(
            self.gateway_host,
            self.requested_gateway_port,
            DEFAULT_GATEWAY_PORT,
            exclude={self.vllm_port} if self.gateway_host == self.vllm_host else set(),
            allow_fallback=self.allow_port_fallback,
        )

        init_lines = [
            f"{g['gpu_index']}, {g['gpu_uuid']}, {g['memory_used_mib']}\n"
            for g in (self.gpu_infos or [self.gpu_info])
        ]
        (self.run_dir / "gpu-initial.csv").write_text("".join(init_lines), encoding="utf-8")
        atomic_write_json(self.run_dir / "serving-policy.json", {"initial_gate": 0, "engine": self.engine})

        cmd, env = self.adapter.build_launch_cmd_and_env(self, http_trace, batch_trace)
        self.adapter.propagate_replay_env(env)

        vllm_log_path = self.run_dir / "vllm.log"
        with vllm_log_path.open("w", encoding="utf-8") as log_f:
            self.vllm_proc = subprocess.Popen(
                cmd,
                cwd=self.run_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        (self.run_dir / "serve.pid").write_text(f"{self.vllm_proc.pid}\n", encoding="utf-8")

        deadline = time.monotonic() + self.startup_timeout_s
        while True:
            if self.vllm_proc.poll() is not None:
                tail = vllm_log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                raise RuntimeError(
                    f"Engine {self.engine} exited prematurely with code {self.vllm_proc.returncode}:\n{tail}"
                )
            try:
                st_health, _ = http_get_text(f"{self.vllm_url}/health", timeout=2.5)
                st_models, models_body = http_get_text(f"{self.vllm_url}/v1/models", timeout=3.0)
                if st_health == 200 and st_models == 200:
                    data = json.loads(models_body).get("data", [])
                    if any(m.get("id") == self.model_id for m in data) or (self.engine != "vllm" and len(data) > 0):
                        self._engine_ready = True
                        break
            except Exception:
                pass
            if time.monotonic() >= deadline:
                tail = vllm_log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                _terminate_process_group(self.vllm_proc, timeout_s=30.0)
                raise TimeoutError(
                    f"Timed out after {self.startup_timeout_s}s waiting for {self.engine} at {self.vllm_url}:\n{tail}"
                )
            time.sleep(1.5)

    def start_vllm(self) -> None:
        """Backward-compatible alias for `start_engine()`."""
        self.start_engine()

    def build_gateway_env(self, extra_env: dict[str, str] | None = None) -> dict[str, str]:
        """Build Gateway subprocess environment, explicitly propagating live-tool replay env vars."""
        py_paths = [str(REPO_ROOT)]
        if os.environ.get("PYTHONPATH"):
            py_paths.append(os.environ["PYTHONPATH"])

        http_trace = self.run_dir / FILE_VLLM_HTTP_JSONL
        env = dict(
            os.environ,
            PATH=f"{CONDA_ENV_DIR / 'bin'}:{os.environ.get('PATH', '')}",
            PYTHONPATH=":".join(py_paths),
            BENCH_MODEL_ID=self.model_id,
            AGENT_HTTP_TRACE=str(http_trace),
            NO_PROXY="127.0.0.1,localhost,::1",
            no_proxy="127.0.0.1,localhost,::1",
        )
        probe_mode = os.environ.get("MOE_PROBE_MODE", "off").strip()
        if not (self.adapter.capabilities.emit_gateway_http_trace and probe_mode in ("record", "record_solo")):
            # Gateway only writes http_turns.jsonl during record/record_solo for non-vLLM adapters;
            # strip MOE_TRACE_DIR in replay/off modes so it relies solely on BENCH_GATEWAY_REPLAY_MAP.
            env.pop("MOE_TRACE_DIR", None)
        for key in GATEWAY_REPLAY_ENV_VARS:
            val = os.environ.get(key)
            if val is not None:
                env[key] = val
        if extra_env:
            for key, val in extra_env.items():
                if val is None:
                    env.pop(key, None)
                else:
                    env[key] = str(val)
        return env

    def start_gateway(self, extra_env: dict[str, str] | None = None) -> None:
        """Launch Layer 2 Middle Scheduling Gateway subprocess and wait until ready."""
        if self.vllm_port <= 0:
            raise RuntimeError("Layer 3 engine must be started or configured before starting Gateway")
        self._stopped = False
        self._cleanup_result = None
        excluded = {self.vllm_port} if self.gateway_host == self.vllm_host else set()
        if self.gateway_port <= 0:
            self.gateway_port = pick_free_port(
                self.gateway_host,
                self.requested_gateway_port,
                DEFAULT_GATEWAY_PORT,
                exclude=excluded,
                allow_fallback=self.allow_port_fallback,
            )
        elif self.gateway_port in excluded or not is_port_free(self.gateway_host, self.gateway_port):
            if self.allow_port_fallback:
                self.gateway_port = pick_free_port(
                    self.gateway_host,
                    self.requested_gateway_port,
                    DEFAULT_GATEWAY_PORT,
                    exclude=excluded,
                    allow_fallback=True,
                )
            else:
                raise RuntimeError(f"Gateway port {self.gateway_host}:{self.gateway_port} is already in use")

        env = self.build_gateway_env(extra_env=extra_env)
        cmd = [
            str(GATEWAY_PYTHON),
            "-m",
            "bench.gateway.cli",
            "serve",
            "--host",
            self.gateway_host,
            "--port",
            str(self.gateway_port),
            "--vllm-url",
            self.vllm_url,
            "--run-dir",
            str(self.run_dir),
            "--policy",
            self.policy_spec,
            "--engine-name",
            self.engine,
            "--model-path",
            str(self.model_path),
            "--max-model-len",
            str(self.max_model_len),
        ]
        if self.adapter.capabilities.emit_gateway_http_trace:
            cmd.append("--emit-engine-http-trace")

        gw_log_path = self.run_dir / "gateway.log"
        with gw_log_path.open("w", encoding="utf-8") as log_f:
            self.gateway_proc = subprocess.Popen(
                cmd,
                cwd=self.run_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        (self.run_dir / "gateway.pid").write_text(f"{self.gateway_proc.pid}\n", encoding="utf-8")

        deadline = time.monotonic() + 90.0
        while True:
            if self.gateway_proc.poll() is not None:
                tail = gw_log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                raise RuntimeError(
                    f"Gateway exited prematurely with code {self.gateway_proc.returncode}:\n{tail}"
                )
            try:
                st_gw, _ = http_get_text(f"{self.gateway_url}/gateway/health", timeout=2.0)
                st_models, models_body = http_get_text(f"{self.gateway_url}/v1/models", timeout=3.0)
                if st_gw == 200 and st_models == 200:
                    data = json.loads(models_body).get("data", [])
                    if any(m.get("id") == self.model_id for m in data) or (self.engine != "vllm" and len(data) > 0):
                        break
            except Exception:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for Gateway readiness at {self.gateway_url}")
            time.sleep(0.3)

    def start_samplers(self) -> None:
        """Write `run-device.json`, launch `sample_gpu.py`, and start 0.5s `/metrics` polling."""
        if self.gpu_info is None:
            raise RuntimeError("GPU info unavailable; call start_engine() first")

        vllm_log_path = self.run_dir / "vllm.log"
        log_txt = vllm_log_path.read_text(encoding="utf-8", errors="replace") if vllm_log_path.is_file() else ""
        kv_cap = self.adapter.parse_kv_capacity(log_txt, max_model_len=self.max_model_len)
        device_payload: dict[str, Any] = {
            "engine": self.engine,
            "capabilities": self.adapter.capabilities.to_dict(),
            "model": self.model_id,
            "max_model_len": self.max_model_len,
            "endpoint": f"{self.gateway_url}/v1",
            "vllm_endpoint": f"{self.vllm_url}/v1",
            "gpu_index": int(self.gpu_info["gpu_index"]),
            "gpu_uuid": str(self.gpu_info["gpu_uuid"]),
            "gpu_name": str(self.gpu_info["gpu_name"]),
            "tp_size": int(self.tp_size),
            "model_arch_family": self.model_profile.arch_family,
            "gpu_indices": [int(g["gpu_index"]) for g in (self.gpu_infos or [self.gpu_info])],
            "gpu_uuids": [str(g["gpu_uuid"]) for g in (self.gpu_infos or [self.gpu_info])],
            "gpu_names": [str(g["gpu_name"]) for g in (self.gpu_infos or [self.gpu_info])],
            "hostname": socket.gethostname(),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip(),
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "kv_cache_mode": kv_cap["kv_cache_mode"],
            "kv_cache_gib": kv_cap["kv_cache_gib"],
            "kv_cache_tokens": kv_cap["kv_cache_tokens"],
            "kv_cache_blocks": kv_cap["kv_cache_blocks"],
            "kv_cache_max_concurrency": kv_cap["kv_cache_max_concurrency"],
            "mamba_cache_gib": kv_cap.get("mamba_cache_gib"),
            "mamba_cache_slots": kv_cap.get("mamba_cache_slots"),
        }
        extra_prov_raw = os.environ.get("BENCH_EXTRA_PROVENANCE_JSON", "").strip()
        if extra_prov_raw:
            try:
                if extra_prov_raw.startswith(("{", "[")):
                    device_payload["extra_provenance"] = json.loads(extra_prov_raw)
                else:
                    prov_p = Path(extra_prov_raw)
                    if prov_p.is_file():
                        device_payload["extra_provenance"] = json.loads(prov_p.read_text(encoding="utf-8"))
                    else:
                        logger.warning("BENCH_EXTRA_PROVENANCE_JSON file not found: %s", prov_p)
                        device_payload["extra_provenance"] = {"path": str(prov_p), "error": "file_not_found"}
            except Exception as exc:
                logger.warning("Failed to parse BENCH_EXTRA_PROVENANCE_JSON: %s", exc)
                device_payload["extra_provenance"] = {"error": str(exc)}
        atomic_write_json(self.run_dir / FILE_RUN_DEVICE_JSON, device_payload)

        gpu_samples_path = self.run_dir / FILE_GPU_SAMPLES_JSONL
        gpu_sampler_log = self.run_dir / "gpu-sampler.log"
        with gpu_sampler_log.open("w", encoding="utf-8") as log_f:
            self.gpu_sampler_proc = subprocess.Popen(
                [
                    str(GATEWAY_PYTHON),
                    str(_ORIG_SAMPLE_GPU_PY),
                    "--gpu",
                    self.cuda_visible_devices,
                    "--interval",
                    str(self.metrics_interval_s),
                    "--pcie",
                    "--output",
                    str(gpu_samples_path),
                ],
                cwd=self.run_dir,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        for _ in range(150):
            if gpu_samples_path.is_file():
                text = gpu_samples_path.read_text(encoding="utf-8", errors="replace")
                if '"type":"sample"' in text or '"type": "sample"' in text:
                    break
            if self.gpu_sampler_proc.poll() is not None:
                err_tail = gpu_sampler_log.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"sample_gpu.py failed on startup:\n{err_tail}")
            time.sleep(0.1)
        else:
            raise TimeoutError("Timed out waiting for initial NVML sample in gpu-samples.jsonl")

        self._metrics_stop.clear()
        self._metrics_ready.clear()
        self.metrics_failures.clear()
        self._samplers_stopped = False

        strict_prom = self.adapter.capabilities.strict_prometheus_startup
        has_prom = self.adapter.capabilities.has_prometheus_endpoint

        def _poll_prometheus() -> None:
            samples_path = self.run_dir / FILE_ENGINE_SAMPLES_JSONL
            last_at_ns = 0
            with samples_path.open("w", encoding="utf-8", buffering=1) as stream:
                def _observe(snapshot_filename: str | None = None) -> None:
                    nonlocal last_at_ns
                    begin = time.monotonic_ns()
                    if has_prom:
                        try:
                            _, body = http_get_text(f"{self.vllm_url}/metrics", timeout=5.0)
                            vals = self.adapter.parse_metrics(body)
                        except Exception:
                            if strict_prom:
                                raise
                            body = ""
                            vals = {}
                    else:
                        body = ""
                        vals = {}
                    end = time.monotonic_ns()
                    if snapshot_filename is not None and body:
                        (self.run_dir / snapshot_filename).write_text(body, encoding="utf-8")
                    at_ns = max((begin + end) // 2, last_at_ns + 1)
                    last_at_ns = at_ns
                    record = {"at": at_ns, "values": vals}
                    stream.write(json.dumps(record, separators=(",", ":")) + "\n")

                try:
                    _observe(FILE_METRICS_INITIAL_PROM)
                    self._metrics_ready.set()
                    while not self._metrics_stop.wait(self.metrics_interval_s):
                        try:
                            _observe()
                        except Exception as exc:
                            at_ns = max(time.monotonic_ns(), last_at_ns + 1)
                            last_at_ns = at_ns
                            stream.write(
                                json.dumps({"at": at_ns, "error": str(exc)}, separators=(",", ":")) + "\n"
                            )
                    try:
                        _observe(FILE_METRICS_FINAL_PROM)
                    except Exception as exc:
                        msg = f"Failed to scrape {FILE_METRICS_FINAL_PROM}: {exc}"
                        logger.warning("[EngineManager] %s", msg)
                        self.metrics_failures.append(msg)
                        try:
                            (self.run_dir / f"{FILE_METRICS_FINAL_PROM}.error").write_text(
                                f"{msg}\n", encoding="utf-8"
                            )
                        except OSError:
                            pass
                except Exception as exc:
                    self.metrics_failures.append(str(exc))
                    self._metrics_ready.set()

        self._metrics_thread = threading.Thread(
            target=_poll_prometheus,
            name=f"{self.engine}-prom-sampler",
            daemon=True,
        )
        self._metrics_thread.start()
        if not self._metrics_ready.wait(timeout=15.0) or (strict_prom and self.metrics_failures):
            raise RuntimeError(f"Prometheus /metrics sampler failed to start: {self.metrics_failures}")

    def start_all(self) -> None:
        """Start Engine, Gateway, NVML sampler, and Prometheus sampler atomically."""
        try:
            self.start_engine()
            self.start_gateway()
            self.start_samplers()
        except Exception:
            self.stop_all()
            raise

    def stop_samplers(self) -> None:
        """Idempotently flush `metrics-final.prom` and stop Prometheus & NVML samplers."""
        if self._samplers_stopped:
            return
        self._samplers_stopped = True

        self._metrics_stop.set()
        if self._metrics_thread is not None and self._metrics_thread.is_alive():
            self._metrics_thread.join(timeout=15.0)

        if self.gpu_sampler_proc is not None:
            _terminate_process_group(self.gpu_sampler_proc, timeout_s=15.0)

    def _flush_active_replay_probe_if_needed(self) -> None:
        probe_mode = os.environ.get("MOE_PROBE_MODE", "off").strip()
        trace_dir_str = os.environ.get("MOE_TRACE_DIR", "").strip()
        if (
            probe_mode in ("replay_non_moe", "replay_moe")
            and trace_dir_str
            and getattr(self, "_engine_ready", False)
            and self.vllm_proc is not None
            and self.vllm_proc.poll() is None
        ):
            tdir = Path(trace_dir_str)
            if not tdir.is_dir():
                return
            done = tdir / f"WORKER_FLUSH_DONE_{probe_mode}"
            err_file = tdir / f"WORKER_FLUSH_ERROR_{probe_mode}"
            trig = tdir / f"FLUSH_NOW_{probe_mode}"
            if not done.is_file():
                trig.write_text(str(time.time_ns()), encoding="utf-8")
                deadline = time.monotonic() + 30.0
                while (
                    time.monotonic() < deadline
                    and not done.is_file()
                    and not err_file.is_file()
                    and self.vllm_proc.poll() is None
                ):
                    time.sleep(0.1)
                trig.unlink(missing_ok=True)

    def stop_all(self) -> dict[str, Any]:
        """Idempotently stop samplers, Gateway, and Engine, verifying GPU memory release."""
        with self._stop_lock:
            if self._stopped and self._cleanup_result is not None:
                return self._cleanup_result

            self._flush_active_replay_probe_if_needed()
            self.stop_samplers()
            _terminate_process_group(self.gateway_proc, timeout_s=15.0)
            _terminate_process_group(self.vllm_proc, timeout_s=90.0)

            vllm_port_closed = is_port_free(self.vllm_host, self.vllm_port) if self.vllm_port else True
            gw_port_closed = is_port_free(self.gateway_host, self.gateway_port) if self.gateway_port else True

            mem_after_mib: int | None = None
            per_gpu_after: dict[str, int] = {}
            gpu_idx = self.gpu_index
            gpu_uuid = str(self.gpu_info["gpu_uuid"]) if (self.gpu_info and self.gpu_info.get("gpu_uuid")) else None
            tracked_infos = list(self.gpu_infos) if self.gpu_infos else (
                [self.gpu_info] if self.gpu_info is not None else (
                    [{"gpu_index": gpu_idx, "gpu_uuid": gpu_uuid}] if gpu_idx is not None else []
                )
            )
            if tracked_infos:
                deadline = time.monotonic() + (20.0 if len(tracked_infos) > 1 else 10.0)
                while True:
                    try:
                        gpus = query_gpus()
                        cur_vals: dict[str, int] = {}
                        for ti in tracked_infos:
                            t_idx = ti.get("gpu_index")
                            t_uuid = ti.get("gpu_uuid")
                            ginfo = gpus.get(int(t_idx)) if t_idx is not None else None
                            if ginfo is None and t_uuid:
                                ginfo = next((g for g in gpus.values() if g.get("gpu_uuid") == t_uuid), None)
                            if ginfo is not None:
                                if t_idx == gpu_idx and gpu_uuid is None and ginfo.get("gpu_uuid"):
                                    gpu_uuid = str(ginfo["gpu_uuid"])
                                cur_vals[str(ginfo["gpu_index"])] = int(ginfo["memory_used_mib"])
                        if not cur_vals:
                            break
                        per_gpu_after = cur_vals
                        mem_after_mib = max(cur_vals.values())
                        if all(v <= 500 for v in cur_vals.values()) or time.monotonic() >= deadline:
                            break
                    except Exception:
                        break
                    time.sleep(0.5)

            self._cleanup_result = {
                "engine": self.engine,
                "vllm_pid": self.vllm_proc.pid if self.vllm_proc else None,
                "gateway_pid": self.gateway_proc.pid if self.gateway_proc else None,
                "vllm_port": self.vllm_port,
                "gateway_port": self.gateway_port,
                "vllm_port_closed": vllm_port_closed,
                "gateway_port_closed": gw_port_closed,
                "tp_size": int(self.tp_size),
                "gpu_index": gpu_idx,
                "gpu_uuid": gpu_uuid,
                "gpu_indices": [int(t["gpu_index"]) for t in tracked_infos if t.get("gpu_index") is not None],
                "gpu_memory_used_after_mib": mem_after_mib,
                "per_gpu_memory_used_after_mib": per_gpu_after,
                "metrics_failures": list(self.metrics_failures),
                "checked_wall_ns": time.time_ns(),
            }
            if self.run_dir.exists():
                try:
                    atomic_write_json(self.run_dir / "service-cleanup.json", self._cleanup_result)
                except OSError:
                    pass
            self._stopped = True
            return self._cleanup_result
