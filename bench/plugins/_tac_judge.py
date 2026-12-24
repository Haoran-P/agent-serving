"""Local Qwen3.6-35B-A3B Judge Server Manager (Text + Multimodal Vision) for TAC Stage 3 Grading."""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any

from bench.contracts import (
    CONDA_ENV_DIR,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_PATH,
    THUNDER_DIR,
    VLLM_BIN,
)
from bench.harness.engine_manager import (
    _terminate_process_group,
    http_get_text,
    pick_free_port,
    query_gpus,
    select_idle_gpu,
    wait_for_idle_gpu,
)

DEFAULT_JUDGE_HOST = "127.0.0.1"
DEFAULT_JUDGE_PORT = 18220
DEFAULT_JUDGE_MODEL_ID = os.environ.get("TAC_JUDGE_LOCAL_MODEL_ID", "Qwen3.6-35B-A3B")
DEFAULT_JUDGE_MODEL_PATH = Path(
    os.environ.get(
        "TAC_JUDGE_LOCAL_MODEL_PATH",
        "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/models/Qwen3.6-35B-A3B",
    )
)
DEFAULT_JUDGE_LITELLM_MODEL = f"openai/{DEFAULT_JUDGE_MODEL_ID}"
DEFAULT_JUDGE_API_KEY = "EMPTY"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_DEEPSEEK_LITELLM_MODEL = "openai/deepseek-flash"
DEFAULT_DEEPSEEK_SECRETS_PATH = Path(__file__).resolve().parents[2] / ".secrets/deepseek_judge.json"


class TACJudgeServer:
    """Manages a dedicated offline vLLM judge server (`Qwen3.6-35B-A3B` with multimodal vision enabled)."""

    def __init__(
        self,
        *,
        gpu_index: int | None = None,
        model_path: Path = DEFAULT_JUDGE_MODEL_PATH,
        model_id: str = DEFAULT_JUDGE_MODEL_ID,
        host: str = DEFAULT_JUDGE_HOST,
        port: int | None = None,
        max_model_len: int = 16384,
        gpu_memory_utilization: float = 0.92,
        startup_timeout_s: float = 480.0,
        log_dir: Path | None = None,
    ) -> None:
        self.requested_gpu_index = gpu_index
        self.model_path = Path(model_path)
        self.model_id = model_id
        self.host = host
        self.requested_port = port
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.startup_timeout_s = startup_timeout_s
        self._owns_log_dir = log_dir is None
        self.log_dir = (
            Path(log_dir).resolve()
            if log_dir is not None
            else Path(tempfile.mkdtemp(prefix="tac-judge-vllm."))
        )
        self.gpu_info: dict[str, Any] | None = None
        self.port: int = 0
        self.proc: subprocess.Popen[Any] | None = None
        self._lock = threading.Lock()

    @property
    def base_url(self) -> str:
        if self.port <= 0:
            raise RuntimeError("TACJudgeServer has not been started")
        return f"http://{self.host}:{self.port}/v1"

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and self.port > 0

    def build_vllm_command(self, port: int) -> list[str]:
        """Construct the vLLM command WITHOUT `--language-model-only` so multimodal `image_url` works."""
        gpu_util_arg = (
            f"{self.gpu_memory_utilization:.2f}"
            if self.gpu_memory_utilization < 1.0
            else str(self.gpu_memory_utilization)
        )
        cmd = [
            str(VLLM_BIN),
            "serve",
            str(self.model_path),
            "--served-model-name",
            self.model_id,
            "--host",
            self.host,
            "--port",
            str(port),
            "--dtype",
            "bfloat16",
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            gpu_util_arg,
            "--max-num-seqs",
            "4",
            "--limit-mm-per-prompt",
            '{"image": 2, "video": 0}',
            "--generation-config",
            "vllm",
        ]
        # Defensive invariant: never pass --language-model-only so vision-judge tasks work!
        assert "--language-model-only" not in cmd
        return cmd

    def start(self) -> "TACJudgeServer":
        with self._lock:
            if self.is_running():
                return self
            self.log_dir.mkdir(parents=True, exist_ok=True)
            wait_idle = os.environ.get("BENCH_WAIT_FOR_IDLE_GPU", "").strip().lower() in {
                "1",
                "true",
                "yes",
            }
            if wait_idle:
                self.gpu_info = wait_for_idle_gpu(self.requested_gpu_index, max_used_mib=500)
            else:
                self.gpu_info = select_idle_gpu(self.requested_gpu_index, max_used_mib=500)
            self.port = pick_free_port(
                self.host,
                self.requested_port,
                DEFAULT_JUDGE_PORT,
                allow_fallback=True,
            )
            cmd = self.build_vllm_command(self.port)
            env = dict(
                os.environ,
                PATH=f"{CONDA_ENV_DIR / 'bin'}:{os.environ.get('PATH', '')}",
                CUDA_VISIBLE_DEVICES=str(self.gpu_info["gpu_uuid"]),
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                OMP_NUM_THREADS="8",
                OPENBLAS_NUM_THREADS="1",
                XDG_CACHE_HOME=os.environ.get("BENCH_XDG_CACHE_HOME", str(THUNDER_DIR / ".cache")),
                NO_PROXY="127.0.0.1,localhost,::1",
                no_proxy="127.0.0.1,localhost,::1",
            )
            log_path = self.log_dir / "judge-vllm.log"
            with log_path.open("w", encoding="utf-8") as log_f:
                self.proc = subprocess.Popen(
                    cmd,
                    cwd=self.log_dir,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

            deadline = time.monotonic() + self.startup_timeout_s
            try:
                while time.monotonic() < deadline:
                    if self.proc.poll() is not None:
                        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                        raise RuntimeError(
                            f"TACJudgeServer exited prematurely with code {self.proc.returncode}:\n{tail}"
                        )
                    try:
                        st_h, _ = http_get_text(f"http://{self.host}:{self.port}/health", timeout=2.0)
                        st_m, body_m = http_get_text(f"http://{self.host}:{self.port}/v1/models", timeout=2.0)
                        if st_h == 200 and st_m == 200:
                            models_data = json.loads(body_m).get("data", [])
                            if any(m.get("id") == self.model_id for m in models_data):
                                return self
                    except Exception:
                        pass
                    time.sleep(1.0)
                raise TimeoutError(
                    f"TACJudgeServer did not become healthy within {self.startup_timeout_s}s on {self.host}:{self.port}"
                )
            except BaseException:
                self._stop_unlocked()
                raise

    def _stop_unlocked(self) -> dict[str, Any]:
        proc = self.proc
        gpu_idx = int(self.gpu_info["gpu_index"]) if self.gpu_info and "gpu_index" in self.gpu_info else None
        self.proc = None
        if proc is not None:
            _terminate_process_group(proc, timeout_s=35.0)

        final_used_mib: int | None = None
        if gpu_idx is not None:
            release_deadline = time.monotonic() + 25.0
            while time.monotonic() < release_deadline:
                try:
                    gpus = query_gpus()
                    if gpu_idx in gpus:
                        final_used_mib = int(gpus[gpu_idx]["memory_used_mib"])
                        if final_used_mib <= 500:
                            break
                except Exception:
                    break
                time.sleep(0.5)

        if self._owns_log_dir and self.log_dir.exists():
            shutil.rmtree(self.log_dir, ignore_errors=True)
        self.port = 0
        self.gpu_info = None
        return {
            "stopped": True,
            "gpu_index": gpu_idx,
            "memory_used_mib": final_used_mib,
        }

    def stop(self) -> dict[str, Any]:
        with self._lock:
            return self._stop_unlocked()

    def __enter__(self) -> "TACJudgeServer":
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()


TACJudgeServerManager = TACJudgeServer

_SINGLETON_LOCK = threading.Lock()
_SINGLETON_JUDGE: TACJudgeServer | None = None


def get_or_start_tac_judge_server() -> TACJudgeServer:
    """Return a live process-level singleton `TACJudgeServer`, starting it lazily on an idle GPU."""
    global _SINGLETON_JUDGE
    with _SINGLETON_LOCK:
        if _SINGLETON_JUDGE is not None and _SINGLETON_JUDGE.is_running():
            return _SINGLETON_JUDGE
        if _SINGLETON_JUDGE is not None:
            _SINGLETON_JUDGE.stop()
            _SINGLETON_JUDGE = None
        server = TACJudgeServer()
        server.start()
        _SINGLETON_JUDGE = server
        return server


def stop_tac_judge_server() -> dict[str, Any]:
    """Stop the process-level singleton `TACJudgeServer` if running and release GPU memory."""
    global _SINGLETON_JUDGE
    with _SINGLETON_LOCK:
        if _SINGLETON_JUDGE is None:
            return {"stopped": True, "was_running": False}
        srv = _SINGLETON_JUDGE
        _SINGLETON_JUDGE = None
        res = srv.stop()
        res["was_running"] = True
        return res


atexit.register(stop_tac_judge_server)


NSCC_PROXY_SCRIPT = Path("/app/bin/proxy.sh")
SYSTEM_CA_BUNDLE = Path("/etc/ssl/certs/ca-certificates.crt")


def build_verified_ssl_context():
    """Build a verified `ssl.SSLContext` falling back to system CA bundle when relocated Conda SSL paths are inaccessible."""
    import ssl

    vp = ssl.get_default_verify_paths()
    if vp.cafile or vp.capath:
        return ssl.create_default_context()
    if SYSTEM_CA_BUNDLE.is_file():
        return ssl.create_default_context(cafile=str(SYSTEM_CA_BUNDLE))
    return ssl.create_default_context()
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _detect_nscc_cluster_proxy(proxy_script: Path = NSCC_PROXY_SCRIPT) -> str | None:
    """Parse active `SL_PROXY_ADDR` from NSCC-GZ `/app/bin/proxy.sh` if present."""
    if not proxy_script.is_file():
        return None
    try:
        lines = proxy_script.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    addr = ""
    for raw_line in lines:
        s = raw_line.strip()
        if not s or s.startswith("#"):
            continue
        if "SL_PROXY_ADDR=" in s:
            rhs = s.split("SL_PROXY_ADDR=", 1)[1].strip().strip('"').strip("'")
            if rhs:
                addr = rhs
    if not addr:
        return None
    return addr if "://" in addr else f"http://{addr}"


def resolve_external_judge_proxy(base_url: str) -> str | None:
    """Return HTTP(S) proxy URL strictly for non-loopback external judge endpoints (never for local 127.0.0.1)."""
    from urllib.parse import urlsplit

    host = (urlsplit((base_url or "").strip()).hostname or "").strip().lower()
    if not host or host in _LOOPBACK_HOSTS or host.startswith(("127.", "192.168.", "10.")):
        return None

    explicit = (os.environ.get("BENCH_EXTERNAL_PROXY") or "").strip()
    if explicit:
        if explicit.lower() in {"none", "direct", "off", "0", "false"}:
            return None
        return explicit

    for env_key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            return val

    return _detect_nscc_cluster_proxy()


def _load_persisted_deepseek_judge_config(
    secrets_path: Path = DEFAULT_DEEPSEEK_SECRETS_PATH,
) -> dict[str, str] | None:
    """Load persisted DeepSeek judge config from `.secrets/deepseek_judge.json` if present."""
    if not secrets_path.is_file():
        return None
    try:
        raw = json.loads(secrets_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    api_key = str(raw.get("api_key") or "").strip()
    if not api_key:
        return None
    base_url = str(raw.get("base_url") or DEFAULT_DEEPSEEK_BASE_URL).strip().rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    model = str(raw.get("model") or DEFAULT_DEEPSEEK_LITELLM_MODEL).strip()
    return {"base_url": base_url, "model": model, "api_key": api_key}


def resolve_judge_config(needs_llm_judge: bool) -> dict[str, str]:
    """Resolve `(base_url, model, api_key)` for `judge_process.py`.

    Priority:
      1. Explicit `TAC_JUDGE_BASE_URL` in `os.environ` (highest override for tests/custom endpoints).
      2. If `needs_llm_judge` is False (deterministic grader or initializer hook), return inert URL (zero API/GPU calls).
      3. Persisted DeepSeek judge config at `.secrets/deepseek_judge.json` (unless `TAC_JUDGE_PROVIDER == 'local_qwen'`).
      4. Fallback: lazily start/reuse the local `TACJudgeServer` singleton.
    """
    env_url = (os.environ.get("TAC_JUDGE_BASE_URL") or "").strip()
    env_model = (os.environ.get("TAC_JUDGE_MODEL") or "").strip()
    env_key = (os.environ.get("TAC_JUDGE_API_KEY") or "").strip()

    if env_url:
        normalized = env_url.rstrip("/")
        if not normalized.endswith("/v1"):
            normalized = f"{normalized}/v1"
        return {
            "base_url": normalized,
            "model": env_model or DEFAULT_JUDGE_LITELLM_MODEL,
            "api_key": env_key or DEFAULT_JUDGE_API_KEY,
        }

    if not needs_llm_judge:
        # Deterministic check / initializer: never invoke an external or GPU LLM endpoint
        return {
            "base_url": "http://127.0.0.1:9/v1",
            "model": env_model or DEFAULT_JUDGE_LITELLM_MODEL,
            "api_key": DEFAULT_JUDGE_API_KEY,
        }

    provider_pref = (os.environ.get("TAC_JUDGE_PROVIDER") or "").strip().lower()
    if provider_pref != "local_qwen":
        persisted = _load_persisted_deepseek_judge_config()
        if persisted is not None:
            return {
                "base_url": persisted["base_url"],
                "model": env_model or persisted["model"],
                "api_key": env_key or persisted["api_key"],
            }

    srv = get_or_start_tac_judge_server()
    return {
        "base_url": srv.base_url,
        "model": env_model or DEFAULT_JUDGE_LITELLM_MODEL,
        "api_key": env_key or DEFAULT_JUDGE_API_KEY,
    }


__all__ = [
    "DEFAULT_JUDGE_API_KEY",
    "DEFAULT_JUDGE_HOST",
    "DEFAULT_JUDGE_LITELLM_MODEL",
    "DEFAULT_JUDGE_MODEL_ID",
    "DEFAULT_JUDGE_MODEL_PATH",
    "DEFAULT_JUDGE_PORT",
    "TACJudgeServer",
    "TACJudgeServerManager",
    "get_or_start_tac_judge_server",
    "build_verified_ssl_context",
    "resolve_external_judge_proxy",
    "resolve_judge_config",
    "stop_tac_judge_server",
]
