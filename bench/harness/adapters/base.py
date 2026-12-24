"""Pluggable Layer 3 Inference Engine Adapter abstractions and vLLM 0.34.0 reference adapter."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Mapping
from urllib.request import ProxyHandler, Request, build_opener

logger = logging.getLogger(__name__)

from bench.contracts import (
    CONDA_ENV_DIR,
    THUNDER_DIR,
    VLLM_BIN,
)

if TYPE_CHECKING:
    from bench.harness.engine_manager import EngineManager

REPO_ROOT = Path(__file__).resolve().parents[3]
NO_PROXY_OPENER = build_opener(ProxyHandler({}))

PROM_COUNTERS: set[str] = {
    "num_requests_running",
    "num_requests_waiting",
    "kv_cache_usage_perc",
    "prefix_cache_hits_total",
    "prefix_cache_queries_total",
    "num_preemptions_total",
    "prompt_tokens_total",
    "generation_tokens_total",
    "request_success_total",
}

EXTENSIBLE_KV_RE = re.compile(
    r"Memory after warmup:\s*([0-9.]+)\s*GiB free,\s*([0-9.]+)\s*GiB committed to the KV cache,"
    r"\s*([0-9.]+)\s*GiB kept for transient activations.*?;"
    r"\s*(\d+)\s+KV cache blocks\s*\(([0-9.]+)\s*GiB\)\s*fit within the requested\s*([0-9.]+)\s*GiB\."
    r"(?:\s*Torch may reserve up to\s*([0-9.]+)\s*GiB\.)?",
    re.DOTALL,
)
EXTENSIBLE_KV_SHORT_RE = re.compile(
    r"Memory after warmup:.*?;\s*(\d+)\s+KV cache blocks\s*\(([0-9.]+)\s*GiB\)"
    r"\s*fit within the requested\s*([0-9.]+)\s*GiB",
    re.DOTALL,
)
MANUAL_KV_GIB_RE = re.compile(
    r"Initial free memory\s+([0-9.]+)\s*GiB,\s*reserved\s+([0-9.]+)\s*GiB memory for\s+"
    r"KV Cache as specified by kv_cache_memory_bytes"
)
STATIC_KV_GIB_RE = re.compile(r"Available KV cache memory:\s*([0-9.]+)\s*GiB")
KV_TOKENS_RE = re.compile(
    r"\bKV cache size:\s*([0-9,]+)\s*tokens"
    r"(?:,\s*Maximum concurrency for\s*([0-9,]+)\s*tokens per request:\s*([0-9.]+)x)?"
)


def parse_vllm_kv_capacity(vllm_log_text: str) -> dict[str, Any]:
    """Extract KV cache capacity (GiB, blocks, tokens, mode) from vLLM 0.34.0+ startup logs."""
    mode: str | None = None
    kv_gib: float | None = None
    kv_blocks: int | None = None
    requested_gib: float | None = None
    torch_limit_gib: float | None = None
    transient_reserved_gib: float | None = None

    ext_matches = list(EXTENSIBLE_KV_RE.finditer(vllm_log_text))
    if ext_matches:
        m = ext_matches[-1]
        mode = "extensible"
        transient_reserved_gib = float(m.group(3))
        kv_blocks = int(m.group(4))
        kv_gib = float(m.group(5))
        requested_gib = float(m.group(6))
        if m.group(7) is not None:
            torch_limit_gib = float(m.group(7))
    else:
        short_matches = list(EXTENSIBLE_KV_SHORT_RE.finditer(vllm_log_text))
        if short_matches:
            m_s = short_matches[-1]
            mode = "extensible"
            kv_blocks = int(m_s.group(1))
            kv_gib = float(m_s.group(2))
            requested_gib = float(m_s.group(3))
        else:
            man_matches = list(MANUAL_KV_GIB_RE.finditer(vllm_log_text))
            if man_matches:
                mode = "manual"
                kv_gib = float(man_matches[-1].group(2))
            else:
                stat_matches = list(STATIC_KV_GIB_RE.finditer(vllm_log_text))
                if stat_matches:
                    mode = "static"
                    kv_gib = float(stat_matches[-1].group(1))

    kv_tokens: int | None = None
    max_concurrency: float | None = None
    tok_matches = list(KV_TOKENS_RE.finditer(vllm_log_text))
    if tok_matches:
        mt = tok_matches[-1]
        kv_tokens = int(mt.group(1).replace(",", ""))
        if mt.group(3) is not None:
            max_concurrency = float(mt.group(3))

    return {
        "kv_cache_mode": mode,
        "kv_cache_gib": kv_gib,
        "kv_cache_tokens": kv_tokens,
        "kv_cache_blocks": kv_blocks,
        "kv_cache_max_concurrency": max_concurrency,
        "requested_memory_gib": requested_gib,
        "transient_reserved_gib": transient_reserved_gib,
        "torch_memory_limit_gib": torch_limit_gib,
    }


_PROM_SAMPLE_RE = re.compile(
    r'^([a-zA-Z_:][a-zA-Z0-9_:]*)'
    r'(?:\{((?:[^"\\}]|"(?:\\.|[^"\\])*")*)\})?'
    r'\s+([^\s]+)(?:\s+[^\s]+)?\s*$'
)


def default_omp_num_threads() -> str:
    """Return explicit `OMP_NUM_THREADS` env or clamp default to `min(4, max(1, os.cpu_count() or 1))`."""
    existing = os.environ.get("OMP_NUM_THREADS", "").strip()
    if existing:
        return existing
    return str(min(4, max(1, os.cpu_count() or 1)))


def parse_prometheus_sample(line: str) -> tuple[str, str, float] | None:
    """Parse one Prometheus text exposition sample line, ignoring any optional trailing timestamp."""
    if not line or line[0] == "#":
        return None
    m = _PROM_SAMPLE_RE.match(line)
    if not m:
        return None
    try:
        val = float(m.group(3))
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return m.group(1), (m.group(2) or ""), val


def values_from_vllm_metrics(body: str) -> dict[str, float]:
    """Extract vLLM Prometheus counters & gauges matching `task-waveform` conventions."""
    values: dict[str, float] = {}
    for line in body.splitlines():
        if not line.startswith("vllm:"):
            continue
        parsed = parse_prometheus_sample(line)
        if parsed is None:
            continue
        full_name, labels, val = parsed
        name = full_name[5:]
        if name == "prompt_tokens_by_source_total":
            match = re.search(r'source="([^"]+)"', labels)
            if not match:
                continue
            name = f"prompt_tokens_{match.group(1)}_total"
        elif name not in PROM_COUNTERS:
            continue
        values[name] = values.get(name, 0.0) + val
    return values


def compute_prometheus_deltas(
    init_vals: Mapping[str, float],
    final_vals: Mapping[str, float],
) -> dict[str, float]:
    """Compute `final - init` deltas, handling lazy `*_total` counters and skipping counter resets."""
    deltas: dict[str, float] = {}
    for key, final_v in final_vals.items():
        if key in init_vals:
            init_v = init_vals[key]
            if key.endswith("_total") and final_v < init_v:
                logger.warning(
                    "Prometheus counter reset detected for %s (init=%s, final=%s); skipping negative delta",
                    key,
                    init_v,
                    final_v,
                )
                continue
            deltas[key] = final_v - init_v
        elif key.endswith("_total"):
            deltas[key] = final_v
    return deltas


def _http_post_empty(url: str, timeout: float = 20.0) -> tuple[int, str]:
    req = Request(url, data=b"", headers={"Content-Type": "application/json"}, method="POST")
    with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


@dataclass
class EngineCapabilities:
    engine_name: str
    emit_gateway_http_trace: bool = False
    has_worker_steps: bool = True
    has_exact_prom_counters: bool = True
    has_prometheus_endpoint: bool = True
    strict_prometheus_startup: bool = True
    has_preemption_counter: bool = True
    has_worker_preemption_events: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


REPLAY_PROPAGATED_ENV_VARS: tuple[str, ...] = (
    "MOE_PROBE_MODE",
    "MOE_TRACE_DIR",
    "MOE_MAX_ROWS",
    "MOE_PROMPT_REPLAY_MODE",
)


class BaseEngineAdapter(ABC):
    """Abstract lifecycle, launch command, KV parser, and telemetry adapter for an engine."""

    name: str
    capabilities: EngineCapabilities

    @staticmethod
    def propagate_replay_env(
        env: dict[str, str],
        source_env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Ensure replay probe/prompt environment variables from `source_env` are propagated into `env`."""
        src = os.environ if source_env is None else source_env
        for key in REPLAY_PROPAGATED_ENV_VARS:
            if key in src and key not in env:
                env[key] = src[key]
        return env

    @abstractmethod
    def build_launch_cmd_and_env(
        self,
        mgr: EngineManager,
        http_trace: Path,
        batch_trace: Path,
    ) -> tuple[list[str], dict[str, str]]:
        """Construct subprocess `cmd` and `env` for launching the engine server."""

    def parse_kv_capacity(self, log_text: str, max_model_len: int = 65536) -> dict[str, Any]:
        return {
            "kv_cache_mode": "engine_managed",
            "kv_cache_gib": None,
            "kv_cache_tokens": None,
            "kv_cache_blocks": None,
            "kv_cache_max_concurrency": None,
            "requested_memory_gib": None,
            "transient_reserved_gib": None,
            "torch_memory_limit_gib": None,
        }

    def parse_metrics(self, body: str) -> dict[str, float]:
        return {}

    def reset_prefix_cache(self, engine_url: str, timeout_s: float = 20.0) -> tuple[int, str]:
        return 200, '{"ok": true, "note": "noop_reset"}'


def _resolve_vllm_launch_prefix(profile: Any) -> tuple[list[str], Path]:
    """Resolve the vLLM CLI launch prefix and its bin dir (supports isolated overlay envs like `vllm-qwen4`)."""
    env_name = getattr(profile, "vllm_env_name", None)
    if not env_name:
        return [str(VLLM_BIN)], VLLM_BIN.resolve().parent

    override_bin = os.environ.get("BENCH_VLLM_QWEN4_BIN", "").strip()
    if override_bin:
        ov_p = Path(override_bin)
        ov_py = ov_p.parent / "python"
        if ov_py.is_file():
            return [str(ov_py), str(ov_p)], ov_p.parent
        return [str(ov_p)], ov_p.parent

    envs_root = Path(os.environ.get("BENCH_ENVS_ROOT", str(CONDA_ENV_DIR.parent)))
    env_dir = envs_root / str(env_name)
    vllm_bin = env_dir / "bin" / "vllm"
    vllm_py = env_dir / "bin" / "python"
    if not vllm_bin.is_file() or not vllm_py.is_file():
        raise FileNotFoundError(
            f"Model arch_family={getattr(profile, 'arch_family', '?')!r} requires isolated vLLM env "
            f"'{env_name}' at {env_dir}, which is not mounted. "
            f"Run: bash /XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/packages/mount_multi_engine.sh {env_name}"
        )
    # Launch via the overlay venv python explicitly so relocated shebangs never break.
    return [str(vllm_py), str(vllm_bin)], (env_dir / "bin")


def _gpu_is_ampere_or_older(gpu_info: dict[str, Any] | None) -> bool:
    """Return True for SM < 8.9 GPUs (e.g., A800/A100/V100) that lack hardware FP8 E4M3 support."""
    if not isinstance(gpu_info, dict):
        return False
    name = str(gpu_info.get("gpu_name") or gpu_info.get("name") or "").lower()
    if not name:
        return False
    if any(tok in name for tok in ("h100", "h200", "h800", "b100", "b200", "b300", "gb200", "gb300", "l40", "l4 ", "4090", "5090", "rtx pro 6000")):
        return False
    return any(tok in name for tok in ("a800", "a100", "a6000", "a40", "a30", "a10", "3090", "3080", "v100", "t4"))


def _is_network_checkpoint_path(model_path: Path) -> bool:
    s = str(model_path)
    return s.startswith(("/XYAIFS", "/XYFS", "/HOME", "/lustre", "/nfs"))


class VllmEngineAdapter(BaseEngineAdapter):
    """Reference adapter for vLLM 0.34.0 (100% identical to original EngineManager behavior)."""

    name = "vllm"

    def __init__(self) -> None:
        self.capabilities = EngineCapabilities(
            engine_name="vllm",
            emit_gateway_http_trace=False,
            has_worker_steps=True,
            has_exact_prom_counters=True,
            has_prometheus_endpoint=True,
            strict_prometheus_startup=True,
            has_preemption_counter=True,
            has_worker_preemption_events=True,
        )

    def build_launch_cmd_and_env(
        self,
        mgr: EngineManager,
        http_trace: Path,
        batch_trace: Path,
    ) -> tuple[list[str], dict[str, str]]:
        import bench.harness.engine_manager as em_mod

        waveform_dir = em_mod.WAVEFORM_LEGACY_DIR
        probe_mode = os.environ.get("MOE_PROBE_MODE", "off").strip()
        py_paths = [str(waveform_dir), str(REPO_ROOT)]
        if probe_mode in ("replay_non_moe", "replay_moe"):
            py_paths.insert(0, str(REPO_ROOT / "bench/probes/vllm_shim"))
        if os.environ.get("PYTHONPATH"):
            py_paths.append(os.environ["PYTHONPATH"])

        profile = mgr.model_profile
        vllm_launch_prefix, vllm_bin_path_dir = _resolve_vllm_launch_prefix(profile)
        vllm_bin_dir = str(vllm_bin_path_dir)
        conda_bin_dir = str(CONDA_ENV_DIR / "bin")
        cu13_home = CONDA_ENV_DIR / "lib/python3.11/site-packages/nvidia/cu13"
        path_parts = [str(cu13_home / "bin")] if (cu13_home / "bin").is_dir() else []
        path_parts.append(vllm_bin_dir)
        if conda_bin_dir != vllm_bin_dir:
            path_parts.append(conda_bin_dir)
        bin_prefix = ":".join(path_parts)
        xdg_cache = os.environ.get("BENCH_XDG_CACHE_HOME", str(THUNDER_DIR / ".cache"))
        cuda_home_env = (
            {
                "CUDA_HOME": str(cu13_home),
                "LD_LIBRARY_PATH": f"{cu13_home / 'lib'}:{os.environ.get('LD_LIBRARY_PATH', '')}",
            }
            if cu13_home.is_dir()
            else {}
        )
        from bench.model_profile import MODEL_PROFILE_ENV_VAR
        import json as _json

        assert mgr.gpu_info is not None
        env = dict(
            os.environ,
            **cuda_home_env,
            PATH=f"{bin_prefix}:{os.environ.get('PATH', '')}",
            CUDA_VISIBLE_DEVICES=mgr.cuda_visible_devices,
            BENCH_MODEL_PATH=str(mgr.model_path),
            BENCH_MAX_MODEL_LEN=str(mgr.max_model_len),
            BENCH_TP_SIZE=str(mgr.tp_size),
            **{MODEL_PROFILE_ENV_VAR: mgr.model_profile.to_json()},
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            OMP_NUM_THREADS=default_omp_num_threads(),
            OPENBLAS_NUM_THREADS="1",
            XDG_CACHE_HOME=xdg_cache,
            FLASHINFER_WORKSPACE_BASE=os.environ.get("FLASHINFER_WORKSPACE_BASE", f"{xdg_cache}/flashinfer"),
            AGENT_INITIAL_REQUESTS="0",
            AGENT_HTTP_TRACE=str(http_trace),
            AGENT_BATCH_TRACE=str(batch_trace),
            BENCH_VLLM_REPLAY_SHIM_ACTIVE="1" if probe_mode in ("replay_non_moe", "replay_moe") else "0",
            PYTHONPATH=":".join(py_paths),
            NO_PROXY="127.0.0.1,localhost,::1",
            no_proxy="127.0.0.1,localhost,::1",
        )
        self.propagate_replay_env(env)

        has_explicit_kv_mem = any(
            arg == "--kv-cache-memory"
            or arg.startswith("--kv-cache-memory=")
            or arg == "--kv-cache-memory-bytes"
            or arg.startswith("--kv-cache-memory-bytes=")
            or arg == "--gpu-memory-utilization"
            or arg.startswith("--gpu-memory-utilization=")
            for arg in mgr.extra_vllm_args
        )
        util_cli_args: list[str] = []
        if mgr.gpu_memory_utilization is not None and not has_explicit_kv_mem:
            gpu_util_arg = (
                f"{mgr.gpu_memory_utilization:.2f}".lstrip("0")
                if mgr.gpu_memory_utilization < 1
                else str(mgr.gpu_memory_utilization)
            )
            util_cli_args = ["--gpu-memory-utilization", gpu_util_arg]

        has_tp_arg = any(
            a in ("-tp", "--tensor-parallel-size") or a.startswith("--tensor-parallel-size=")
            for a in mgr.extra_vllm_args
        )
        has_engram_arg = any(
            a == "--engram-config" or a.startswith("--engram-config=")
            for a in mgr.extra_vllm_args
        )
        has_trust_remote_arg = any(a == "--trust-remote-code" for a in mgr.extra_vllm_args)
        has_indexer_dtype_arg = any(
            "indexer_kv_dtype" in a or "indexer-kv-dtype" in a for a in mgr.extra_vllm_args
        )
        has_load_strategy_arg = any(
            a == "--safetensors-load-strategy" or a.startswith("--safetensors-load-strategy=")
            for a in mgr.extra_vllm_args
        )

        tp_args = ["--tensor-parallel-size", str(mgr.tp_size)] if (mgr.tp_size > 1 and not has_tp_arg) else []
        eff_engram = mgr.engram_offload
        if eff_engram is None and profile.is_qwen4 and getattr(profile, "has_ple", False):
            eff_engram = "cpu"
        engram_args = (
            ["--engram-config", _json.dumps({"cpu_offload": eff_engram == "cpu"}, separators=(",", ":"))]
            if (eff_engram in ("cpu", "hbm") and not has_engram_arg)
            else []
        )
        trust_remote_args = (
            ["--trust-remote-code"] if (profile.trust_remote_code and not has_trust_remote_arg) else []
        )
        indexer_dtype_args = (
            ["--attention-config.indexer_kv_dtype", str(profile.sm80_indexer_kv_dtype)]
            if (
                profile.sm80_indexer_kv_dtype
                and _gpu_is_ampere_or_older(mgr.gpu_info)
                and not has_indexer_dtype_arg
            )
            else []
        )
        load_strategy_args = (
            ["--safetensors-load-strategy", "eager"]
            if (
                profile.prefer_eager_safetensors_on_lustre
                and _is_network_checkpoint_path(mgr.model_path)
                and not has_load_strategy_arg
            )
            else []
        )
        lang_only_args = ["--language-model-only"] if profile.has_vision_tower else []
        reasoning_args = (
            ["--reasoning-parser", profile.vllm_reasoning_parser] if profile.vllm_reasoning_parser else []
        )
        tool_args = (
            ["--enable-auto-tool-choice", "--tool-call-parser", profile.vllm_tool_call_parser]
            if profile.vllm_tool_call_parser
            else []
        )

        cmd = [
            *vllm_launch_prefix,
            "serve",
            str(mgr.model_path),
            "--served-model-name",
            mgr.model_id,
            "--host",
            mgr.vllm_host,
            "--port",
            str(mgr.vllm_port),
            "--dtype",
            "bfloat16",
            *trust_remote_args,
            *lang_only_args,
            "--max-model-len",
            str(mgr.max_model_len),
            *tp_args,
            *engram_args,
            *indexer_dtype_args,
            *load_strategy_args,
            *util_cli_args,
            "--worker-cls",
            "serving_batch_worker.BatchTraceWorker",
            "--middleware",
            "serving_probe.ChatTiming",
            "--enable-force-include-usage",
            "--enable-prefix-caching",
            "--max-num-seqs",
            str(mgr.max_num_seqs),
            "--max-num-batched-tokens",
            str(mgr.max_num_batched_tokens),
            *reasoning_args,
            *tool_args,
            "--enable-per-request-metrics",
            *mgr.extra_vllm_args,
        ]
        return cmd, env

    def parse_kv_capacity(self, log_text: str, max_model_len: int = 65536) -> dict[str, Any]:
        return parse_vllm_kv_capacity(log_text)

    def parse_metrics(self, body: str) -> dict[str, float]:
        return values_from_vllm_metrics(body)

    def reset_prefix_cache(self, engine_url: str, timeout_s: float = 20.0) -> tuple[int, str]:
        return _http_post_empty(f"{engine_url.rstrip('/')}/reset_prefix_cache", timeout=timeout_s)


def get_engine_adapter(engine_name: str) -> BaseEngineAdapter:
    norm = engine_name.strip().lower()
    if norm == "vllm":
        return VllmEngineAdapter()
    if norm == "sglang":
        from bench.harness.adapters.sglang_adapter import SglangEngineAdapter

        return SglangEngineAdapter()
    if norm == "lmdeploy":
        from bench.harness.adapters.lmdeploy_adapter import LmdeployEngineAdapter

        return LmdeployEngineAdapter()
    if norm in ("trtllm", "tensorrt-llm", "tensorrt_llm"):
        from bench.harness.adapters.trtllm_adapter import TrtllmEngineAdapter

        return TrtllmEngineAdapter()
    raise ValueError(f"Unsupported engine {engine_name!r}; expected one of ('vllm', 'sglang', 'lmdeploy', 'trtllm')")
