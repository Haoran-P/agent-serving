"""Layer 3 Inference Engine Adapter for TensorRT-LLM 1.4.0rc5 PyTorch Backend (`Qwen3.6-35B-A3B` @ 64K)."""
from __future__ import annotations

import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

from bench.contracts import CONDA_ENV_DIR, THUNDER_DIR
from bench.harness.adapters.base import (
    REPO_ROOT,
    BaseEngineAdapter,
    EngineCapabilities,
    _http_post_empty,
    default_omp_num_threads,
)

if TYPE_CHECKING:
    from bench.harness.engine_manager import EngineManager

TRTLLM_ENV_DIR = Path(
    os.environ.get(
        "TRTLLM_ENV_DIR",
        "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/envs/trtllm",
    )
)
TRTLLM_PYTHON = TRTLLM_ENV_DIR / "bin/python"
TRTLLM_SHIM_DIR = REPO_ROOT / "bench/probes/trtllm_shim"

_TRT_KV_GIB_RE = re.compile(r"KV cache manager v2 device quota set to\s*([0-9.]+)\s*GiB", re.IGNORECASE)
_TRT_KV_TOK_RE = re.compile(
    r"(?:kv[_\s-]*cache[^\n]*?(?:max[_\s-]*tokens|num[_\s-]*tokens|tokens[_\s-]*capacity)"
    r"|max[_\s-]*kv[_\s-]*cache[_\s-]*tokens"
    r"|maxTokensInPagedKvCache)\s*[=:]\s*([0-9,]+)",
    re.IGNORECASE,
)


def parse_trtllm_kv_capacity(log_text: str, max_model_len: int = 65536) -> dict[str, Any]:
    kv_gib: float | None = None
    kv_tokens: int | None = None

    m_gib = list(_TRT_KV_GIB_RE.finditer(log_text))
    if m_gib:
        kv_gib = round(float(m_gib[-1].group(1)), 2)

    m_tok = list(_TRT_KV_TOK_RE.finditer(log_text))
    if m_tok:
        kv_tokens = int(m_tok[-1].group(1).replace(",", ""))

    return {
        "kv_cache_mode": "mamba_hybrid_v2",
        "kv_cache_gib": kv_gib,
        "kv_cache_tokens": kv_tokens,
        "kv_cache_blocks": None,
        "kv_cache_max_concurrency": None,
        "requested_memory_gib": None,
        "transient_reserved_gib": None,
        "torch_memory_limit_gib": None,
    }


class TrtllmEngineAdapter(BaseEngineAdapter):
    """Adapter for TensorRT-LLM 1.4.0rc5 PyTorch backend with Live, `record_solo`, `replay_non_moe`, and `replay_moe`."""

    name = "trtllm"

    def __init__(self) -> None:
        self.capabilities = EngineCapabilities(
            engine_name="trtllm",
            emit_gateway_http_trace=True,
            has_worker_steps=True,
            has_exact_prom_counters=False,
            has_prometheus_endpoint=False,
            strict_prometheus_startup=False,
            has_preemption_counter=False,
            has_worker_preemption_events=False,
        )

    def build_launch_cmd_and_env(
        self,
        mgr: EngineManager,
        http_trace: Path,
        batch_trace: Path,
    ) -> tuple[list[str], dict[str, str]]:
        if not TRTLLM_PYTHON.is_file():
            raise FileNotFoundError(f"TensorRT-LLM python binary not found at {TRTLLM_PYTHON}")

        py_paths = [str(TRTLLM_SHIM_DIR), str(REPO_ROOT)]
        if os.environ.get("PYTHONPATH"):
            py_paths.append(os.environ["PYTHONPATH"])

        cu13_trt = TRTLLM_ENV_DIR / "lib/python3.12/site-packages/nvidia/cu13"
        cu13_vllm = CONDA_ENV_DIR / "lib/python3.11/site-packages/nvidia/cu13"
        cu13_home = cu13_vllm if (cu13_vllm / "bin/nvcc").is_file() else cu13_trt

        path_parts = [str(TRTLLM_ENV_DIR / "bin")]
        if (cu13_home / "bin").is_dir():
            path_parts.insert(0, str(cu13_home / "bin"))

        ld_parts = [str(TRTLLM_ENV_DIR / "lib")]
        if (cu13_home / "lib").is_dir():
            ld_parts.append(str(cu13_home / "lib"))
        if os.environ.get("LD_LIBRARY_PATH"):
            ld_parts.append(os.environ["LD_LIBRARY_PATH"])

        xdg_cache = os.environ.get("BENCH_XDG_CACHE_HOME", str(THUNDER_DIR / ".cache_trtllm"))
        Path(xdg_cache).mkdir(parents=True, exist_ok=True)

        from bench.model_profile import MODEL_PROFILE_ENV_VAR

        profile = mgr.model_profile
        probe_mode = os.environ.get("MOE_PROBE_MODE", "off").strip()
        extra_yaml = mgr.run_dir / "trtllm_extra_options.yaml"
        yaml_lines = [
            "disable_mm_encoder: true",
        ]
        if not profile.is_deepseek_v41:
            yaml_lines.append("dtype: bfloat16")
        yaml_lines.extend([
            "kv_cache_config:",
            "  enable_block_reuse: true",
        ])
        if probe_mode in ("record", "record_solo"):
            yaml_lines.append("disable_overlap_scheduler: true")
        extra_yaml.parent.mkdir(parents=True, exist_ok=True)
        extra_yaml.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

        assert mgr.gpu_info is not None
        env = dict(
            os.environ,
            PATH=f"{':'.join(path_parts)}:{os.environ.get('PATH', '')}",
            LD_LIBRARY_PATH=":".join(ld_parts),
            CUDA_HOME=str(cu13_home) if cu13_home.is_dir() else os.environ.get("CUDA_HOME", ""),
            CUDA_VISIBLE_DEVICES=mgr.cuda_visible_devices,
            BENCH_MODEL_PATH=str(mgr.model_path),
            BENCH_MAX_MODEL_LEN=str(mgr.max_model_len),
            BENCH_TP_SIZE=str(mgr.tp_size),
            **{MODEL_PROFILE_ENV_VAR: profile.to_json()},
            OMPI_MCA_btl="^openib",
            PMIX_MCA_gds="hash",
            TRTLLM_NO_USAGE_STATS="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            OMP_NUM_THREADS=default_omp_num_threads(),
            OPENBLAS_NUM_THREADS="1",
            XDG_CACHE_HOME=xdg_cache,
            FLASHINFER_WORKSPACE_BASE=os.environ.get("FLASHINFER_WORKSPACE_BASE", f"{xdg_cache}/flashinfer"),
            AGENT_HTTP_TRACE=str(http_trace),
            AGENT_BATCH_TRACE=str(batch_trace),
            BENCH_TRTLLM_SHIM_ACTIVE="1",
            PYTHONPATH=":".join(py_paths),
            NO_PROXY="127.0.0.1,localhost,::1",
            no_proxy="127.0.0.1,localhost,::1",
        )

        free_frac = mgr.gpu_memory_utilization if mgr.gpu_memory_utilization is not None else 0.86

        has_tp_arg = any(
            a in ("--tp_size", "--tp-size") or a.startswith("--tp_size=") or a.startswith("--tp-size=")
            for a in mgr.extra_vllm_args
        )
        tp_args = ["--tp_size", str(mgr.tp_size)] if (mgr.tp_size > 1 and not has_tp_arg) else []
        reasoning_args = (
            ["--reasoning_parser", profile.trtllm_reasoning_parser] if profile.trtllm_reasoning_parser else []
        )
        tool_args = (
            ["--tool_parser", profile.trtllm_tool_call_parser] if profile.trtllm_tool_call_parser else []
        )

        cmd = [
            str(TRTLLM_PYTHON),
            "-m",
            "tensorrt_llm.commands.serve",
            "serve",
            str(mgr.model_path),
            "--served_model_name",
            mgr.model_id,
            "--host",
            mgr.vllm_host,
            "--port",
            str(mgr.vllm_port),
            "--backend",
            "pytorch",
            *tp_args,
            "--max_batch_size",
            str(mgr.max_num_seqs),
            "--max_num_tokens",
            str(mgr.max_num_batched_tokens),
            "--max_seq_len",
            str(mgr.max_model_len),
            "--free_gpu_memory_fraction",
            f"{free_frac:.2f}",
            "--num_serve_frontends",
            "1",
            "--enable_chunked_prefill",
            *reasoning_args,
            *tool_args,
            "--no-telemetry",
            "--extra_llm_api_options",
            str(extra_yaml),
            *mgr.extra_vllm_args,
        ]
        return cmd, env

    def parse_kv_capacity(self, log_text: str, max_model_len: int = 65536) -> dict[str, Any]:
        return parse_trtllm_kv_capacity(log_text, max_model_len=max_model_len)

    def reset_prefix_cache(self, engine_url: str, timeout_s: float = 20.0) -> tuple[int, str]:
        return _http_post_empty(f"{engine_url.rstrip('/')}/__bench_reset_cache", timeout=timeout_s)
