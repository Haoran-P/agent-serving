"""Layer 3 Inference Engine Adapter for LMDeploy 0.18.0 PyTorchEngine (`Qwen3.6-35B-A3B` @ 64K)."""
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
    parse_prometheus_sample,
)

if TYPE_CHECKING:
    from bench.harness.engine_manager import EngineManager

LMDEPLOY_ENV_DIR = Path(
    os.environ.get(
        "LMDEPLOY_ENV_DIR",
        "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/envs/lmdeploy",
    )
)
LMDEPLOY_PYTHON = LMDEPLOY_ENV_DIR / "bin/python"
LMDEPLOY_SHIM_DIR = REPO_ROOT / "bench/probes/lmdeploy_shim"

_LMD_KV_BENCH_RE = re.compile(
    r"\[BENCH_LMDEPLOY_KV\]\s*num_gpu_blocks=(\d+)\s+block_size=(\d+)\s+kv_tokens=(\d+)(?:\s+kv_gib=([0-9.]+))?"
)


def parse_lmdeploy_kv_capacity(log_text: str, max_model_len: int = 65536) -> dict[str, Any]:
    kv_blocks: int | None = None
    kv_tokens: int | None = None
    kv_gib: float | None = None

    matches = list(_LMD_KV_BENCH_RE.finditer(log_text))
    if matches:
        m = matches[-1]
        kv_blocks = int(m.group(1))
        kv_tokens = int(m.group(3))
        if m.group(4) is not None:
            kv_gib = float(m.group(4))

    eff_mml = max(1, int(max_model_len)) if max_model_len else 65536
    return {
        "kv_cache_mode": "block_trie_hybrid",
        "kv_cache_gib": kv_gib,
        "kv_cache_tokens": kv_tokens,
        "kv_cache_blocks": kv_blocks,
        "kv_cache_max_concurrency": round(kv_tokens / float(eff_mml), 2) if kv_tokens else None,
        "requested_memory_gib": None,
        "transient_reserved_gib": None,
        "torch_memory_limit_gib": None,
    }


def values_from_lmdeploy_metrics(body: str) -> dict[str, float]:
    """Map `lmdeploy:*` Prometheus metrics into unified `PROM_COUNTERS` schema."""
    raw: dict[str, float] = {}
    for line in body.splitlines():
        if not line.startswith("lmdeploy:"):
            continue
        parsed = parse_prometheus_sample(line)
        if parsed is None:
            continue
        full_name, _, val = parsed
        name = full_name[9:]
        if name.endswith("_bucket") or name.endswith("_created"):
            continue
        raw[name] = raw.get(name, 0.0) + val

    out: dict[str, float] = {}
    if "num_requests_running" in raw:
        out["num_requests_running"] = raw["num_requests_running"]
    if "num_requests_waiting" in raw:
        out["num_requests_waiting"] = raw["num_requests_waiting"]
    if "gpu_cache_usage_perc" in raw:
        # LMDeploy 0.18 follows vLLM's [0.0, 1.0] ratio convention (1.0 == 100%).
        out["kv_cache_usage_perc"] = raw["gpu_cache_usage_perc"]
    if "cached_tokens_total" in raw:
        out["prefix_cache_hits_total"] = raw["cached_tokens_total"]
    if "prompt_tokens_total" in raw:
        out["prompt_tokens_total"] = raw["prompt_tokens_total"]
        out["prefix_cache_queries_total"] = raw["prompt_tokens_total"]
    if "generation_tokens_total" in raw:
        out["generation_tokens_total"] = raw["generation_tokens_total"]
    if "request_success_total" in raw:
        out["request_success_total"] = raw["request_success_total"]
    elif "num_requests_succeeded" in raw:
        out["request_success_total"] = raw["num_requests_succeeded"]
    # LMDeploy 0.18.0 does not expose a Prometheus preemption counter (EventType.PREEMPTED is
    # unimplemented upstream); forward-map if present, and never fabricate `0.0`.
    if "num_preemptions_total" in raw:
        out["num_preemptions_total"] = raw["num_preemptions_total"]
    return out


class LmdeployEngineAdapter(BaseEngineAdapter):
    """Adapter for LMDeploy 0.18.0 PyTorchEngine with Live, `record_solo`, `replay_non_moe`, and `replay_moe`."""

    name = "lmdeploy"

    def __init__(self) -> None:
        self.capabilities = EngineCapabilities(
            engine_name="lmdeploy",
            emit_gateway_http_trace=True,
            has_worker_steps=True,
            has_exact_prom_counters=False,
            has_prometheus_endpoint=True,
            strict_prometheus_startup=True,
            has_preemption_counter=False,
            has_worker_preemption_events=False,
        )

    def build_launch_cmd_and_env(
        self,
        mgr: EngineManager,
        http_trace: Path,
        batch_trace: Path,
    ) -> tuple[list[str], dict[str, str]]:
        if not LMDEPLOY_PYTHON.is_file():
            raise FileNotFoundError(f"LMDeploy python binary not found at {LMDEPLOY_PYTHON}")

        py_paths = [str(LMDEPLOY_SHIM_DIR), str(REPO_ROOT)]
        if os.environ.get("PYTHONPATH"):
            py_paths.append(os.environ["PYTHONPATH"])

        cu13_vllm = CONDA_ENV_DIR / "lib/python3.11/site-packages/nvidia/cu13"
        path_parts = [str(LMDEPLOY_ENV_DIR / "bin")]
        ld_parts: list[str] = []
        if (cu13_vllm / "bin").is_dir():
            path_parts.insert(0, str(cu13_vllm / "bin"))
        if (cu13_vllm / "lib").is_dir():
            ld_parts.append(str(cu13_vllm / "lib"))
        if os.environ.get("LD_LIBRARY_PATH"):
            ld_parts.append(os.environ["LD_LIBRARY_PATH"])

        xdg_cache = os.environ.get("BENCH_XDG_CACHE_HOME", str(THUNDER_DIR / ".cache_lmdeploy"))
        Path(xdg_cache).mkdir(parents=True, exist_ok=True)

        assert mgr.gpu_info is not None
        env = dict(
            os.environ,
            PATH=f"{':'.join(path_parts)}:{os.environ.get('PATH', '')}",
            LD_LIBRARY_PATH=":".join(ld_parts),
            CUDA_HOME=str(cu13_vllm) if cu13_vllm.is_dir() else os.environ.get("CUDA_HOME", ""),
            CUDA_VISIBLE_DEVICES=mgr.cuda_visible_devices,
            BENCH_MODEL_PATH=str(mgr.model_path),
            BENCH_MAX_MODEL_LEN=str(mgr.max_model_len),
            BENCH_TP_SIZE=str(mgr.tp_size),
            BENCH_MODEL_PROFILE_JSON=mgr.model_profile.to_json(),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            OMP_NUM_THREADS=default_omp_num_threads(),
            OPENBLAS_NUM_THREADS="1",
            XDG_CACHE_HOME=xdg_cache,
            AGENT_HTTP_TRACE=str(http_trace),
            AGENT_BATCH_TRACE=str(batch_trace),
            BENCH_LMDEPLOY_SHIM_ACTIVE="1",
            PYTHONPATH=":".join(py_paths),
            NO_PROXY="127.0.0.1,localhost,::1",
            no_proxy="127.0.0.1,localhost,::1",
        )

        cache_frac = mgr.gpu_memory_utilization if mgr.gpu_memory_utilization is not None else 0.88
        has_tp_arg = any(
            a == "--tp" or a.startswith("--tp=") for a in mgr.extra_vllm_args
        )
        tp_args = ["--tp", str(mgr.tp_size)] if (mgr.tp_size > 1 and not has_tp_arg) else []

        cmd = [
            str(LMDEPLOY_PYTHON),
            "-m",
            "lmdeploy",
            "serve",
            "api_server",
            str(mgr.model_path),
            "--model-name",
            mgr.model_id,
            "--server-name",
            mgr.vllm_host,
            "--server-port",
            str(mgr.vllm_port),
            "--backend",
            "pytorch",
            "--dtype",
            "bfloat16",
            *tp_args,
            "--language-model-only",
            "--session-len",
            str(mgr.max_model_len),
            "--max-batch-size",
            str(mgr.max_num_seqs),
            "--max-prefill-token-num",
            str(mgr.max_num_batched_tokens),
            "--cache-max-entry-count",
            f"{cache_frac:.2f}",
            "--enable-prefix-caching",
            "--reasoning-parser",
            "default",
            "--tool-call-parser",
            "qwen3coder",
            "--log-level",
            "INFO",
            *mgr.extra_vllm_args,
        ]
        return cmd, env

    def parse_kv_capacity(self, log_text: str, max_model_len: int = 65536) -> dict[str, Any]:
        return parse_lmdeploy_kv_capacity(log_text, max_model_len=max_model_len)

    def parse_metrics(self, body: str) -> dict[str, float]:
        return values_from_lmdeploy_metrics(body)

    def reset_prefix_cache(self, engine_url: str, timeout_s: float = 20.0) -> tuple[int, str]:
        return _http_post_empty(f"{engine_url.rstrip('/')}/__bench_reset_cache", timeout=timeout_s)
