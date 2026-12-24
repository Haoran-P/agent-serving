"""Layer 3 Inference Engine Adapter for SGLang 1.0.0 (`Qwen3.6-35B-A3B` @ 64K)."""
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

SGLANG_ENV_DIR = Path(
    os.environ.get(
        "SGLANG_ENV_DIR",
        "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/envs/sglang",
    )
)
SGLANG_PYTHON = SGLANG_ENV_DIR / "bin/python"
SGLANG_SHIM_DIR = REPO_ROOT / "bench/probes/sglang_shim"

_MAX_TOTAL_TOKENS_RE = re.compile(r"max_total_num_tokens\s*=\s*([0-9,]+)")
_KV_TOKENS_ALLOC_RE = re.compile(r"KV Cache is allocated\..*?#tokens:\s*([0-9,]+)", re.IGNORECASE)
_KV_SPLIT_MEM_GB_RE = re.compile(
    r"KV Cache is allocated\..*?K size:\s*([0-9.]+)\s*GB,\s*V size:\s*([0-9.]+)\s*GB",
    re.IGNORECASE,
)
_KV_MEM_GB_RE = re.compile(r"KV Cache is allocated\..*?size:\s*([0-9.]+)\s*GB", re.IGNORECASE)
_MAMBA_MEM_GB_RE = re.compile(
    r"Mamba Cache is allocated\.\s*max_mamba_cache_size:\s*([0-9,]+),\s*"
    r"conv_state size:\s*([0-9.]+)\s*GB,\s*ssm_state size:\s*([0-9.]+)\s*GB",
    re.IGNORECASE,
)
_KV_AVAIL_GB_RE = re.compile(r"avail mem\s*=\s*([0-9.]+)\s*GB", re.IGNORECASE)
_NONEMPTY_PRIORITY_LABEL_RE = re.compile(r'(?:^|,)\s*priority="([^"]+)"')
_EMPTY_PRIORITY_LABEL_RE = re.compile(r'(?:^|,)\s*priority=""')
_QUEUE_COUNT_METRICS = frozenset({"num_running_reqs", "num_queue_reqs"})
_PRIORITY_DEDUP_METRICS = frozenset(
    {
        "num_running_reqs",
        "num_queue_reqs",
        "token_usage",
        "full_token_usage",
        "mamba_usage",
        "swa_token_usage",
        "num_requests_total",
    }
)


def _extract_sglang_cuda_graph_max_bs(extra_flags: list[str]) -> int | None:
    vals: list[int] = []
    i = 0
    n = len(extra_flags)
    while i < n:
        arg = extra_flags[i]
        matched_eq = False
        for prefix in ("--cuda-graph-max-bs-decode=", "--cuda-graph-max-bs-prefill=", "--cuda-graph-max-bs="):
            if arg.startswith(prefix):
                try:
                    vals.append(int(arg[len(prefix) :]))
                except ValueError:
                    pass
                matched_eq = True
                break
        if (
            not matched_eq
            and arg in ("--cuda-graph-max-bs-decode", "--cuda-graph-max-bs-prefill", "--cuda-graph-max-bs")
            and i + 1 < n
        ):
            try:
                vals.append(int(extra_flags[i + 1]))
            except ValueError:
                pass
            i += 1
        i += 1
    return max(vals) if vals else None


def parse_sglang_kv_capacity(log_text: str, max_model_len: int = 65536) -> dict[str, Any]:
    kv_tokens: int | None = None
    kv_gib: float | None = None
    mamba_slots: int | None = None
    mamba_gib: float | None = None

    tok_matches = list(_MAX_TOTAL_TOKENS_RE.finditer(log_text))
    if tok_matches:
        kv_tokens = int(tok_matches[-1].group(1).replace(",", ""))
    else:
        alloc_tok_matches = list(_KV_TOKENS_ALLOC_RE.finditer(log_text))
        if alloc_tok_matches:
            kv_tokens = int(alloc_tok_matches[-1].group(1).replace(",", ""))

    split_matches = list(_KV_SPLIT_MEM_GB_RE.finditer(log_text))
    if split_matches:
        kv_gib = round(float(split_matches[-1].group(1)) + float(split_matches[-1].group(2)), 2)
    else:
        gb_matches = list(_KV_MEM_GB_RE.finditer(log_text))
        if gb_matches:
            kv_gib = float(gb_matches[-1].group(1))

    mamba_matches = list(_MAMBA_MEM_GB_RE.finditer(log_text))
    if mamba_matches:
        mamba_slots = int(mamba_matches[-1].group(1).replace(",", ""))
        mamba_gib = round(float(mamba_matches[-1].group(2)) + float(mamba_matches[-1].group(3)), 2)

    eff_mml = max(1, int(max_model_len)) if max_model_len else 65536
    return {
        "kv_cache_mode": "radix_paged",
        "kv_cache_gib": kv_gib,
        "kv_cache_tokens": kv_tokens,
        "kv_cache_blocks": None,
        "kv_cache_max_concurrency": round(kv_tokens / float(eff_mml), 2) if kv_tokens else None,
        "mamba_cache_gib": mamba_gib,
        "mamba_cache_slots": mamba_slots,
        "requested_memory_gib": None,
        "transient_reserved_gib": None,
        "torch_memory_limit_gib": None,
    }


def values_from_sglang_metrics(body: str) -> dict[str, float]:
    """Map `sglang:*` Prometheus metrics into unified `PROM_COUNTERS` schema.

    Maps the cumulative `sglang:num_retracted_requests_total` counter (NOT the transient
    per-interval `sglang:num_retracted_reqs` gauge) to `num_preemptions_total`, and never
    fabricates `0.0` when the metric is absent or the scrape body is empty.
    """
    raw: dict[str, float] = {}
    raw_priority_breakdown: dict[str, float] = {}
    has_unscoped_or_empty_priority: set[str] = set()
    for line in body.splitlines():
        if not line.startswith("sglang:"):
            continue
        parsed = parse_prometheus_sample(line)
        if parsed is None:
            continue
        full_name, labels, val = parsed
        name = full_name[7:]
        if name.endswith("_bucket") or name.endswith("_created"):
            continue
        # When priority scheduling is enabled, SGLang emits both total (`priority=""`) and
        # per-priority (`priority="<int>"`) series; skip breakdowns whenever totals exist
        # (and always skip per-priority queue-count breakdowns).
        if name in _PRIORITY_DEDUP_METRICS and _NONEMPTY_PRIORITY_LABEL_RE.search(labels):
            if name not in _QUEUE_COUNT_METRICS:
                raw_priority_breakdown[name] = raw_priority_breakdown.get(name, 0.0) + val
            continue
        if name in _PRIORITY_DEDUP_METRICS and (
            _EMPTY_PRIORITY_LABEL_RE.search(labels) or not _NONEMPTY_PRIORITY_LABEL_RE.search(labels)
        ):
            has_unscoped_or_empty_priority.add(name)
        raw[name] = raw.get(name, 0.0) + val
    for name, bval in raw_priority_breakdown.items():
        if name not in has_unscoped_or_empty_priority and name not in raw:
            raw[name] = bval

    out: dict[str, float] = {}
    if "num_running_reqs" in raw:
        out["num_requests_running"] = raw["num_running_reqs"]
    if "num_queue_reqs" in raw:
        out["num_requests_waiting"] = raw["num_queue_reqs"]
    if "token_usage" in raw:
        out["kv_cache_usage_perc"] = raw["token_usage"]
    if "full_token_usage" in raw:
        out["full_kv_cache_usage_perc"] = raw["full_token_usage"]
    if "mamba_usage" in raw:
        out["mamba_cache_usage_perc"] = raw["mamba_usage"]
    if "swa_token_usage" in raw:
        out["swa_kv_cache_usage_perc"] = raw["swa_token_usage"]
    if "cached_tokens_total" in raw:
        out["prefix_cache_hits_total"] = raw["cached_tokens_total"]
    if "prompt_tokens_total" in raw:
        out["prompt_tokens_total"] = raw["prompt_tokens_total"]
        out["prefix_cache_queries_total"] = raw["prompt_tokens_total"]
    if "generation_tokens_total" in raw:
        out["generation_tokens_total"] = raw["generation_tokens_total"]
    if "num_requests_total" in raw:
        out["request_success_total"] = raw["num_requests_total"]
    if "num_retracted_requests_total" in raw:
        out["num_preemptions_total"] = raw["num_retracted_requests_total"]
    elif "num_retracted_reqs_total" in raw:
        out["num_preemptions_total"] = raw["num_retracted_reqs_total"]
    if "num_retracted_input_tokens_total" in raw:
        out["num_retracted_input_tokens_total"] = raw["num_retracted_input_tokens_total"]
    if "num_retracted_output_tokens_total" in raw:
        out["num_retracted_output_tokens_total"] = raw["num_retracted_output_tokens_total"]
    return out


class SglangEngineAdapter(BaseEngineAdapter):
    """Adapter for SGLang 1.0.0 with Live, `record_solo`, `replay_non_moe`, and `replay_moe`."""

    name = "sglang"

    def __init__(self) -> None:
        self.capabilities = EngineCapabilities(
            engine_name="sglang",
            emit_gateway_http_trace=True,
            has_worker_steps=True,
            has_exact_prom_counters=False,
            has_prometheus_endpoint=True,
            strict_prometheus_startup=True,
            has_preemption_counter=True,
            has_worker_preemption_events=False,
        )

    def build_launch_cmd_and_env(
        self,
        mgr: EngineManager,
        http_trace: Path,
        batch_trace: Path,
    ) -> tuple[list[str], dict[str, str]]:
        if not SGLANG_PYTHON.is_file():
            raise FileNotFoundError(f"SGLang python binary not found at {SGLANG_PYTHON}")

        py_paths = [str(SGLANG_SHIM_DIR), str(REPO_ROOT)]
        if os.environ.get("PYTHONPATH"):
            py_paths.append(os.environ["PYTHONPATH"])

        # Prefer verified CUDA 13.0.88 toolchain from golden thunderagent env (or sglang cu13)
        cu13_sgl = SGLANG_ENV_DIR / "lib/python3.12/site-packages/nvidia/cu13"
        cu13_vllm = CONDA_ENV_DIR / "lib/python3.11/site-packages/nvidia/cu13"
        cu13_home = cu13_vllm if (cu13_vllm / "bin/nvcc").is_file() else cu13_sgl

        path_parts = [str(SGLANG_ENV_DIR / "bin")]
        if (cu13_home / "bin").is_dir():
            path_parts.insert(0, str(cu13_home / "bin"))

        xdg_cache = os.environ.get("BENCH_XDG_CACHE_HOME", str(THUNDER_DIR / ".cache_sglang"))
        Path(xdg_cache).mkdir(parents=True, exist_ok=True)

        ld_parts: list[str] = []
        if (cu13_home / "lib").is_dir():
            ld_parts.append(str(cu13_home / "lib"))
        if os.environ.get("LD_LIBRARY_PATH"):
            ld_parts.append(os.environ["LD_LIBRARY_PATH"])

        from bench.model_profile import MODEL_PROFILE_ENV_VAR
        import json as _json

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
            **{MODEL_PROFILE_ENV_VAR: mgr.model_profile.to_json()},
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            OMP_NUM_THREADS=default_omp_num_threads(),
            OPENBLAS_NUM_THREADS="1",
            XDG_CACHE_HOME=xdg_cache,
            FLASHINFER_WORKSPACE_BASE=os.environ.get("FLASHINFER_WORKSPACE_BASE", f"{xdg_cache}/flashinfer"),
            AGENT_HTTP_TRACE=str(http_trace),
            AGENT_BATCH_TRACE=str(batch_trace),
            BENCH_SGLANG_SHIM_ACTIVE="1",
            PYTHONPATH=":".join(py_paths),
            NO_PROXY="127.0.0.1,localhost,::1",
            no_proxy="127.0.0.1,localhost,::1",
        )

        profile = mgr.model_profile
        # Empirically verified on A800 80GB (Qwen3.6 64k, chunked_prefill=8192, replay_moe):
        # 0.94 expands KV (199,980 -> 261,490 tokens, +30.8%) & Mamba slots (55 -> 72, cap 11 -> 14)
        # while retaining ~2.46 GiB free during CUDA Graph capture (0.95 OOMs during prefill CG).
        default_mem_frac = 0.91 if profile.is_deepseek_v41 else 0.94
        mem_frac = mgr.gpu_memory_utilization if mgr.gpu_memory_utilization is not None else default_mem_frac
        probe_mode = os.environ.get("MOE_PROBE_MODE", "off").strip()

        extra_flags: list[str] = list(mgr.extra_vllm_args)
        cg_max_bs = _extract_sglang_cuda_graph_max_bs(extra_flags)
        if cg_max_bs is not None:
            env["SGLANG_BENCH_CUDA_GRAPH_MAX_BS"] = str(cg_max_bs)
        elif not env.get("SGLANG_BENCH_CUDA_GRAPH_MAX_BS"):
            env["SGLANG_BENCH_CUDA_GRAPH_MAX_BS"] = str(max(256, int(mgr.max_num_seqs)))
        if probe_mode in ("record", "record_solo") and "--disable-overlap-schedule" not in extra_flags:
            extra_flags.append("--disable-overlap-schedule")

        has_mem_frac_arg = any(
            a == "--mem-fraction-static" or a.startswith("--mem-fraction-static=")
            for a in extra_flags
        )
        mem_frac_args = [] if has_mem_frac_arg else ["--mem-fraction-static", f"{mem_frac:.2f}"]
        has_tp_arg = any(
            a in ("--tp", "--tp-size", "--tensor-parallel-size")
            or a.startswith("--tp=")
            or a.startswith("--tp-size=")
            for a in extra_flags
        )
        has_engram_arg = any(
            a == "--engram-config" or a.startswith("--engram-config=")
            for a in extra_flags
        )
        has_trust_remote_arg = any(a == "--trust-remote-code" for a in extra_flags)
        tp_args = ["--tp", str(mgr.tp_size)] if (mgr.tp_size > 1 and not has_tp_arg) else []
        engram_args = (
            [
                "--engram-config",
                _json.dumps({"placement": "cpu" if mgr.engram_offload == "cpu" else "gpu"}, separators=(",", ":")),
            ]
            if (mgr.engram_offload in ("cpu", "hbm") and not has_engram_arg and not profile.is_qwen4)
            else []
        )
        trust_args = (
            ["--trust-remote-code"]
            if ((profile.trust_remote_code or profile.is_deepseek_v41) and not has_trust_remote_arg)
            else []
        )
        lang_only_args = ["--language-model-only"] if profile.has_vision_tower else []
        reasoning_args = (
            ["--reasoning-parser", profile.sglang_reasoning_parser] if profile.sglang_reasoning_parser else []
        )
        tool_args = (
            ["--tool-call-parser", profile.sglang_tool_call_parser] if profile.sglang_tool_call_parser else []
        )

        cmd = [
            str(SGLANG_PYTHON),
            "-m",
            "sglang.launch_server",
            "--model-path",
            str(mgr.model_path),
            "--served-model-name",
            mgr.model_id,
            "--host",
            mgr.vllm_host,
            "--port",
            str(mgr.vllm_port),
            "--dtype",
            "bfloat16",
            *lang_only_args,
            *trust_args,
            *tp_args,
            *engram_args,
            "--context-length",
            str(mgr.max_model_len),
            "--max-running-requests",
            str(mgr.max_num_seqs),
            "--chunked-prefill-size",
            str(mgr.max_num_batched_tokens),
            *mem_frac_args,
            *reasoning_args,
            *tool_args,
            "--enable-metrics",
            "--skip-server-warmup",
            *extra_flags,
        ]
        return cmd, env

    def parse_kv_capacity(self, log_text: str, max_model_len: int = 65536) -> dict[str, Any]:
        return parse_sglang_kv_capacity(log_text, max_model_len=max_model_len)

    def parse_metrics(self, body: str) -> dict[str, float]:
        return values_from_sglang_metrics(body)

    def reset_prefix_cache(self, engine_url: str, timeout_s: float = 20.0) -> tuple[int, str]:
        return _http_post_empty(
            f"{engine_url.rstrip('/')}/flush_cache?timeout={max(5.0, float(timeout_s) - 2.0):.1f}",
            timeout=timeout_s,
        )
