"""Model Architecture Profile Registry (Qwen3.6-35B-A3B & DeepSeek-V4.1-Flash).

Provides a single immutable contract read from `model_path/config.json` (and propagated via
`BENCH_MODEL_PROFILE_JSON` into worker subprocesses) so L1 Harness, Layer 2 Gateway,
Zero-Copy MoE Probes, and Trajectory Loaders dispatch cleanly by model architecture
with 100% zero regression on `Qwen3.6-35B-A3B`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MODEL_PROFILE_ENV_VAR = "BENCH_MODEL_PROFILE_JSON"
DEFAULT_DSV41_MODEL_ID = "DeepSeek-V4.1-Flash"
DEFAULT_DSV41_MODEL_PATH = Path(
    os.environ.get(
        "BENCH_DSV41_MODEL_PATH",
        "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/models/DeepSeek-V4.1-Flash-1017",
    )
)
DEFAULT_QWEN4_MODEL_ID = "Qwen4-35B-A3B"
DEFAULT_QWEN4_MODEL_PATH = Path(
    os.environ.get(
        "BENCH_QWEN4_MODEL_PATH",
        "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/models/Qwen4-35B-A3B",
    )
)


@dataclass(frozen=True)
class ModelProfile:
    arch_family: str
    model_type: str
    architectures: tuple[str, ...]
    num_moe_layers: int
    top_k: int
    num_routed_experts: int
    moe_storage_dtype: str  # "uint8" when num_routed_experts <= 256 else "uint16"
    stop_token_ids: tuple[int, ...]
    supported_engines: tuple[str, ...]
    default_tp_size: int
    default_engram_offload: str | None  # None | "cpu" | "hbm"
    vllm_reasoning_parser: str | None
    vllm_tool_call_parser: str | None
    sglang_reasoning_parser: str | None
    sglang_tool_call_parser: str | None
    trtllm_reasoning_parser: str | None
    trtllm_tool_call_parser: str | None
    enable_qwen3_normalizer: bool
    tokenizer_backend: str  # "hf_jinja" | "deepseek_v41_encoding"
    default_reasoning_effort: int | None
    has_vision_tower: bool
    vllm_env_name: str | None = None
    trust_remote_code: bool = False
    prefer_eager_safetensors_on_lustre: bool = False
    sm80_indexer_kv_dtype: str | None = None
    has_ple: bool = False

    @property
    def is_deepseek_v41(self) -> bool:
        return self.arch_family == "deepseek_v41"

    @property
    def is_qwen36(self) -> bool:
        return self.arch_family == "qwen3_5_moe"

    @property
    def is_qwen4(self) -> bool:
        return self.arch_family == "qwen4_moe"

    def validate_engine(self, engine_name: str) -> None:
        norm = engine_name.strip().lower()
        if norm not in self.supported_engines:
            raise ValueError(
                f"Engine {norm!r} is not supported for model arch_family={self.arch_family!r} "
                f"(model_type={self.model_type!r}). Supported engines: {self.supported_engines}"
            )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["architectures"] = list(self.architectures)
        d["stop_token_ids"] = list(self.stop_token_ids)
        d["supported_engines"] = list(self.supported_engines)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelProfile:
        return cls(
            arch_family=str(data["arch_family"]),
            model_type=str(data["model_type"]),
            architectures=tuple(str(x) for x in data.get("architectures", ())),
            num_moe_layers=int(data["num_moe_layers"]),
            top_k=int(data["top_k"]),
            num_routed_experts=int(data["num_routed_experts"]),
            moe_storage_dtype=str(data["moe_storage_dtype"]),
            stop_token_ids=tuple(int(x) for x in data.get("stop_token_ids", ())),
            supported_engines=tuple(str(x) for x in data.get("supported_engines", ())),
            default_tp_size=int(data.get("default_tp_size", 1)),
            default_engram_offload=data.get("default_engram_offload"),
            vllm_reasoning_parser=data.get("vllm_reasoning_parser"),
            vllm_tool_call_parser=data.get("vllm_tool_call_parser"),
            sglang_reasoning_parser=data.get("sglang_reasoning_parser"),
            sglang_tool_call_parser=data.get("sglang_tool_call_parser"),
            trtllm_reasoning_parser=data.get("trtllm_reasoning_parser"),
            trtllm_tool_call_parser=data.get("trtllm_tool_call_parser"),
            enable_qwen3_normalizer=bool(data.get("enable_qwen3_normalizer", True)),
            tokenizer_backend=str(data.get("tokenizer_backend", "hf_jinja")),
            default_reasoning_effort=(
                int(data["default_reasoning_effort"])
                if data.get("default_reasoning_effort") is not None
                else None
            ),
            has_vision_tower=bool(data.get("has_vision_tower", False)),
            vllm_env_name=data.get("vllm_env_name"),
            trust_remote_code=bool(data.get("trust_remote_code", False)),
            prefer_eager_safetensors_on_lustre=bool(data.get("prefer_eager_safetensors_on_lustre", False)),
            sm80_indexer_kv_dtype=data.get("sm80_indexer_kv_dtype"),
            has_ple=bool(data.get("has_ple", False)),
        )


QWEN36_DEFAULT_PROFILE = ModelProfile(
    arch_family="qwen3_5_moe",
    model_type="qwen3_5_moe",
    architectures=("Qwen3_5MoeForConditionalGeneration",),
    num_moe_layers=40,
    top_k=8,
    num_routed_experts=256,
    moe_storage_dtype="uint8",
    stop_token_ids=(248044, 248046),
    supported_engines=("vllm", "sglang", "lmdeploy", "trtllm"),
    default_tp_size=1,
    default_engram_offload=None,
    vllm_reasoning_parser="qwen3",
    vllm_tool_call_parser="qwen3_coder",
    sglang_reasoning_parser="qwen3",
    sglang_tool_call_parser="qwen3_coder",
    trtllm_reasoning_parser="qwen3_5",
    trtllm_tool_call_parser="qwen3_coder",
    enable_qwen3_normalizer=True,
    tokenizer_backend="hf_jinja",
    default_reasoning_effort=None,
    has_vision_tower=True,
)


def _extract_stop_ids(cfg: dict[str, Any], text_cfg: dict[str, Any], default: tuple[int, ...]) -> tuple[int, ...]:
    raw = cfg.get("eos_token_id", text_cfg.get("eos_token_id"))
    if isinstance(raw, int):
        return (int(raw),)
    if isinstance(raw, list) and raw:
        vals = [int(x) for x in raw if isinstance(x, int)]
        if vals:
            return tuple(vals)
    return default


def profile_from_hf_config_dict(cfg: dict[str, Any]) -> ModelProfile:
    """Build a `ModelProfile` from a parsed HuggingFace `config.json` dictionary."""
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    model_type = str(cfg.get("model_type") or text_cfg.get("model_type") or "qwen3_5_moe")
    archs = tuple(str(a) for a in (cfg.get("architectures") or ()))
    is_dsv41 = (
        model_type in ("deepseek_v41", "deepseek_v41_text")
        or any("deepseekv41" in a.lower() for a in archs)
    )
    if is_dsv41:
        num_layers = int(text_cfg.get("num_hidden_layers") or 40)
        top_k = int(text_cfg.get("num_experts_per_tok") or 6)
        num_experts = int(text_cfg.get("n_routed_experts") or 384)
        storage_dtype = "uint8" if num_experts <= 256 else "uint16"
        stop_ids = _extract_stop_ids(cfg, text_cfg, (1,))
        has_engram = bool(text_cfg.get("engram_layer_ids"))
        return ModelProfile(
            arch_family="deepseek_v41",
            model_type=model_type,
            architectures=archs or ("DeepseekV41ForCausalLM",),
            num_moe_layers=num_layers,
            top_k=top_k,
            num_routed_experts=num_experts,
            moe_storage_dtype=storage_dtype,
            stop_token_ids=stop_ids,
            supported_engines=("vllm", "sglang", "trtllm"),
            default_tp_size=8,
            default_engram_offload="cpu" if has_engram else None,
            vllm_reasoning_parser="deepseek_v41",
            vllm_tool_call_parser="deepseek_v41",
            sglang_reasoning_parser="deepseek-v41",
            sglang_tool_call_parser="deepseekv41",
            trtllm_reasoning_parser="deepseek_v41",
            trtllm_tool_call_parser="deepseek_v41",
            enable_qwen3_normalizer=False,
            tokenizer_backend="deepseek_v41_encoding",
            default_reasoning_effort=75,
            has_vision_tower=bool(cfg.get("vision_config")),
        )

    is_qwen4 = (
        model_type in ("qwen4_moe", "qwen4_moe_text")
        or any("qwen4moe" in a.lower() for a in archs)
    )
    if is_qwen4:
        num_layers = int(text_cfg.get("num_hidden_layers") or 40)
        top_k = int(text_cfg.get("num_experts_per_tok") or 8)
        num_experts = int(text_cfg.get("num_experts") or text_cfg.get("n_routed_experts") or 256)
        storage_dtype = "uint8" if num_experts <= 256 else "uint16"
        has_ple = bool(text_cfg.get("ple_layer_ids"))
        return ModelProfile(
            arch_family="qwen4_moe",
            model_type=model_type,
            architectures=archs or ("Qwen4MoeForConditionalGeneration",),
            num_moe_layers=num_layers,
            top_k=top_k,
            num_routed_experts=num_experts,
            moe_storage_dtype=storage_dtype,
            stop_token_ids=(248044, 248046),
            supported_engines=("vllm", "sglang"),
            default_tp_size=1,
            # PLE CPU offload is vLLM-specific (handled via `has_ple` in VllmEngineAdapter);
            # keep `default_engram_offload=None` so SGLang does not receive `--engram-config`.
            default_engram_offload=None,
            vllm_reasoning_parser="qwen4",
            vllm_tool_call_parser="qwen4",
            sglang_reasoning_parser="qwen3",
            sglang_tool_call_parser="qwen3_coder",
            trtllm_reasoning_parser=None,
            trtllm_tool_call_parser=None,
            enable_qwen3_normalizer=False,
            tokenizer_backend="hf_jinja",
            default_reasoning_effort=None,
            has_vision_tower=bool(cfg.get("vision_config")),
            vllm_env_name="vllm-qwen4",
            trust_remote_code=True,
            prefer_eager_safetensors_on_lustre=True,
            sm80_indexer_kv_dtype="bf16",
            has_ple=has_ple,
        )

    # Default / Qwen3.5 / Qwen3.6 MoE family
    num_layers = int(text_cfg.get("num_hidden_layers") or QWEN36_DEFAULT_PROFILE.num_moe_layers)
    top_k = int(text_cfg.get("num_experts_per_tok") or QWEN36_DEFAULT_PROFILE.top_k)
    num_experts = int(
        text_cfg.get("num_experts")
        or text_cfg.get("n_routed_experts")
        or QWEN36_DEFAULT_PROFILE.num_routed_experts
    )
    storage_dtype = "uint8" if num_experts <= 256 else "uint16"
    stop_ids = QWEN36_DEFAULT_PROFILE.stop_token_ids if "qwen" in model_type.lower() else _extract_stop_ids(cfg, text_cfg, QWEN36_DEFAULT_PROFILE.stop_token_ids)
    return ModelProfile(
        arch_family="qwen3_5_moe" if "qwen" in model_type.lower() else model_type,
        model_type=model_type,
        architectures=archs or QWEN36_DEFAULT_PROFILE.architectures,
        num_moe_layers=num_layers,
        top_k=top_k,
        num_routed_experts=num_experts,
        moe_storage_dtype=storage_dtype,
        stop_token_ids=stop_ids,
        supported_engines=QWEN36_DEFAULT_PROFILE.supported_engines,
        default_tp_size=1,
        default_engram_offload=None,
        vllm_reasoning_parser=QWEN36_DEFAULT_PROFILE.vllm_reasoning_parser,
        vllm_tool_call_parser=QWEN36_DEFAULT_PROFILE.vllm_tool_call_parser,
        sglang_reasoning_parser=QWEN36_DEFAULT_PROFILE.sglang_reasoning_parser,
        sglang_tool_call_parser=QWEN36_DEFAULT_PROFILE.sglang_tool_call_parser,
        trtllm_reasoning_parser=QWEN36_DEFAULT_PROFILE.trtllm_reasoning_parser,
        trtllm_tool_call_parser=QWEN36_DEFAULT_PROFILE.trtllm_tool_call_parser,
        enable_qwen3_normalizer=True,
        tokenizer_backend="hf_jinja",
        default_reasoning_effort=None,
        has_vision_tower=bool(cfg.get("vision_config")),
    )


def resolve_model_profile(model_path: Path | str | None = None) -> ModelProfile:
    """Resolve `ModelProfile` from `model_path/config.json`, falling back safely to Qwen3.6 defaults."""
    if model_path is not None:
        cfg_p = Path(model_path) / "config.json"
        try:
            has_cfg = cfg_p.is_file()
        except OSError:
            has_cfg = False
        if has_cfg:
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                if isinstance(cfg, dict):
                    return profile_from_hf_config_dict(cfg)
                logger.warning(
                    "Ignoring non-object model config at %s; falling back to Qwen3.6 default profile",
                    cfg_p,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to parse model config at %s (%s); falling back to Qwen3.6 default profile",
                    cfg_p,
                    exc,
                )
    return QWEN36_DEFAULT_PROFILE


def load_model_profile_from_env() -> ModelProfile:
    """Load `ModelProfile` inside engine worker shims from `BENCH_MODEL_PROFILE_JSON` or `BENCH_MODEL_PATH`."""
    raw = os.environ.get(MODEL_PROFILE_ENV_VAR, "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return ModelProfile.from_dict(parsed)
        except Exception:
            pass
    env_path = os.environ.get("BENCH_MODEL_PATH", "").strip()
    if env_path:
        return resolve_model_profile(env_path)
    return QWEN36_DEFAULT_PROFILE
