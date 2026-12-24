"""Non-intrusive vLLM Cross-Engine Replay Shim (`sitecustomize.py`).

Activated only when `BENCH_VLLM_REPLAY_SHIM_ACTIVE=1` (`MOE_PROBE_MODE in ('replay_non_moe', 'replay_moe')`).
Leaves `vLLM -> vLLM` trajectories 100% untouched (`prompt_token_ids` already equals `exp_X`),
while providing symmetric `Execute-then-Override` on `AsyncLLM.generate` after native CPU
tokenization when replaying trajectories recorded on foreign engines (`SGLang`, `LMDeploy`, `TensorRT-LLM`).
"""
from __future__ import annotations

import importlib.abc
import json
import os
from pathlib import Path
import pickle
import sys
from typing import Any

def _get_stop_token_ids() -> tuple[int, ...]:
    try:
        from bench.model_profile import load_model_profile_from_env

        return load_model_profile_from_env().stop_token_ids
    except Exception:
        return (248044, 248046)


QWEN_STOP_TOKEN_IDS = (248044, 248046)


DEFAULT_MAX_MODEL_LEN = 65536


def _clamp_replay_max_tokens(target_max: int, actual_prompt_len: int, max_model_len: int) -> int:
    # Mirrors `bench.probes.moe_probe_core.clamp_replay_max_tokens` (avoids eager torch/triton import in shim).
    target = max(1, int(target_max))
    if actual_prompt_len > 0 and max_model_len > 0 and (actual_prompt_len + target) > max_model_len:
        return max(0, int(max_model_len) - int(actual_prompt_len))
    return target


def _install_vllm_cross_replay_hook() -> None:
    probe_mode = os.environ.get("MOE_PROBE_MODE", "off").strip()
    tdir_str = os.environ.get("MOE_TRACE_DIR", "").strip()
    if probe_mode not in ("replay_non_moe", "replay_moe") or not tdir_str:
        return

    target_mod = "vllm.v1.engine.async_llm"
    patched: set[str] = set()
    cache: dict[str, Any] = {"loaded": False, "wt": {}, "lens": {}}

    def _load_bundle_once() -> tuple[dict[str, Any], dict[str, Any]]:
        if not cache["loaded"]:
            tdir = Path(tdir_str)
            wt_p = tdir / "worker_tokens.pkl"
            if wt_p.is_file():
                cache["wt"] = pickle.loads(wt_p.read_bytes())
            lens_p = tdir / "turn_output_lens.json"
            if lens_p.is_file():
                raw = json.loads(lens_p.read_text(encoding="utf-8"))
                cache["lens"] = {
                    str(k): (v if isinstance(v, dict) else {"completion_tokens": int(v), "stopped_by_eos": False})
                    for k, v in raw.items()
                }
            cache["loaded"] = True
        return cache["wt"], cache["lens"]

    def _patch_async_llm(mod: Any) -> None:
        cls = getattr(mod, "AsyncLLM", None)
        if cls is None or getattr(cls, "_bench_cross_replay_patched", False):
            return

        _orig_gen = cls.generate

        def _patched_gen(self: Any, prompt: Any, sampling_params: Any, request_id: str, *args: Any, **kwargs: Any) -> Any:
            wt_map, lens_map = _load_bundle_once()
            base_id = request_id
            if base_id not in wt_map and "_" in base_id:
                cand = base_id.rsplit("_", 1)[0]
                if cand in wt_map:
                    base_id = cand

            prompt_replay_mode = os.environ.get("MOE_PROMPT_REPLAY_MODE", "override").strip().lower()
            wt_rec = wt_map.get(base_id)
            if wt_rec is not None:
                exp_X = wt_rec.get("X")
                exp_Y = wt_rec.get("Y")
                # Execute-then-Override in override mode; live mode preserves real tokenized actual_X!
                if (
                    prompt_replay_mode != "live"
                    and exp_X is not None
                    and isinstance(prompt, dict)
                    and "prompt_token_ids" in prompt
                ):
                    if list(prompt["prompt_token_ids"]) != exp_X:
                        prompt = dict(prompt)
                        prompt["prompt_token_ids"] = list(exp_X)

                spec = lens_map.get(base_id)
                if exp_Y is not None and spec is not None and not spec.get("stopped_by_eos", False):
                    exp_c = max(1, int(spec.get("completion_tokens", len(exp_Y))))
                    if (
                        len(exp_Y) >= exp_c >= 1
                        and exp_Y[exp_c - 1] in _get_stop_token_ids()
                        and all(t not in _get_stop_token_ids() for t in exp_Y[: exp_c - 1])
                    ):
                        sampling_params.max_tokens = max(exp_c + 4, len(exp_Y) + 2)
                        sampling_params.min_tokens = 0
                        sampling_params.ignore_eos = False

                if (
                    prompt_replay_mode == "live"
                    and sampling_params is not None
                    and getattr(sampling_params, "max_tokens", None) is not None
                    and isinstance(prompt, dict)
                    and "prompt_token_ids" in prompt
                ):
                    actual_len = len(prompt["prompt_token_ids"])
                    max_model_len = int(
                        getattr(getattr(self, "model_config", None), "max_model_len", 0)
                        or os.environ.get("BENCH_MAX_MODEL_LEN", "")
                        or DEFAULT_MAX_MODEL_LEN
                    )
                    sampling_params.max_tokens = _clamp_replay_max_tokens(
                        int(sampling_params.max_tokens), actual_len, max_model_len
                    )

            return _orig_gen(self, prompt, sampling_params, request_id, *args, **kwargs)

        cls.generate = _patched_gen
        cls._bench_cross_replay_patched = True

    class _VllmFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
            if fullname != target_mod or fullname in patched:
                return None
            patched.add(fullname)
            spec = None
            for finder in sys.meta_path:
                if finder is self:
                    continue
                fn = getattr(finder, "find_spec", None)
                if fn is not None:
                    spec = fn(fullname, path, target)
                    if spec is not None:
                        break
            if spec is None or spec.loader is None:
                patched.discard(fullname)
                return None
            orig_exec = getattr(spec.loader, "exec_module", None)
            if orig_exec is None:
                return spec

            def _exec_and_patch(module: Any) -> None:
                orig_exec(module)
                _patch_async_llm(module)

            spec.loader.exec_module = _exec_and_patch  # type: ignore[method-assign]
            return spec

    sys.meta_path.insert(0, _VllmFinder())


if os.environ.get("BENCH_VLLM_REPLAY_SHIM_ACTIVE") == "1":
    _install_vllm_cross_replay_hook()
