"""Non-intrusive TensorRT-LLM 1.4.0rc5 PyTorch Backend Runtime Shim (`sitecustomize.py`).

Activated only when `BENCH_TRTLLM_SHIM_ACTIVE=1`. Hooks:
  1. `tensorrt_llm.serve.openai_protocol`: Relax `extra="forbid"` -> `extra="ignore"` on
     `OpenAIBaseModel` subclasses (matching vLLM/SGLang/LMDeploy OpenAI tool schema compatibility).
  2. `tensorrt_llm.llmapi.reasoning_parser`: Honor `chat_template_kwargs={"enable_thinking": False}`
     in `DeepSeekR1Parser` (`qwen3_5`) so non-thinking turns emit `content` instead of `reasoning_content`.
  3. `tensorrt_llm.llmapi.mpi_session`: Forward `BENCH_*` / `MOE_*` / `AGENT_*` env vars and `sys.path`
     into `MpiPoolSession` spawned GPU worker processes and install lazy hooks before `tensorrt_llm` import.
  4. `tensorrt_llm.serve.openai_server` + `llmapi.llm` + `executor.executor`: `X-Request-Id` ASGI capture,
     `POST /__bench_reset_cache` (`cache_salt` epoch isolation), `client_id -> canonical_rid` `/dev/shm`
     registration, `Execute-then-Override` of `prompt_token_ids`, and `SamplingParams` replay control.
  5. `tensorrt_llm._torch.moe.fused_moe.routing` + `modeling_qwen3_next`: CUDA-Graph-safe 40-layer MoE
     `RenormalizeMoeRoutingMethod.apply` record/replay (`pad_expert_mode="valid_template"`).
  6. `tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner` + `sampler.sampler`:
     `DecoderRunner._forward_decoder` step slice tracking (`gpu-worker-steps.jsonl` + MoE staging)
     and `TorchSampler._process_requests` / `update_requests` `Y_r` token record & replay.
"""
from __future__ import annotations

from collections import deque
import importlib.abc
import json
import os
from pathlib import Path
import sys
from typing import Any
import warnings

def _get_stop_token_ids() -> tuple[int, ...]:
    try:
        from bench.model_profile import load_model_profile_from_env

        return load_model_profile_from_env().stop_token_ids
    except Exception:
        return (248044, 248046)


QWEN_STOP_TOKEN_IDS = (248044, 248046)


DEFAULT_MAX_MODEL_LEN = 65536


def _clamp_replay_max_tokens(target_max: int, actual_prompt_len: int, max_model_len: int) -> int:
    # Mirrors `bench.probes.moe_probe_core.clamp_replay_max_tokens` (avoids eager torch/triton import in HTTP proc).
    target = max(1, int(target_max))
    if actual_prompt_len > 0 and max_model_len > 0 and (actual_prompt_len + target) > max_model_len:
        return max(0, int(max_model_len) - int(actual_prompt_len))
    return target
_SHIM_FILE = Path(__file__).resolve()
_SHIM_DIR = str(_SHIM_FILE.parent)
_REPO_ROOT = str(_SHIM_FILE.parents[3])

_BENCH_WORKER_ENV_KEYS = (
    "BENCH_TRTLLM_SHIM_ACTIVE",
    "BENCH_MODEL_PROFILE_JSON",
    "BENCH_MODEL_PATH",
    "BENCH_MAX_MODEL_LEN",
    "BENCH_TP_SIZE",
    "TRTLLM_BENCH_CUDA_GRAPH_MAX_BS",
    "MOE_PROBE_MODE",
    "MOE_PROMPT_REPLAY_MODE",
    "MOE_TRACE_DIR",
    "MOE_MAX_ROWS",
    "MOE_CAPTURE_ARENA_TOKENS",
    "AGENT_BATCH_TRACE",
    "AGENT_HTTP_TRACE",
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "CUDA_HOME",
    "XDG_CACHE_HOME",
    "HOME",
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "CUDA_CACHE_PATH",
    "FLASHINFER_WORKSPACE_BASE",
    "TMPDIR",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)


def _install_trtllm_lazy_hooks() -> None:
    if getattr(sys, "_bench_trtllm_hooks_installed", False):
        return
    sys._bench_trtllm_hooks_installed = True  # type: ignore[attr-defined]

    target_modules = {
        "tensorrt_llm.serve.openai_protocol",
        "tensorrt_llm.llmapi.reasoning_parser",
        "tensorrt_llm.llmapi.mpi_session",
        "tensorrt_llm.serve.openai_server",
        "tensorrt_llm.llmapi.llm",
        "tensorrt_llm.executor.executor",
        "tensorrt_llm._torch.moe.fused_moe.routing",
        "tensorrt_llm._torch.models.modeling_qwen3_next",
        "tensorrt_llm._torch.models.modeling_deepseekv4",
        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner",
        "tensorrt_llm._torch.pyexecutor.sampler.sampler",
    }
    patched: set[str] = set()
    state: dict[str, Any] = {
        "probe_core": None,
        "http_registry": None,
        "http_bundle": None,
        "cache_epoch": 0,
        "in_warmup": False,
        "rid_admitted_cids": {},
        "rid_orig_prompt_len": {},
        "rid_pos_cursor": {},
        "pending_override_verify": {},
        "pending_overrun": {},
    }

    def _get_http_helpers() -> tuple[Any, Any]:
        if state["http_registry"] is None:
            from bench.probes.shm_req_map import ReplayBundleStore, ShmRequestRegistry

            tdir_str = os.environ.get("MOE_TRACE_DIR", "").strip()
            tdir = Path(tdir_str) if tdir_str else None
            state["http_registry"] = ShmRequestRegistry(tdir)
            pmode = os.environ.get("MOE_PROBE_MODE", "off").strip()
            if pmode in ("replay_non_moe", "replay_moe") and tdir is not None:
                state["http_bundle"] = ReplayBundleStore(tdir, load_moe=False)
        return state["http_registry"], state["http_bundle"]

    def _patch_openai_protocol(mod: Any) -> None:
        if getattr(mod, "_bench_patched", False):
            return
        from pydantic import BaseModel, ConfigDict

        base_cls = getattr(mod, "OpenAIBaseModel", None)
        if base_cls is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for obj in list(vars(mod).values()):
                    if isinstance(obj, type) and issubclass(obj, base_cls):
                        mc = dict(getattr(obj, "model_config", {}) or {})
                        if mc.get("extra") == "forbid":
                            mc["extra"] = "ignore"
                            obj.model_config = ConfigDict(**mc)
                for obj in list(vars(mod).values()):
                    if isinstance(obj, type) and issubclass(obj, BaseModel):
                        try:
                            obj.model_rebuild(force=True)
                        except Exception:
                            pass
        mod._bench_patched = True

    def _patch_reasoning_parser(mod: Any) -> None:
        r1_cls = getattr(mod, "DeepSeekR1Parser", None)
        if r1_cls is None or getattr(r1_cls, "_bench_patched", False):
            return
        try:
            from bench.model_profile import load_model_profile_from_env

            if load_model_profile_from_env().is_deepseek_v41:
                r1_cls._bench_patched = True
                return
        except Exception:
            pass
        _orig_init = r1_cls.__init__

        def _patched_init(
            self: Any,
            *,
            reasoning_at_start: bool = False,
            chat_template_kwargs: dict[str, Any] | None = None,
        ) -> None:
            if isinstance(chat_template_kwargs, dict) and (
                chat_template_kwargs.get("enable_thinking") is False
                or chat_template_kwargs.get("thinking") is False
            ):
                reasoning_at_start = False
            _orig_init(
                self,
                reasoning_at_start=reasoning_at_start,
                chat_template_kwargs=chat_template_kwargs,
            )

        r1_cls.__init__ = _patched_init
        r1_cls._bench_patched = True

    def _patch_mpi_session(mod: Any) -> None:
        if getattr(mod, "_bench_patched", False):
            return
        orig_prefixes = tuple(getattr(mod, "_FORWARDED_ENV_PREFIXES", ("TRTLLM", "TLLM")))
        mod._FORWARDED_ENV_PREFIXES = orig_prefixes + ("BENCH_", "MOE_", "AGENT_")
        orig_names = tuple(getattr(mod, "_FORWARDED_ENV_NAMES", ()))
        extra_names = tuple(k for k in _BENCH_WORKER_ENV_KEYS if k not in orig_names)
        mod._FORWARDED_ENV_NAMES = orig_names + extra_names

        pool_cls = getattr(mod, "MpiPoolSession", None)
        if pool_cls is not None and not getattr(pool_cls, "_bench_patched", False):
            _orig_start = pool_cls._start_mpi_pool

            def _patched_start_mpi_pool(self: Any) -> Any:
                captured_env = {
                    k: os.environ[k]
                    for k in _BENCH_WORKER_ENV_KEYS
                    if k in os.environ and os.environ[k] is not None
                }
                self._env_overrides = {**captured_env, **dict(self._env_overrides or {})}
                inject_code = (
                    "\nimport os as _bos, sys as _bsys\n"
                    f"_bos.environ.update({captured_env!r})\n"
                    f"for _bp in ({_REPO_ROOT!r}, {_SHIM_DIR!r}):\n"
                    "    if _bp not in _bsys.path:\n"
                    "        _bsys.path.insert(0, _bp)\n"
                    "import sitecustomize as _bsc\n"
                    "_bsc._install_trtllm_lazy_hooks()\n"
                )
                orig_wb = mod._WORKER_ENV_BOOTSTRAP
                mod._WORKER_ENV_BOOTSTRAP = orig_wb + inject_code
                try:
                    return _orig_start(self)
                finally:
                    mod._WORKER_ENV_BOOTSTRAP = orig_wb

            pool_cls._start_mpi_pool = _patched_start_mpi_pool
            pool_cls._bench_patched = True

        mod._bench_patched = True

    def _patch_openai_server(mod: Any) -> None:
        from bench.probes.shm_req_map import CURRENT_CANONICAL_RID, canonicalize_request_id

        srv_cls = getattr(mod, "OpenAIServer", None)
        if srv_cls is None or getattr(srv_cls, "_bench_patched", False):
            return

        _orig_reg_routes = srv_cls.register_routes

        def _patched_register_routes(self: Any, *args: Any, **kwargs: Any) -> Any:
            res = _orig_reg_routes(self, *args, **kwargs)
            app = getattr(self, "app", None)
            if app is not None and not getattr(app, "_bench_trt_asgi_patched", False):
                class _BenchTrtllmAsgiMiddleware:
                    def __init__(self, inner_app: Any) -> None:
                        self.app = inner_app

                    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
                        if scope.get("type") != "http":
                            await self.app(scope, receive, send)
                            return
                        if scope.get("path") == "/__bench_reset_cache" and scope.get("method") == "POST":
                            state["cache_epoch"] = int(state["cache_epoch"]) + 1
                            body = json.dumps(
                                {"ok": True, "cache_salt": f"bench_epoch_{state['cache_epoch']}"}
                            ).encode("utf-8")
                            await send(
                                {
                                    "type": "http.response.start",
                                    "status": 200,
                                    "headers": [(b"content-type", b"application/json")],
                                }
                            )
                            await send({"type": "http.response.body", "body": body})
                            return

                        x_rid: str | None = None
                        for hk, hv in scope.get("headers") or ():
                            if hk.lower() == b"x-request-id":
                                x_rid = hv.decode("latin-1", errors="replace").strip()
                                break
                        tok = CURRENT_CANONICAL_RID.set(canonicalize_request_id(x_rid))
                        try:
                            await self.app(scope, receive, send)
                        finally:
                            CURRENT_CANONICAL_RID.reset(tok)

                app.add_middleware(_BenchTrtllmAsgiMiddleware)
                app._bench_trt_asgi_patched = True
            return res

        srv_cls.register_routes = _patched_register_routes
        srv_cls._bench_patched = True

    def _patch_llm(mod: Any) -> None:
        llm_cls = getattr(mod, "LLM", None)
        if llm_cls is None or getattr(llm_cls, "_bench_patched", False):
            return

        _orig_ga = llm_cls.generate_async

        def _patched_llm_ga(self: Any, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("cache_salt") is None and int(state["cache_epoch"]) > 0:
                kwargs = dict(kwargs)
                kwargs["cache_salt"] = f"bench_epoch_{state['cache_epoch']}"
            return _orig_ga(self, *args, **kwargs)

        llm_cls.generate_async = _patched_llm_ga
        llm_cls._bench_patched = True

    def _patch_executor(mod: Any) -> None:
        from bench.probes.shm_req_map import CURRENT_CANONICAL_RID

        ex_cls = getattr(mod, "GenerationExecutor", None)
        if ex_cls is None or getattr(ex_cls, "_bench_patched", False):
            return

        _orig_ex_ga = ex_cls.generate_async
        probe_mode = os.environ.get("MOE_PROBE_MODE", "off").strip()

        def _patched_ex_ga(
            self: Any,
            prompt_token_ids: Any,
            sampling_params: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            reg, bundle = _get_http_helpers()
            cid = CURRENT_CANONICAL_RID.get()
            raw_ids = list(prompt_token_ids)
            if cid is None and bundle is not None and raw_ids:
                cid = bundle.pop_by_prompt_hash(raw_ids)

            # Execute-then-Override in override mode; live mode preserves real tokenized prompt_token_ids!
            if cid is not None and probe_mode in ("replay_non_moe", "replay_moe") and bundle is not None:
                prompt_replay_mode = os.environ.get("MOE_PROMPT_REPLAY_MODE", "override").strip().lower()
                exp_X, exp_Y, spec = bundle.get_turn_spec(cid)
                if prompt_replay_mode != "live" and exp_X is not None:
                    prompt_token_ids = list(exp_X)
                    postproc = kwargs.get("postproc_params")
                    if postproc is not None and hasattr(postproc, "postproc_args"):
                        postproc.postproc_args.num_prompt_tokens = len(exp_X)

                if (spec is not None or exp_Y is not None) and sampling_params is not None:
                    exp_c = int(
                        spec["completion_tokens"]
                        if (spec and "completion_tokens" in spec)
                        else (len(exp_Y) if exp_Y else 1)
                    )
                    exp_c = max(1, exp_c)
                    has_terminal_eos = bool(spec.get("stopped_by_eos", False)) if spec else False
                    if (
                        not has_terminal_eos
                        and exp_Y is not None
                        and len(exp_Y) >= exp_c >= 1
                        and exp_Y[exp_c - 1] in _get_stop_token_ids()
                        and all(t not in _get_stop_token_ids() for t in exp_Y[: exp_c - 1])
                    ):
                        has_terminal_eos = True

                    if has_terminal_eos:
                        w_len = int(spec.get("worker_sampled_len") or exp_c) if spec else len(exp_Y or ())
                        target_max = max(exp_c + 4, w_len + 2)
                        sampling_params.min_tokens = None
                        sampling_params.ignore_eos = False
                    else:
                        target_max = exp_c
                        sampling_params.min_tokens = None
                        sampling_params.ignore_eos = True
                        sampling_params.stop = None
                        sampling_params.stop_token_ids = None
                    if prompt_replay_mode == "live":
                        actual_len = len(raw_ids)
                        max_model_len = int(
                            getattr(getattr(self, "args", None), "max_seq_len", 0)
                            or getattr(self, "max_seq_len", 0)
                            or os.environ.get("BENCH_MAX_MODEL_LEN", "")
                            or DEFAULT_MAX_MODEL_LEN
                        )
                        target_max = _clamp_replay_max_tokens(target_max, actual_len, max_model_len)
                    sampling_params.max_tokens = target_max

            result = _orig_ex_ga(self, prompt_token_ids, sampling_params, *args, **kwargs)
            req_id = getattr(result, "id", None)
            if cid is not None and req_id is not None:
                reg.register(int(req_id), cid)
            return result

        # Pre-register client_id BEFORE submit() enqueues the request to MPI workers (eliminates TP>1 race)
        req_cls = getattr(mod, "GenerationRequest", None)
        if req_cls is not None and hasattr(req_cls, "set_id") and not getattr(req_cls, "_bench_set_id_patched", False):
            _orig_set_id = req_cls.set_id

            def _patched_set_id(self: Any, client_id: Any, *a: Any, **kw: Any) -> Any:
                cid = CURRENT_CANONICAL_RID.get()
                if cid is not None and client_id is not None:
                    try:
                        reg, _ = _get_http_helpers()
                        reg.register(int(client_id), cid)
                    except Exception:
                        pass
                return _orig_set_id(self, client_id, *a, **kw)

            req_cls.set_id = _patched_set_id
            req_cls._bench_set_id_patched = True

        ex_cls.generate_async = _patched_ex_ga
        ex_cls._bench_patched = True

    def _patch_routing(mod: Any) -> None:
        if getattr(mod, "_bench_patched", False):
            return

        for cls_name in (
            "RenormalizeMoeRoutingMethod",
            "RenormalizeNaiveMoeRoutingMethod",
            "DeepSeekV4MoeRoutingMethod",
            "DeepSeekV3MoeRoutingMethod",
        ):
            r_cls = getattr(mod, cls_name, None)
            if r_cls is None or "apply" not in r_cls.__dict__:
                continue

            def _make_wrapped_apply(orig_fn: Any) -> Any:
                def _wrapped_apply(self: Any, router_logits: Any, *a: Any, **kw: Any) -> Any:
                    topk_indices, topk_scales = orig_fn(self, router_logits, *a, **kw)
                    core = state.get("probe_core")
                    layer_idx = getattr(self, "_bench_layer_idx", None)
                    if (
                        core is not None
                        and core.probe_mode != "off"
                        and layer_idx is not None
                        and 0 <= int(layer_idx) < core.num_layers
                        and topk_indices is not None
                        and getattr(topk_indices, "ndim", 0) == 2
                        and int(topk_indices.shape[1]) == core.top_k
                    ):
                        topk_indices = core.record_or_replay_layer_topk(int(layer_idx), topk_indices)
                    return topk_indices, topk_scales

                return _wrapped_apply

            r_cls.apply = _make_wrapped_apply(r_cls.apply)
            if "apply_with_aux" in r_cls.__dict__:
                r_cls.apply_with_aux = _make_wrapped_apply(r_cls.apply_with_aux)

        mod._bench_patched = True

    def _patch_qwen3_next(mod: Any) -> None:
        sm_cls = getattr(mod, "Qwen3NextSparseMoeBlock", None)
        if sm_cls is None or getattr(sm_cls, "_bench_patched", False):
            return

        _orig_init = sm_cls.__init__

        def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
            _orig_init(self, *args, **kwargs)
            layer_idx = kwargs.get("layer_idx")
            if layer_idx is None and len(args) >= 3:
                layer_idx = args[2]
            experts = getattr(self, "experts", None)
            rm = getattr(experts, "routing_method", None)
            if rm is not None and layer_idx is not None:
                rm._bench_layer_idx = int(layer_idx)

        sm_cls.__init__ = _patched_init
        sm_cls._bench_patched = True

    def _req_orig_prompt(req: Any) -> list[int]:
        p_len = int(
            getattr(req, "py_orig_prompt_len", 0)
            or getattr(req, "orig_prompt_len", 0)
            or getattr(req, "py_prompt_len", 0)
            or getattr(req, "prompt_len", 0)
            or 0
        )
        toks = req.get_tokens(0)
        return list(toks[:p_len]) if p_len > 0 else list(toks)

    def _resolve_req_cid(core: Any, req: Any, *, admit: bool) -> str | None:
        rid_cids: dict[int, str] = state["rid_admitted_cids"]
        rid_plen: dict[int, int] = state["rid_orig_prompt_len"]
        rid = int(req.py_request_id)
        cid = rid_cids.get(rid)
        if cid is not None:
            return cid

        explicit_cid: str | None = None
        for cand_attr in ("py_client_id", "client_id"):
            cval = getattr(req, cand_attr, None)
            if cval is not None:
                explicit_cid = core.req_registry.resolve(int(cval))
                if explicit_cid is not None:
                    break
        if explicit_cid is None:
            explicit_cid = core.req_registry.resolve(rid)

        if admit:
            orig_p = _req_orig_prompt(req)
            cid = core.resolve_and_admit_request(rid, orig_p, explicit_canonical_rid=explicit_cid)
            if cid is not None:
                rid_cids[rid] = cid
                rid_plen[rid] = len(orig_p)
            return cid

        if explicit_cid is not None:
            rid_cids[rid] = explicit_cid
            return explicit_cid
        return None

    def _patch_decoder_runner(mod: Any) -> None:
        dr_cls = getattr(mod, "DecoderRunner", None)
        if dr_cls is None or getattr(dr_cls, "_bench_patched", False):
            return

        _orig_warmup = dr_cls.warmup
        _orig_fwd_dec = dr_cls._forward_decoder

        def _ensure_probe_core() -> Any:
            if state.get("probe_core") is None:
                import torch
                from bench.model_profile import load_model_profile_from_env
                from bench.probes.moe_probe_core import ZeroCopyMoEProbeCore

                profile = load_model_profile_from_env()
                try:
                    from tensorrt_llm._utils import mpi_rank, mpi_world_size

                    tp_rank = int(mpi_rank())
                    tp_size = int(mpi_world_size())
                except Exception:
                    tp_rank = int(os.environ.get("OMPI_COMM_WORLD_RANK", os.environ.get("RANK", "0")) or 0)
                    tp_size = int(os.environ.get("BENCH_TP_SIZE", "1") or 1)
                dev = f"cuda:{torch.cuda.current_device()}"
                core = ZeroCopyMoEProbeCore(
                    engine_name="trtllm",
                    device=dev,
                    num_layers=profile.num_moe_layers,
                    top_k=profile.top_k,
                    num_experts=profile.num_routed_experts,
                    pad_expert_mode="valid_template",
                    stop_token_ids=profile.stop_token_ids,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                )
                core.warmup_triton_kernels()
                state["probe_core"] = core
                print(
                    f"[BENCH_TRTLLM_WORKER] ZeroCopyMoEProbeCore active: mode={core.probe_mode} "
                    f"batch_trace={os.environ.get('AGENT_BATCH_TRACE', '')}",
                    flush=True,
                )
            return state["probe_core"]

        def _patched_warmup_clean(self: Any, resource_manager: Any, *args: Any, **kwargs: Any) -> Any:
            _ensure_probe_core()
            state["in_warmup"] = True
            try:
                return _orig_warmup(self, resource_manager, *args, **kwargs)
            finally:
                state["in_warmup"] = False

        def _patched_forward_decoder(
            self: Any,
            forward_inputs: Any,
            resource_manager: Any,
            *,
            is_dummy: bool,
        ) -> Any:
            core = _ensure_probe_core()
            if is_dummy or state.get("in_warmup", False):
                return _orig_fwd_dec(self, forward_inputs, resource_manager, is_dummy=is_dummy)

            rid_pos: dict[int, int] = state["rid_pos_cursor"]
            rid_plen: dict[int, int] = state["rid_orig_prompt_len"]
            step_meta: dict[str, Any] = {"before_ns": 0, "slices": []}
            _orig_mgb = self.make_graph_batch

            def _wrapped_make_graph_batch(*m_args: Any, **m_kwargs: Any) -> Any:
                graph_reqs, promoted_ids = _orig_mgb(*m_args, **m_kwargs)
                slices: list[tuple[str | None, int, int, int, int]] = []
                r_cursor = 0

                for req in graph_reqs.context_requests:
                    s_tok = max(0, int(req.context_chunk_size))
                    if not req.is_dummy and s_tok > 0:
                        rid = int(req.py_request_id)
                        cid = _resolve_req_cid(core, req, admit=True)
                        pos0 = int(req.context_current_position)
                        rid_pos[rid] = pos0 + s_tok
                        slices.append((cid, pos0, s_tok, r_cursor, r_cursor + s_tok))
                    r_cursor += s_tok

                for req in graph_reqs.generation_requests:
                    if not req.is_dummy:
                        rid = int(req.py_request_id)
                        cid = _resolve_req_cid(core, req, admit=True)
                        if rid in promoted_ids:
                            pos0 = int(req.context_current_position)
                        else:
                            pos0 = rid_pos.get(rid, rid_plen.get(rid, 0))
                        rid_pos[rid] = pos0 + 1
                        if cid is not None:
                            # Guard overlap scheduler's post-EOS discarded lookahead step
                            skip_overlap_tail = False
                            if core.probe_mode in ("replay_non_moe", "replay_moe"):
                                y_seq = core._replay_y_seqs.get(cid)
                                x_len = core._actual_prompt_lens.get(cid, core._prompt_lens_map.get(cid))
                                if y_seq is not None and x_len is not None and pos0 >= (x_len + len(y_seq)):
                                    skip_overlap_tail = True
                            if not skip_overlap_tail:
                                slices.append((cid, pos0, 1, r_cursor, r_cursor + 1))
                        else:
                            slices.append((None, pos0, 1, r_cursor, r_cursor + 1))
                    r_cursor += 1

                try:
                    env_pad = int(os.environ.get("TRTLLM_BENCH_CUDA_GRAPH_MAX_BS", "0") or 0)
                except ValueError:
                    env_pad = 0
                runner_bs = max(
                    int(getattr(self, "max_batch_size", 0) or 0),
                    int(getattr(getattr(self, "cuda_graph_runner", None), "max_batch_size", 0) or 0),
                )
                min_pad = max(env_pad, runner_bs) if (env_pad > 0 or runner_bs > 0) else 256
                eff_padded = min(core.max_rows, max(r_cursor, min_pad))
                step_meta["slices"] = slices
                step_meta["before_ns"] = core.on_step_begin(slices, r_cursor, num_padded=eff_padded)
                return graph_reqs, promoted_ids

            self.make_graph_batch = _wrapped_make_graph_batch
            try:
                out = _orig_fwd_dec(self, forward_inputs, resource_manager, is_dummy=is_dummy)
            finally:
                self.make_graph_batch = _orig_mgb

            if step_meta["slices"]:
                core.on_step_end(before_ns=step_meta["before_ns"], slices=step_meta["slices"])
            return out

        dr_cls.warmup = _patched_warmup_clean
        dr_cls._forward_decoder = _patched_forward_decoder
        dr_cls._bench_patched = True

    def _patch_sampler(mod: Any) -> None:
        ts_cls = getattr(mod, "TorchSampler", None)
        req_state_enum = getattr(mod, "LlmRequestState", None)
        if ts_cls is None or getattr(ts_cls, "_bench_patched", False):
            return

        _orig_proc = ts_cls._process_requests
        _orig_upd = ts_cls.update_requests

        def _patched_process_requests(
            self: Any,
            scheduled_requests: Any,
            model_outputs: Any,
            new_tokens_cuda: Any,
            num_context_logits_prefix_sum: Any,
        ) -> Any:
            core = state.get("probe_core")
            replay_active = bool(
                core is not None
                and not state.get("in_warmup", False)
                and core.probe_mode in ("replay_non_moe", "replay_moe")
                and hasattr(self, "_copy_to_host")
            )
            deferred_c2h: dict[int, tuple[tuple[Any, ...], dict[str, Any]]] = {}
            _orig_c2h = getattr(self, "_copy_to_host", None)
            if replay_active and _orig_c2h is not None:
                def _defer_c2h(*c_a: Any, **c_kw: Any) -> Any:
                    if c_a and getattr(c_a[0], "is_cuda", False):
                        tok_t = c_a[0]
                        deferred_c2h[id(tok_t)] = (c_a, c_kw)
                        return tok_t
                    return _orig_c2h(*c_a, **c_kw)

                self._copy_to_host = _defer_c2h
                try:
                    (
                        requests,
                        seq_slots_host,
                        seq_lens_host,
                        seq_slots_cuda,
                        seq_lens_cuda,
                        new_tokens_host,
                        single_step_greedy,
                    ) = _orig_proc(
                        self,
                        scheduled_requests,
                        model_outputs,
                        new_tokens_cuda,
                        num_context_logits_prefix_sum,
                    )
                finally:
                    self._copy_to_host = _orig_c2h
                # Materialize any non-output deferred host copy immediately.
                if id(seq_slots_host) in deferred_c2h:
                    ca, ckw = deferred_c2h.pop(id(seq_slots_host))
                    seq_slots_host = _orig_c2h(*ca, **ckw)
                if id(seq_lens_host) in deferred_c2h:
                    ca, ckw = deferred_c2h.pop(id(seq_lens_host))
                    seq_lens_host = _orig_c2h(*ca, **ckw)
            else:
                (
                    requests,
                    seq_slots_host,
                    seq_lens_host,
                    seq_slots_cuda,
                    seq_lens_cuda,
                    new_tokens_host,
                    single_step_greedy,
                ) = _orig_proc(
                    self,
                    scheduled_requests,
                    model_outputs,
                    new_tokens_cuda,
                    num_context_logits_prefix_sum,
                )

            if (
                core is None
                or state.get("in_warmup", False)
                or core.probe_mode not in ("replay_non_moe", "replay_moe")
                or not requests
            ):
                if _orig_c2h is not None and id(new_tokens_host) in deferred_c2h:
                    ca, ckw = deferred_c2h.pop(id(new_tokens_host))
                    new_tokens_host = _orig_c2h(*ca, **ckw)
                return (
                    requests,
                    seq_slots_host,
                    seq_lens_host,
                    seq_slots_cuda,
                    seq_lens_cuda,
                    new_tokens_host,
                    single_step_greedy,
                )

            gen_complete = getattr(req_state_enum, "GENERATION_COMPLETE", None)
            pending_overrun: dict[int, deque[tuple[str, int, int]]] = state["pending_overrun"]
            ov_slots: list[int] = []
            ov_vals: list[int] = []
            ov_meta: list[tuple[int, int, str, int]] = []
            for req in requests:
                if getattr(req, "is_dummy", False) or req.py_seq_slot is None:
                    continue
                if gen_complete is not None and getattr(req, "state", None) == gen_complete:
                    continue
                cid = _resolve_req_cid(core, req, admit=False)
                if cid is None:
                    continue
                y_seq = core._replay_y_seqs.get(cid)
                if not y_seq:
                    continue
                cur_idx = core._replay_y_cursor.get(cid, 0)
                if cur_idx < len(y_seq):
                    target_tok = int(y_seq[cur_idx])
                    core._replay_y_cursor[cid] = cur_idx + 1
                    ov_slots.append(int(req.py_seq_slot))
                    ov_vals.append(target_tok)
                    ov_meta.append((int(req.py_request_id), target_tok, cid, cur_idx))
                else:
                    core._replay_y_cursor[cid] = cur_idx + 1
                    req_id_i = int(req.py_request_id)
                    oq = pending_overrun.setdefault(req_id_i, deque())
                    if len(oq) >= 64:
                        oq.popleft()
                    oq.append((cid, cur_idx, len(y_seq)))

            if ov_vals:
                if hasattr(core, "stage_and_copy_token_overrides"):
                    slots_t, vals_t = core.stage_and_copy_token_overrides(
                        new_tokens_cuda.device,
                        new_tokens_cuda.dtype,
                        ov_slots,
                        ov_vals,
                    )
                else:
                    import torch

                    slots_t = torch.tensor(ov_slots, device=new_tokens_cuda.device, dtype=torch.int64)
                    vals_t = torch.tensor(ov_vals, device=new_tokens_cuda.device, dtype=new_tokens_cuda.dtype)
                new_tokens_cuda[0, :, 0].index_copy_(0, slots_t, vals_t)
                core.output_verified_count += len(ov_vals)
                pending_verify: dict[int, deque[tuple[int, str, int]]] = state["pending_override_verify"]
                for req_id_i, target_tok, cid, step_i in ov_meta:
                    q = pending_verify.setdefault(req_id_i, deque())
                    if len(q) >= 64:
                        q.popleft()
                    q.append((target_tok, cid, step_i))
                if _orig_c2h is not None:
                    new_tokens_host = _orig_c2h(
                        new_tokens_cuda[0, seq_slots_cuda, 0]
                        if single_step_greedy
                        else new_tokens_cuda
                    )
            elif _orig_c2h is not None and (
                id(new_tokens_host) in deferred_c2h or getattr(new_tokens_host, "is_cuda", False)
            ):
                if id(new_tokens_host) in deferred_c2h:
                    ca, ckw = deferred_c2h.pop(id(new_tokens_host))
                    new_tokens_host = _orig_c2h(*ca, **ckw)
                else:
                    new_tokens_host = _orig_c2h(new_tokens_host)

            return (
                requests,
                seq_slots_host,
                seq_lens_host,
                seq_slots_cuda,
                seq_lens_cuda,
                new_tokens_host,
                single_step_greedy,
            )

        def _patched_update_requests(
            self: Any,
            s_state: Any,
            resource_manager: Any = None,
        ) -> Any:
            core = state.get("probe_core")
            if (
                core is not None
                and not state.get("in_warmup", False)
                and s_state.requests
                and s_state.host is not None
            ):
                is_rec = bool(getattr(core, "_record_active", False) and getattr(core, "_recording_enabled", True))
                is_rep = bool(core.probe_mode in ("replay_non_moe", "replay_moe"))
                pending_verify: dict[int, deque[tuple[int, str, int]]] = state["pending_override_verify"]
                pending_overrun: dict[int, deque[tuple[str, int, int]]] = state["pending_overrun"]
                if is_rec or (is_rep and (pending_verify or pending_overrun)):
                    if s_state.sampler_event:
                        s_state.sampler_event.synchronize()
                    host_toks = s_state.host.new_tokens
                    is_1d = bool(s_state.host.single_step_greedy)
                    gen_complete = getattr(req_state_enum, "GENERATION_COMPLETE", None)
                    for idx_i, req in enumerate(s_state.requests):
                        if getattr(req, "is_dummy", False):
                            continue
                        if gen_complete is not None and getattr(req, "state", None) == gen_complete:
                            if is_rep:
                                req_id_i = int(req.py_request_id)
                                pending_verify.pop(req_id_i, None)
                                oq = pending_overrun.pop(req_id_i, None)
                                if oq:
                                    core.speculative_overrun_tokens = int(
                                        getattr(core, "speculative_overrun_tokens", 0)
                                    ) + len(oq)
                            continue
                        if req.py_seq_slot is None:
                            continue
                        val = int(host_toks[idx_i] if is_1d else host_toks[0, int(req.py_seq_slot), 0])
                        if is_rec:
                            cid = _resolve_req_cid(core, req, admit=False)
                            if cid is not None:
                                core._rec_Y.setdefault(cid, []).append(val)
                        elif is_rep:
                            req_id_i = int(req.py_request_id)
                            q = pending_verify.get(req_id_i)
                            if q:
                                exp_tok, cid, step_i = q.popleft()
                                if not q:
                                    pending_verify.pop(req_id_i, None)
                                if val != exp_tok:
                                    core.output_verified_count = max(0, int(core.output_verified_count) - 1)
                                    if len(core.output_token_drift_mismatches) < 100:
                                        core.output_token_drift_mismatches.append(
                                            {
                                                "base_id": cid,
                                                "step": step_i,
                                                "actual_token": val,
                                                "expected_token": exp_tok,
                                            }
                                        )
                            else:
                                oq = pending_overrun.get(req_id_i)
                                if oq:
                                    cid, step_i, exp_len = oq.popleft()
                                    if not oq:
                                        pending_overrun.pop(req_id_i, None)
                                    core.output_overrun_tokens = int(getattr(core, "output_overrun_tokens", 0)) + 1
                                    details = getattr(core, "output_overrun_details", None)
                                    if isinstance(details, list) and len(details) < 100:
                                        details.append(
                                            {"base_id": cid, "step": step_i, "expected_len": exp_len}
                                        )

            return _orig_upd(self, s_state, resource_manager)

        ts_cls._process_requests = _patched_process_requests
        ts_cls.update_requests = _patched_update_requests
        ts_cls._bench_patched = True

    def _patch_deepseekv4(mod: Any) -> None:
        moe_cls = getattr(mod, "DeepseekV4MoE", None)
        if moe_cls is None or getattr(moe_cls, "_bench_patched", False):
            return
        _orig_init = moe_cls.__init__

        def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
            _orig_init(self, *args, **kwargs)
            layer_idx = kwargs.get("layer_idx")
            if layer_idx is None:
                layer_idx = getattr(self, "layer_idx", None)
            if layer_idx is not None:
                for sub_attr in ("gate", "experts"):
                    sub = getattr(self, sub_attr, None)
                    rm = getattr(sub, "routing_method", None) if sub is not None else None
                    if rm is not None:
                        rm._bench_layer_idx = int(layer_idx)

        moe_cls.__init__ = _patched_init
        moe_cls._bench_patched = True

    dispatch = {
        "tensorrt_llm.serve.openai_protocol": _patch_openai_protocol,
        "tensorrt_llm.llmapi.reasoning_parser": _patch_reasoning_parser,
        "tensorrt_llm.llmapi.mpi_session": _patch_mpi_session,
        "tensorrt_llm.serve.openai_server": _patch_openai_server,
        "tensorrt_llm.llmapi.llm": _patch_llm,
        "tensorrt_llm.executor.executor": _patch_executor,
        "tensorrt_llm._torch.moe.fused_moe.routing": _patch_routing,
        "tensorrt_llm._torch.models.modeling_qwen3_next": _patch_qwen3_next,
        "tensorrt_llm._torch.models.modeling_deepseekv4": _patch_deepseekv4,
        "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner": _patch_decoder_runner,
        "tensorrt_llm._torch.pyexecutor.sampler.sampler": _patch_sampler,
    }

    class _PostImportFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
            if fullname not in target_modules or fullname in patched:
                return None
            patched.add(fullname)
            spec = None
            for finder in sys.meta_path:
                if finder is self:
                    continue
                find_spec_fn = getattr(finder, "find_spec", None)
                if find_spec_fn is not None:
                    spec = find_spec_fn(fullname, path, target)
                    if spec is not None:
                        break
            if spec is None or spec.loader is None:
                patched.discard(fullname)
                return None

            orig_loader = spec.loader
            orig_exec = getattr(orig_loader, "exec_module", None)
            if orig_exec is None:
                return spec

            def _exec_and_patch(module: Any) -> None:
                orig_exec(module)
                patch_fn = dispatch.get(fullname)
                if patch_fn is not None:
                    patch_fn(module)

            orig_loader.exec_module = _exec_and_patch  # type: ignore[method-assign]
            return spec

    sys.meta_path.insert(0, _PostImportFinder())


if os.environ.get("BENCH_TRTLLM_SHIM_ACTIVE") == "1":
    _install_trtllm_lazy_hooks()
