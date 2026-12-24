"""Non-intrusive SGLang 1.0.0 Runtime Shim (`sitecustomize.py`) for Live, Record & Replay.

Activated only when `BENCH_SGLANG_SHIM_ACTIVE=1`. Uses lazy `sys.meta_path` post-import
hooks so HTTP/Tokenizer processes never allocate GPU contexts, while the Scheduler/TpWorker
process hooks 40-layer MoE `TopK`, `TpModelWorker.forward_batch_generation`, and `ModelRunner.sample`
before CUDA Graph capture.
"""
from __future__ import annotations

import importlib.abc
import os
from pathlib import Path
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
    # Mirrors `bench.probes.moe_probe_core.clamp_replay_max_tokens` (avoids eager torch/triton import in HTTP proc).
    target = max(1, int(target_max))
    if actual_prompt_len > 0 and max_model_len > 0 and (actual_prompt_len + target) > max_model_len:
        return max(0, int(max_model_len) - int(actual_prompt_len))
    return target


def _install_sglang_lazy_hooks() -> None:
    target_modules = {
        "sglang.srt.server_args",
        "sglang.srt.models.qwen3_5",
        "sglang.srt.models.deepseek_v2",
        "sglang.srt.entrypoints.http_server",
        "sglang.srt.managers.tokenizer_manager",
        "sglang.srt.layers.moe.topk",
        "sglang.srt.model_executor.model_runner",
        "sglang.srt.managers.tp_worker",
    }
    patched: set[str] = set()
    state: dict[str, Any] = {
        "probe_core": None,
        "http_registry": None,
        "http_bundle": None,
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

    def _patch_http_server(mod: Any) -> None:
        from bench.probes.shm_req_map import CURRENT_CANONICAL_RID, canonicalize_request_id

        app = getattr(mod, "app", None)
        if app is None or getattr(app, "_bench_sglang_asgi_patched", False):
            return

        class _BenchSglangAsgiMiddleware:
            def __init__(self, inner_app: Any) -> None:
                self.app = inner_app

            async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
                if scope.get("type") != "http":
                    await self.app(scope, receive, send)
                    return
                # Route /health to SGLang's zero-GPU /ready endpoint so readiness polling
                # never generates dummy tokens or pollutes RadixCache / Prometheus counters.
                if scope.get("path") == "/health":
                    scope = dict(scope, path="/ready", raw_path=b"/ready")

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

        app.add_middleware(_BenchSglangAsgiMiddleware)
        app._bench_sglang_asgi_patched = True

    def _patch_tokenizer_manager(mod: Any) -> None:
        from bench.probes.shm_req_map import CURRENT_CANONICAL_RID, canonicalize_request_id

        tm_cls = getattr(mod, "TokenizerManager", None)
        if tm_cls is None or getattr(tm_cls, "_bench_patched", False):
            return

        _orig_init_req_state = tm_cls._init_req_state
        _orig_create = tm_cls._create_tokenized_object
        probe_mode = os.environ.get("MOE_PROBE_MODE", "off").strip()

        def _patched_init_req_state(self: Any, obj: Any, request: Any = None, *args: Any, **kwargs: Any) -> Any:
            reg, _ = _get_http_helpers()
            x_rid: str | None = None
            if request is not None and hasattr(request, "headers"):
                x_rid = request.headers.get("x-request-id")
            cid = canonicalize_request_id(x_rid) or CURRENT_CANONICAL_RID.get()
            if cid is not None:
                try:
                    obj._bench_canonical_rid = cid
                except Exception:
                    pass
                rid_val = getattr(obj, "rid", None)
                if isinstance(rid_val, str):
                    reg.register(rid_val, cid)
                elif isinstance(rid_val, list):
                    for r_item in rid_val:
                        if isinstance(r_item, str):
                            reg.register(r_item, cid)
            return _orig_init_req_state(self, obj, request, *args, **kwargs)

        def _patched_create_tokenized_object(
            self: Any,
            obj: Any,
            input_text: str,
            input_ids: list[int] | None,
            input_embeds: Any = None,
            mm_inputs: Any = None,
            token_type_ids: list[int] | None = None,
        ) -> Any:
            reg, bundle = _get_http_helpers()
            rid_val = getattr(obj, "rid", None)
            cid = (
                getattr(obj, "_bench_canonical_rid", None)
                or CURRENT_CANONICAL_RID.get()
                or (reg.resolve(rid_val) if isinstance(rid_val, str) else None)
            )
            if cid is None and bundle is not None and input_ids:
                cid = bundle.pop_by_prompt_hash(list(input_ids))

            if cid is not None and isinstance(rid_val, str):
                reg.register(rid_val, cid)

            if (
                cid is not None
                and probe_mode in ("replay_non_moe", "replay_moe")
                and bundle is not None
                and hasattr(obj, "sampling_params")
            ):
                prompt_replay_mode = os.environ.get("MOE_PROMPT_REPLAY_MODE", "override").strip().lower()
                exp_X, exp_Y, spec = bundle.get_turn_spec(cid)
                # Execute-then-Override in override mode; live mode preserves real tokenized input_ids!
                if prompt_replay_mode != "live" and exp_X is not None and input_ids is not None:
                    if list(input_ids) != exp_X:
                        # Only override if chat-template minor formatting differed; worker verifies X_r
                        input_ids = list(exp_X)

                if spec is not None or exp_Y is not None:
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

                    sp_dict = dict(obj.sampling_params or {})
                    if has_terminal_eos:
                        w_len = int(spec.get("worker_sampled_len") or exp_c) if spec else len(exp_Y or ())
                        target_max = max(exp_c + 4, w_len + 2)
                        sp_dict["min_new_tokens"] = 0
                        sp_dict["ignore_eos"] = False
                    else:
                        target_max = exp_c
                        sp_dict["min_new_tokens"] = 0
                        sp_dict["ignore_eos"] = True
                        sp_dict["stop"] = []
                        sp_dict["stop_token_ids"] = []
                    if prompt_replay_mode == "live" and input_ids is not None:
                        max_model_len = int(
                            getattr(getattr(self, "model_config", None), "context_len", 0)
                            or getattr(getattr(self, "server_args", None), "context_length", 0)
                            or os.environ.get("BENCH_MAX_MODEL_LEN", "")
                            or DEFAULT_MAX_MODEL_LEN
                        )
                        target_max = _clamp_replay_max_tokens(target_max, len(input_ids), max_model_len)
                    sp_dict["max_new_tokens"] = target_max
                    obj.sampling_params = sp_dict

            return _orig_create(
                self,
                obj,
                input_text,
                input_ids,
                input_embeds=input_embeds,
                mm_inputs=mm_inputs,
                token_type_ids=token_type_ids,
            )

        tm_cls._init_req_state = _patched_init_req_state
        tm_cls._create_tokenized_object = _patched_create_tokenized_object
        tm_cls._bench_patched = True

    def _patch_topk(mod: Any) -> None:
        topk_cls = getattr(mod, "TopK", None)
        std_cls = getattr(mod, "StandardTopKOutput", None)
        std_packed_cls = getattr(mod, "StandardTopKOutputPacked", None)
        byp_cls = getattr(mod, "BypassedTopKOutput", None)
        packed_cls = getattr(mod, "PackedTopKOutput", None)
        if topk_cls is None or getattr(topk_cls, "_bench_patched", False):
            return

        def _wrap_topk_method(orig_fn: Any) -> Any:
            def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
                out = orig_fn(self, *args, **kwargs)
                core = state.get("probe_core")
                if core is None or core.probe_mode == "off":
                    return out
                layer_id = getattr(self, "layer_id", None)
                if layer_id is None:
                    layer_id = getattr(getattr(self, "topk_config", None), "layer_id", None)
                if layer_id is None or not (0 <= int(layer_id) < core.num_layers):
                    return out
                if byp_cls is not None and isinstance(out, byp_cls):
                    out = out.to_standard(layer_id=int(layer_id))
                if packed_cls is not None and isinstance(out, packed_cls):
                    p_ids = out.packed_topk_ids
                    if p_ids is None or p_ids.ndim != 2 or p_ids.shape[1] < core.top_k:
                        return out
                    import torch

                    routed_ids = ((p_ids[:, : core.top_k] >> 16) & 0xFFFF).to(torch.int32)
                    hooked_ids = core.record_or_replay_layer_topk(int(layer_id), routed_ids)
                    if hooked_ids is routed_ids:
                        return out
                    repacked_routed = ((hooked_ids.to(torch.int32) & 0xFFFF) << 16) | (
                        p_ids[:, : core.top_k] & 0xFFFF
                    )
                    if p_ids.shape[1] > core.top_k:
                        new_packed = torch.cat([repacked_routed, p_ids[:, core.top_k :]], dim=-1)
                    else:
                        new_packed = repacked_routed
                    return packed_cls(new_packed, out.router_logits)
                t_ids = getattr(out, "topk_ids", None)
                if t_ids is None or t_ids.ndim != 2 or t_ids.shape[1] < core.top_k:
                    return out
                routed_ids = t_ids[:, : core.top_k]
                hooked_ids = core.record_or_replay_layer_topk(int(layer_id), routed_ids)
                if hooked_ids is routed_ids:
                    return out
                if t_ids.shape[1] > core.top_k:
                    import torch

                    new_full_ids = torch.cat([hooked_ids, t_ids[:, core.top_k :]], dim=-1)
                else:
                    new_full_ids = hooked_ids
                if std_packed_cls is not None and isinstance(out, std_packed_cls):
                    import torch

                    new_packed = ((new_full_ids.to(torch.int32) & 0xFFFF) << 16) | (
                        out.packed_topk_ids & 0xFFFF
                    )
                    return std_packed_cls(out.topk_weights, new_full_ids, out.router_logits, new_packed)
                if std_cls is not None:
                    return std_cls(out.topk_weights, new_full_ids, out.router_logits)
                return out

            return _wrapped

        if hasattr(topk_cls, "forward_cuda"):
            topk_cls.forward_cuda = _wrap_topk_method(topk_cls.forward_cuda)
        if hasattr(topk_cls, "forward_native"):
            topk_cls.forward_native = _wrap_topk_method(topk_cls.forward_native)
        topk_cls._bench_patched = True

    def _patch_model_runner(mod: Any) -> None:
        mr_cls = getattr(mod, "ModelRunner", None)
        if mr_cls is None or getattr(mr_cls, "_bench_patched", False):
            return

        _orig_init = mr_cls.initialize
        _orig_sample = mr_cls.sample

        def _patched_initialize(self: Any, *args: Any, **kwargs: Any) -> Any:
            res = _orig_init(self, *args, **kwargs)
            if not getattr(self, "is_draft_worker", False) and state.get("probe_core") is None:
                import torch
                from bench.model_profile import load_model_profile_from_env
                from bench.probes.moe_probe_core import ZeroCopyMoEProbeCore

                profile = load_model_profile_from_env()
                try:
                    from sglang.srt.distributed import (
                        get_tensor_model_parallel_rank,
                        get_tensor_model_parallel_world_size,
                    )

                    tp_rank = int(get_tensor_model_parallel_rank())
                    tp_size = int(get_tensor_model_parallel_world_size())
                except Exception:
                    tp_rank = int(getattr(self, "tp_rank", getattr(self, "gpu_id", 0)) or 0)
                    tp_size = int(getattr(self, "tp_size", int(os.environ.get("BENCH_TP_SIZE", "1"))) or 1)
                dev = getattr(self, "device", None)
                if dev is None or str(dev) == "cuda":
                    dev = f"cuda:{torch.cuda.current_device()}"
                core = ZeroCopyMoEProbeCore(
                    engine_name="sglang",
                    device=dev,
                    num_layers=profile.num_moe_layers,
                    top_k=profile.top_k,
                    num_experts=profile.num_routed_experts,
                    stop_token_ids=profile.stop_token_ids,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                )
                core.warmup_triton_kernels()
                state["probe_core"] = core
            return res

        def _patched_sample(self: Any, logits_output: Any, forward_batch: Any, *args: Any, **kwargs: Any) -> Any:
            next_token_ids = _orig_sample(self, logits_output, forward_batch, *args, **kwargs)
            core = state.get("probe_core")
            sample_cids = getattr(forward_batch, "_bench_sample_cids", None)
            if core is not None and sample_cids:
                next_token_ids = core.apply_sampled_tokens_hook(sample_cids, next_token_ids)
            return next_token_ids

        mr_cls.initialize = _patched_initialize
        mr_cls.sample = _patched_sample
        mr_cls._bench_patched = True

    def _patch_tp_worker(mod: Any) -> None:
        tpw_cls = getattr(mod, "TpModelWorker", None)
        if tpw_cls is None or getattr(tpw_cls, "_bench_patched", False):
            return

        from sglang.srt.model_executor.runner import get_is_capture_mode

        _orig_fbg = tpw_cls.forward_batch_generation
        req_admitted_cids: dict[str, str] = {}

        def _patched_forward_batch_generation(
            self: Any,
            batch: Any,
            forward_batch: Any = None,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            core = state.get("probe_core")
            if core is None or batch is None or get_is_capture_mode():
                return _orig_fbg(self, batch, forward_batch, *args, **kwargs)

            reqs = getattr(batch, "reqs", None) or []
            if not reqs:
                return _orig_fbg(self, batch, forward_batch, *args, **kwargs)

            is_decode = bool(batch.forward_mode.is_decode())
            if batch.forward_mode.is_idle():
                return _orig_fbg(self, batch, forward_batch, *args, **kwargs)

            slices: list[tuple[str | None, int, int, int, int]] = []
            sample_cids: list[str | None] = []
            r_cursor = 0

            if is_decode:
                seq_lens_list = (
                    batch.seq_lens_cpu.tolist()
                    if getattr(batch, "seq_lens_cpu", None) is not None
                    else [len(r.origin_input_ids) + len(r.output_ids) for r in reqs]
                )
                for idx_i, req in enumerate(reqs):
                    rid = str(req.rid)
                    cid = req_admitted_cids.get(rid)
                    if cid is None:
                        cid = core.resolve_and_admit_request(rid, list(req.origin_input_ids))
                        if cid is not None:
                            req_admitted_cids[rid] = cid
                    pos0 = max(0, int(seq_lens_list[idx_i]) - 1)
                    slices.append((cid, pos0, 1, r_cursor, r_cursor + 1))
                    sample_cids.append(cid)
                    r_cursor += 1
            else:
                # EXTEND or MIXED chunked prefill
                prefix_lens = getattr(batch, "prefix_lens", None) or [int(r.prefix_len) for r in reqs]
                extend_lens = getattr(batch, "extend_lens", None) or [int(r.extend_len) for r in reqs]
                dec_req_ids = {id(r) for r in (getattr(batch, "decoding_reqs", None) or ())}

                for idx_i, req in enumerate(reqs):
                    rid = str(req.rid)
                    pos0 = int(prefix_lens[idx_i])
                    s_tok = int(extend_lens[idx_i])
                    cid = req_admitted_cids.get(rid)
                    if cid is None:
                        cid = core.resolve_and_admit_request(rid, list(req.origin_input_ids))
                        if cid is not None:
                            req_admitted_cids[rid] = cid

                    if s_tok > 0:
                        slices.append((cid, pos0, s_tok, r_cursor, r_cursor + s_tok))

                    full_fill_len = len(getattr(req, "full_untruncated_fill_ids", req.origin_input_ids))
                    is_final_chunk = (id(req) in dec_req_ids) or ((pos0 + s_tok) >= full_fill_len)
                    sample_cids.append(cid if is_final_chunk else None)
                    r_cursor += max(0, s_tok)

            # Bind sample_cids & stage MoE buffer once ForwardBatch is available so we observe exact
            # padded batch size (`fb.input_ids.shape[0]`) for both decode and prefill CUDA graphs,
            # plus any configured `SGLANG_BENCH_CUDA_GRAPH_MAX_BS` / `server_args.cuda_graph_max_bs*`.
            try:
                env_min_pad = int(os.environ.get("SGLANG_BENCH_CUDA_GRAPH_MAX_BS", "0") or 0)
            except ValueError:
                env_min_pad = 0
            mr = self.model_runner
            sa = getattr(mr, "server_args", None)
            sa_pad = max(
                int(getattr(sa, "cuda_graph_max_bs", 0) or 0) if sa is not None else 0,
                int(getattr(sa, "cuda_graph_max_bs_decode", 0) or 0) if sa is not None else 0,
                int(getattr(sa, "cuda_graph_max_bs_prefill", 0) or 0) if sa is not None else 0,
            )
            base_min_pad = max(env_min_pad, sa_pad) if (env_min_pad > 0 or sa_pad > 0) else 256
            step_state: dict[str, Any] = {"started": False, "before_ns": 0}
            _orig_mr_fwd = mr.forward

            def _wrapped_mr_fwd(fb: Any, *f_args: Any, **f_kwargs: Any) -> Any:
                fb._bench_sample_cids = sample_cids
                if not step_state["started"]:
                    actual_bs = 0
                    inp_ids = getattr(fb, "input_ids", None)
                    if inp_ids is not None and getattr(inp_ids, "ndim", 0) >= 1:
                        actual_bs = int(inp_ids.shape[0])
                    eff_padded = min(core.max_rows, max(r_cursor, actual_bs, base_min_pad))
                    step_state["before_ns"] = core.on_step_begin(slices, r_cursor, num_padded=eff_padded)
                    step_state["started"] = True
                return _orig_mr_fwd(fb, *f_args, **f_kwargs)

            mr.forward = _wrapped_mr_fwd
            try:
                out = _orig_fbg(self, batch, forward_batch, *args, **kwargs)
            finally:
                mr.forward = _orig_mr_fwd

            if step_state["started"]:
                core.on_step_end(before_ns=step_state["before_ns"], slices=slices)
            return out

        tpw_cls.forward_batch_generation = _patched_forward_batch_generation
        tpw_cls._bench_patched = True

    def _patch_server_args(mod: Any) -> None:
        sa_cls = getattr(mod, "ServerArgs", None)
        if sa_cls is None:
            return
        cur = tuple(getattr(sa_cls, "LANGUAGE_MODEL_ONLY_ARCHITECTURES", ()))
        extra = tuple(
            a
            for a in (
                "Qwen3_5MoeForConditionalGeneration",
                "Qwen3_5ForConditionalGeneration",
                "Qwen4MoeForConditionalGeneration",
                "Qwen4ExpForConditionalGeneration",
                "Qwen4ForConditionalGeneration",
                "DeepseekV4ForCausalLM",
                "DeepseekV41ForCausalLM",
            )
            if a not in cur
        )
        if extra:
            sa_cls.LANGUAGE_MODEL_ONLY_ARCHITECTURES = cur + extra

    def _patch_qwen3_5(mod: Any) -> None:
        cls = getattr(mod, "Qwen3_5MoeForConditionalGeneration", None)
        if cls is None or getattr(cls, "_bench_lmo_patched", False):
            return
        _orig_lw = cls.load_weights

        def _patched_lw(self: Any, weights: Any) -> Any:
            if getattr(self, "language_model_only", False) or getattr(self, "visual", None) is None:
                weights = ((n, w) for n, w in weights if "visual" not in n)
            return _orig_lw(self, weights)

        cls.load_weights = _patched_lw
        cls._bench_lmo_patched = True

    def _patch_deepseek_v2(mod: Any) -> None:
        moe_cls = getattr(mod, "DeepseekV2MoE", None)
        if moe_cls is None or getattr(moe_cls, "_bench_dsv41_patched", False):
            return
        _orig_init = moe_cls.__init__

        def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
            _orig_init(self, *args, **kwargs)
            lid = getattr(self, "layer_id", kwargs.get("layer_id"))
            topk_obj = getattr(self, "topk", None)
            if topk_obj is not None and lid is not None:
                topk_obj.layer_id = int(lid)

        moe_cls.__init__ = _patched_init
        moe_cls._bench_dsv41_patched = True

    dispatch = {
        "sglang.srt.server_args": _patch_server_args,
        "sglang.srt.models.qwen3_5": _patch_qwen3_5,
        "sglang.srt.models.deepseek_v2": _patch_deepseek_v2,
        "sglang.srt.entrypoints.http_server": _patch_http_server,
        "sglang.srt.managers.tokenizer_manager": _patch_tokenizer_manager,
        "sglang.srt.layers.moe.topk": _patch_topk,
        "sglang.srt.model_executor.model_runner": _patch_model_runner,
        "sglang.srt.managers.tp_worker": _patch_tp_worker,
    }

    class _PostImportFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
            if fullname not in target_modules or fullname in patched:
                return None
            patched.add(fullname)
            # Find real spec using remaining meta_path finders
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


if os.environ.get("BENCH_SGLANG_SHIM_ACTIVE") == "1":
    _install_sglang_lazy_hooks()
