"""Non-intrusive LMDeploy 0.18.0 PyTorchEngine Runtime Shim (`sitecustomize.py`).

Activated only when `BENCH_LMDEPLOY_SHIM_ACTIVE=1`. Hooks:
  1. `lmdeploy.serve.openai.api_server`: `X-Request-Id` ASGI capture + `POST /__bench_reset_cache`.
  2. `lmdeploy.serve.core.async_engine`: `AsyncEngine.preprocess` for `session_id -> canonical_rid`
     mapping, `Execute-then-Override` of `input_ids`, and exact `gen_config` output length control.
  3. `lmdeploy.pytorch.models.qwen3_5_moe`: `Qwen3_5MoeSparseMoeBlock.forward` 40-layer MoE top-8
     record/replay (`ZeroCopyMoEProbeCore` with `pad_expert_mode="valid_template"`).
  4. `lmdeploy.pytorch.engine.inputs_maker` + `lmdeploy.pytorch.engine.model_agent.agent`:
     zero-sync step slice tracking, `gpu-worker-steps.jsonl` emission, and post-sampler `Y_r` hook.
"""
from __future__ import annotations

import importlib.abc
import json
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


def _install_lmdeploy_lazy_hooks() -> None:
    target_modules = {
        "lmdeploy.serve.openai.api_server",
        "lmdeploy.serve.core.async_engine",
        "lmdeploy.pytorch.models.qwen3_5_moe",
        "lmdeploy.pytorch.engine.inputs_maker",
        "lmdeploy.pytorch.engine.model_agent.agent",
    }
    patched: set[str] = set()
    state: dict[str, Any] = {
        "probe_core": None,
        "http_registry": None,
        "http_bundle": None,
        "server_context": None,
        "in_warmup": False,
        "sid_admitted_cids": {},
        "sid_pos_cursor": {},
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

    def _patch_api_server(mod: Any) -> None:
        from bench.probes.shm_req_map import CURRENT_CANONICAL_RID, canonicalize_request_id

        if getattr(mod, "_bench_patched", False):
            return

        _orig_mount_metrics = getattr(mod, "mount_metrics", None)
        _orig_create_lifespan = getattr(mod, "create_lifespan_handler", None)

        if _orig_create_lifespan is not None:
            def _patched_create_lifespan(backend_config: Any, async_engine: Any, context: Any, *a: Any, **kw: Any) -> Any:
                state["server_context"] = context
                try:
                    eng = getattr(async_engine, "engine", None)
                    ccfg = getattr(eng, "cache_config", None)
                    if ccfg is not None:
                        n_blk = int(getattr(ccfg, "num_gpu_blocks", 0) or 0)
                        b_sz = int(getattr(ccfg, "block_size", 64) or 64)
                        kv_tok = n_blk * b_sz
                        kv_gib = None
                        ma = getattr(getattr(eng, "executor", None), "model_agent", None)
                        plan = getattr(ma, "block_cache_plan", None)
                        if plan is not None and getattr(plan, "logical_block_nbytes", None):
                            kv_gib = round((n_blk * int(plan.logical_block_nbytes)) / (1024**3), 2)
                        gib_str = f" kv_gib={kv_gib}" if kv_gib is not None else ""
                        print(
                            f"[BENCH_LMDEPLOY_KV] num_gpu_blocks={n_blk} block_size={b_sz} kv_tokens={kv_tok}{gib_str}",
                            flush=True,
                        )
                except Exception:
                    pass
                return _orig_create_lifespan(backend_config, async_engine, context, *a, **kw)

            mod.create_lifespan_handler = _patched_create_lifespan

        if _orig_mount_metrics is not None:
            def _patched_mount_metrics(app: Any, backend_config: Any, *a: Any, **kw: Any) -> Any:
                res = _orig_mount_metrics(app, backend_config, *a, **kw)
                if not getattr(app, "_bench_lmd_asgi_patched", False):
                    class _BenchLmdeployAsgiMiddleware:
                        def __init__(self, inner_app: Any) -> None:
                            self.app = inner_app

                        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
                            if scope.get("type") != "http":
                                await self.app(scope, receive, send)
                                return
                            if scope.get("path") == "/__bench_reset_cache" and scope.get("method") == "POST":
                                evicted = 0
                                try:
                                    ctx = state.get("server_context")
                                    eng = getattr(getattr(ctx, "async_engine", None), "engine", None)
                                    sched = getattr(eng, "scheduler", None)
                                    trie = getattr(sched, "block_trie", None)
                                    if trie is None:
                                        body = json.dumps(
                                            {"ok": False, "error": "block_trie is None (prefix cache unavailable)"}
                                        ).encode("utf-8")
                                        await send({"type": "http.response.start", "status": 500, "headers": [(b"content-type", b"application/json")]})
                                        await send({"type": "http.response.body", "body": body})
                                        return
                                    evicted = int(trie.evict(10_000_000) or 0)
                                    if hasattr(trie, "stats") and hasattr(trie.stats, "reset"):
                                        trie.stats.reset()
                                    state["sid_admitted_cids"].clear()
                                    state["sid_pos_cursor"].clear()
                                except Exception as exc:
                                    body = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                                    await send({"type": "http.response.start", "status": 500, "headers": [(b"content-type", b"application/json")]})
                                    await send({"type": "http.response.body", "body": body})
                                    return
                                body = json.dumps({"ok": True, "evicted_blocks": evicted}).encode("utf-8")
                                await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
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

                    app.add_middleware(_BenchLmdeployAsgiMiddleware)
                    app._bench_lmd_asgi_patched = True
                return res

            mod.mount_metrics = _patched_mount_metrics

        mod._bench_patched = True

    def _patch_async_engine(mod: Any) -> None:
        from bench.probes.shm_req_map import CURRENT_CANONICAL_RID

        ae_cls = getattr(mod, "AsyncEngine", None)
        if ae_cls is None or getattr(ae_cls, "_bench_patched", False):
            return

        _orig_preprocess = ae_cls.preprocess
        probe_mode = os.environ.get("MOE_PROBE_MODE", "off").strip()

        async def _patched_preprocess(self: Any, *args: Any, **kwargs: Any) -> Any:
            cid = CURRENT_CANONICAL_RID.get()
            prep = await _orig_preprocess(self, *args, **kwargs)
            reg, bundle = _get_http_helpers()

            raw_ids = list(prep.inputs.get("input_ids") or [])
            if cid is None and bundle is not None and raw_ids:
                cid = bundle.pop_by_prompt_hash(raw_ids)

            sid = getattr(getattr(prep, "session", None), "session_id", None)
            if sid is not None:
                state["sid_admitted_cids"].pop(sid, None)
                state["sid_pos_cursor"].pop(sid, None)
            if cid is not None and sid is not None:
                reg.register(sid, cid)

            if cid is not None and probe_mode in ("replay_non_moe", "replay_moe") and bundle is not None:
                prompt_replay_mode = os.environ.get("MOE_PROMPT_REPLAY_MODE", "override").strip().lower()
                exp_X, exp_Y, spec = bundle.get_turn_spec(cid)
                # Execute-then-Override in override mode; live mode preserves real tokenized actual_X!
                if prompt_replay_mode != "live" and exp_X is not None:
                    prep.inputs["input_ids"] = list(exp_X)
                    prep.input_token_len = len(exp_X)

                if (spec is not None or exp_Y is not None) and getattr(prep, "gen_config", None) is not None:
                    gcfg = prep.gen_config
                    exp_c = int(
                        spec["completion_tokens"]
                        if (spec and "completion_tokens" in spec)
                        else (len(exp_Y) if exp_Y else 1)
                    )
                    exp_c = max(1, exp_c)
                    stop_ids = _get_stop_token_ids()
                    has_terminal_eos = bool(spec.get("stopped_by_eos", False)) if spec else False
                    if (
                        not has_terminal_eos
                        and exp_Y is not None
                        and len(exp_Y) >= exp_c >= 1
                        and exp_Y[exp_c - 1] in stop_ids
                        and all(t not in stop_ids for t in exp_Y[: exp_c - 1])
                    ):
                        has_terminal_eos = True

                    if has_terminal_eos:
                        w_len = int(spec.get("worker_sampled_len") or exp_c) if spec else len(exp_Y or ())
                        target_max = max(exp_c + 4, w_len + 2)
                        gcfg.min_new_tokens = 0
                        gcfg.ignore_eos = False
                    else:
                        target_max = exp_c
                        gcfg.min_new_tokens = 0
                        gcfg.ignore_eos = True
                        gcfg.stop_words = None
                        gcfg.stop_token_ids = None
                    if prompt_replay_mode == "live":
                        actual_len = int(
                            getattr(prep, "input_token_len", 0)
                            or len(prep.inputs.get("input_ids") or raw_ids)
                        )
                        max_model_len = int(
                            getattr(getattr(self, "backend_config", None), "session_len", 0)
                            or getattr(getattr(self, "engine", None), "session_len", 0)
                            or os.environ.get("BENCH_MAX_MODEL_LEN", "")
                            or DEFAULT_MAX_MODEL_LEN
                        )
                        target_max = _clamp_replay_max_tokens(target_max, actual_len, max_model_len)
                    gcfg.max_new_tokens = target_max
            return prep

        ae_cls.preprocess = _patched_preprocess
        ae_cls._bench_patched = True

    def _patch_qwen3_5_moe(mod: Any) -> None:
        blk_cls = getattr(mod, "Qwen3_5MoeSparseMoeBlock", None)
        if blk_cls is None or getattr(blk_cls, "_bench_patched", False):
            return

        def _patched_moe_forward(
            self: Any,
            hidden_states: Any,
            all_routed_experts: Any = None,
        ) -> Any:
            batch_size, sequence_length, hidden_dim = hidden_states.shape
            flat_hidden = hidden_states.reshape(-1, hidden_dim)
            _, topk_weights, topk_ids = self.gate(flat_hidden)
            core = state.get("probe_core")
            if core is not None and core.probe_mode != "off" and 0 <= int(self.layer_idx) < core.num_layers:
                topk_ids = core.record_or_replay_layer_topk(int(self.layer_idx), topk_ids)
            if all_routed_experts is not None:
                all_routed_experts[:, self.layer_idx, :] = topk_ids
            out_states = self.experts(flat_hidden, topk_weights, topk_ids)
            shared_states = self.shared_expert(flat_hidden)
            shared_states = self.shared_expert_gate(flat_hidden).sigmoid() * shared_states
            out_states += shared_states
            out_states = out_states.reshape(batch_size, sequence_length, -1)
            out_states = self.moe_all_reduce(out_states)
            return out_states

        blk_cls.forward = _patched_moe_forward
        blk_cls._bench_patched = True

    def _patch_inputs_maker(mod: Any) -> None:
        im_cls = getattr(mod, "InputsMakerAsync", None)
        if im_cls is None or getattr(im_cls, "_bench_patched", False):
            return

        _orig_make = im_cls._make_forward_inputs

        def _patched_make_forward_inputs(self: Any, prefill: bool, enable_empty: bool = False) -> Any:
            payload = _orig_make(self, prefill, enable_empty)
            if payload is None or not isinstance(payload, dict):
                return payload
            running = payload.get("running") or []
            inp = payload.get("inputs")
            if not running:
                return payload

            admitted_cids: dict[Any, str] = state["sid_admitted_cids"]
            if inp is not None and not getattr(inp, "is_dummy", False):
                hist_list = inp.history_lengths.tolist()
                seq_list = inp.seq_length.tolist()
                is_final_chunk = not (bool(getattr(inp, "is_chunk", False)) and not bool(getattr(inp, "is_last_chunk", True)))
                specs = []
                for i, seq in enumerate(running):
                    sid = seq.session_id
                    if sid in admitted_cids:
                        orig_X = None
                    else:
                        out_start = int(getattr(seq, "output_start_pos", 0) or 0)
                        h_cache = seq.history_cache
                        orig_end = out_start if out_start > 0 else len(h_cache)
                        orig_X = h_cache[:orig_end].tolist()
                    specs.append((sid, orig_X, int(hist_list[i]), int(seq_list[i]), is_final_chunk))
                payload["_bench_seq_specs"] = ("prefill", specs)
            elif inp is None and payload.get("delta") is not None:
                specs = []
                for seq in running:
                    sid = seq.session_id
                    if sid in admitted_cids:
                        orig_X = None
                    else:
                        out_start = int(getattr(seq, "output_start_pos", 0) or 0)
                        h_cache = seq.history_cache
                        orig_end = out_start if out_start > 0 else len(h_cache)
                        orig_X = h_cache[:orig_end].tolist()
                    specs.append((sid, orig_X, -1, 1, True))
                payload["_bench_seq_specs"] = ("decode", specs)
            return payload

        im_cls._make_forward_inputs = _patched_make_forward_inputs
        im_cls._bench_patched = True

    def _patch_model_agent(mod: Any) -> None:
        ma_cls = getattr(mod, "BaseModelAgent", None)
        if ma_cls is None or getattr(ma_cls, "_bench_patched", False):
            return

        _orig_bgr = ma_cls.build_graph_runner
        _orig_warmup = ma_cls.warmup
        _orig_async_step = ma_cls._async_step
        _orig_async_sample = ma_cls.async_sampling_logits

        sid_admitted_cids: dict[Any, str] = state["sid_admitted_cids"]
        sid_pos_cursor: dict[Any, int] = state["sid_pos_cursor"]

        def _patched_build_graph_runner(self: Any, *args: Any, **kwargs: Any) -> Any:
            if state.get("probe_core") is None:
                from bench.probes.moe_probe_core import ZeroCopyMoEProbeCore

                dev = getattr(self, "device", "cuda:0")
                from bench.model_profile import load_model_profile_from_env

                _prof = load_model_profile_from_env()
                core = ZeroCopyMoEProbeCore(
                    engine_name="lmdeploy",
                    device=dev,
                    num_layers=_prof.num_moe_layers,
                    top_k=_prof.top_k,
                    num_experts=_prof.num_routed_experts,
                    pad_expert_mode="valid_template",
                    stop_token_ids=_prof.stop_token_ids,
                )
                core.warmup_triton_kernels()
                state["probe_core"] = core
            try:
                ccfg = getattr(self, "cache_config", None)
                if ccfg is not None:
                    n_blk = int(getattr(ccfg, "num_gpu_blocks", 0) or 0)
                    b_sz = int(getattr(ccfg, "block_size", 64) or 64)
                    kv_tok = n_blk * b_sz
                    kv_gib = None
                    plan = getattr(self, "block_cache_plan", None)
                    if plan is not None and getattr(plan, "logical_block_nbytes", None):
                        kv_gib = round((n_blk * int(plan.logical_block_nbytes)) / (1024**3), 2)
                    if n_blk > 0:
                        gib_str = f" kv_gib={kv_gib}" if kv_gib is not None else ""
                        print(
                            f"[BENCH_LMDEPLOY_KV] num_gpu_blocks={n_blk} block_size={b_sz} kv_tokens={kv_tok}{gib_str}",
                            flush=True,
                        )
            except Exception:
                pass
            return _orig_bgr(self, *args, **kwargs)

        def _patched_warmup(self: Any, *args: Any, **kwargs: Any) -> Any:
            state["in_warmup"] = True
            try:
                return _orig_warmup(self, *args, **kwargs)
            finally:
                state["in_warmup"] = False

        async def _patched_async_step(
            self: Any,
            *args: Any,
            _bench_seq_specs: Any = None,
            **kwargs: Any,
        ) -> Any:
            core = state.get("probe_core")
            if core is None or state.get("in_warmup", False) or _bench_seq_specs is None:
                return await _orig_async_step(self, *args, **kwargs)

            kind, specs = _bench_seq_specs
            slices: list[tuple[str | None, int, int, int, int]] = []
            sample_cids: list[str | None] = []
            r_cursor = 0

            for sid, orig_X, pos_hint, s_tok, is_final in specs:
                cid = sid_admitted_cids.get(sid)
                if cid is None:
                    cid = core.resolve_and_admit_request(sid, orig_X if orig_X is not None else [])
                    if cid is not None:
                        sid_admitted_cids[sid] = cid

                if kind == "prefill":
                    pos0 = int(pos_hint)
                    sid_pos_cursor[sid] = pos0 + int(s_tok)
                else:
                    pos0 = sid_pos_cursor.get(sid, len(orig_X) if orig_X is not None else 0)
                    sid_pos_cursor[sid] = pos0 + int(s_tok)

                if s_tok > 0:
                    slices.append((cid, pos0, int(s_tok), r_cursor, r_cursor + int(s_tok)))
                sample_cids.append(cid if is_final else None)
                r_cursor += max(0, int(s_tok))

            _orig_amf = self._async_model_forward
            step_state = {"before_ns": 0}

            async def _wrapped_amf(inp: Any, *f_args: Any, **f_kwargs: Any) -> Any:
                inp._bench_sample_cids = sample_cids
                try:
                    env_pad = int(os.environ.get("LMDEPLOY_BENCH_CUDA_GRAPH_MAX_BS", "0") or 0)
                except ValueError:
                    env_pad = 0
                inp_ids = getattr(inp, "input_ids", None)
                actual_bs = int(inp_ids.numel()) if (inp_ids is not None and hasattr(inp_ids, "numel")) else 0
                cfg_bs = int(getattr(getattr(self, "backend_config", None), "max_batch_size", 0) or 0)
                min_pad = max(env_pad, cfg_bs) if (env_pad > 0 or cfg_bs > 0) else 256
                eff_padded = min(core.max_rows, max(r_cursor, actual_bs, min_pad))
                step_state["before_ns"] = core.on_step_begin(slices, r_cursor, num_padded=eff_padded)
                out = await _orig_amf(inp, *f_args, **f_kwargs)
                core.on_step_end(
                    before_ns=step_state["before_ns"],
                    slices=slices,
                    main_stream=getattr(self, "stream", None),
                )
                return out

            self._async_model_forward = _wrapped_amf
            try:
                return await _orig_async_step(self, *args, **kwargs)
            finally:
                self._async_model_forward = _orig_amf

        async def _patched_async_sampling_logits(
            self: Any,
            logits: Any,
            inputs: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            next_tok, logprobs, out_tok, extra_inp = await _orig_async_sample(
                self, logits, inputs, *args, **kwargs
            )
            core = state.get("probe_core")
            sample_cids = getattr(inputs, "_bench_sample_cids", None)
            if core is not None and not state.get("in_warmup", False) and sample_cids:
                next_tok = core.apply_sampled_tokens_hook(sample_cids, next_tok)
                out_tok = next_tok
            return next_tok, logprobs, out_tok, extra_inp

        ma_cls.build_graph_runner = _patched_build_graph_runner
        ma_cls.warmup = _patched_warmup
        ma_cls._async_step = _patched_async_step
        ma_cls.async_sampling_logits = _patched_async_sampling_logits
        ma_cls._bench_patched = True

    dispatch = {
        "lmdeploy.serve.openai.api_server": _patch_api_server,
        "lmdeploy.serve.core.async_engine": _patch_async_engine,
        "lmdeploy.pytorch.models.qwen3_5_moe": _patch_qwen3_5_moe,
        "lmdeploy.pytorch.engine.inputs_maker": _patch_inputs_maker,
        "lmdeploy.pytorch.engine.model_agent.agent": _patch_model_agent,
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


if os.environ.get("BENCH_LMDEPLOY_SHIM_ACTIVE") == "1":
    _install_lmdeploy_lazy_hooks()
