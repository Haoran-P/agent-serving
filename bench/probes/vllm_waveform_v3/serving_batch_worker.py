"""Zero-intrusion Worker shim (v3_64k): Zero-Copy Pointer Binding + Per-Task Atomic Solo Flush + Replay."""
from __future__ import annotations

from functools import partial
import importlib.util
import json
import os
from pathlib import Path
import pickle
import re
import threading
import time
from typing import Any

import numpy as np
import torch
from vllm.triton_utils import tl, triton

def _resolve_orig_worker_path() -> Path:
    env_path = os.environ.get("ORIG_SERVING_BATCH_WORKER", "").strip()
    if env_path:
        return Path(env_path)
    here = Path(__file__).resolve()
    if len(here.parents) > 3:
        cand = here.parents[3] / "external_glue/waveform/serving_batch_worker.py"
        if cand.is_file():
            return cand
    # When staged into /dev/shm/wf_v3_<uid>/ by vllm_runtime.py, locate repo via `bench` package.
    try:
        import bench

        bench_cand = Path(bench.__file__).resolve().parents[1] / "external_glue/waveform/serving_batch_worker.py"
        if bench_cand.is_file():
            return bench_cand
    except Exception:
        pass
    if len(here.parents) > 3:
        return here.parents[3] / "external_glue/waveform/serving_batch_worker.py"
    return Path("external_glue/waveform/serving_batch_worker.py")


_ORIG_WORKER_PATH = _resolve_orig_worker_path()

_spec = importlib.util.spec_from_file_location("_orig_serving_batch_worker", str(_ORIG_WORKER_PATH))
assert _spec is not None and _spec.loader is not None
_orig_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_orig_mod)
OrigBatchTraceWorker = _orig_mod.BatchTraceWorker

WORKER_HEX_SUFFIX_RE = re.compile(r"-[0-9a-f]{8}$")


def _strip_worker_suffix(worker_req_id: str) -> str:
    return WORKER_HEX_SUFFIX_RE.sub("", worker_req_id)


from bench.probes.moe_probe_core import (
    STAGE_RING_DEPTH,
    _fill_deterministic_fallback,
    _pack_layer_major_i32_to_packed_kernel,
    _stage_packed_to_layer_major_i32_kernel,
    extract_turn_valid_len,
    fill_moe_replay_stage_slice,
    get_prompt_replay_mode,
)


class BatchTraceWorker(OrigBatchTraceWorker):
    """Zero-Copy Pointer-Bound MoE Router Record/Replay Worker (v3_64k with Per-Task Atomic Flush)."""

    def _init_moe_probe(self) -> None:
        if getattr(self, "_moe_probe_initialized", False):
            return
        self._moe_probe_initialized = True
        self._probe_mode = os.environ.get("MOE_PROBE_MODE", "off").strip()
        trace_dir_str = os.environ.get("MOE_TRACE_DIR", "").strip()
        self._probe_trace_dir = Path(trace_dir_str) if trace_dir_str else None

        is_leader = self._is_trace_leader()
        if self._probe_mode == "off":
            return
        if self._probe_mode in ("record", "record_solo", "diag_non_moe") and not is_leader:
            return

        from bench.model_profile import load_model_profile_from_env
        import vllm._custom_ops as ops
        from vllm.model_executor.layers.fused_moe.router.base_router import (
            BaseRouter,
            get_moe_padding_mask,
        )
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            FusedTopKRouter,
        )
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
        from vllm.v1.worker.gpu.sample.trace_replay import TraceReplayState

        self._vllm_ops = ops
        self._get_moe_padding_mask = get_moe_padding_mask
        profile = load_model_profile_from_env()

        model = self.model_runner.get_model()
        all_moe_runners: list[MoERunner] = [
            m for m in model.modules() if isinstance(m, MoERunner)
        ]
        all_moe_runners.sort(key=lambda m: int(m.layer_id))
        layer_offset = int(getattr(profile, "first_k_dense_replace", 0) or 0)
        if layer_offset <= 0 and all_moe_runners:
            layer_offset = max(0, int(all_moe_runners[0].layer_id))
        # Filter out MTP/draft layers (>= layer_offset + profile.num_moe_layers) if present
        moe_runners = [
            m
            for m in all_moe_runners
            if layer_offset <= int(m.layer_id) < layer_offset + int(profile.num_moe_layers)
        ]
        if not moe_runners:
            moe_runners = all_moe_runners
            layer_offset = max(0, int(moe_runners[0].layer_id)) if moe_runners else 0
        num_layers = len(moe_runners)
        assert num_layers == int(profile.num_moe_layers), (
            f"Expected {profile.num_moe_layers} MoE layers for {profile.arch_family}, got {num_layers}"
        )
        expected_layer_ids = list(range(layer_offset, layer_offset + num_layers))
        actual_layer_ids = sorted(int(m.layer_id) for m in moe_runners)
        assert actual_layer_ids == expected_layer_ids, (
            f"Expected contiguous MoE layer IDs {expected_layer_ids}, got {actual_layer_ids}"
        )
        self._moe_layer_offset = layer_offset
        top_k = int(getattr(moe_runners[0].router, "top_k", profile.top_k))
        num_experts = int(profile.num_routed_experts)
        block_k = int(triton.next_power_of_2(max(1, top_k)))
        use_i16 = bool(num_experts > 256)
        packed_torch_dtype = torch.int16 if use_i16 else torch.uint8
        packed_np_dtype = np.int16 if use_i16 else np.uint8
        save_np_dtype = np.uint16 if use_i16 else np.uint8

        self._moe_num_layers = num_layers
        self._moe_top_k = top_k
        self._moe_block_k = block_k
        self._moe_num_experts = num_experts
        self._moe_use_i16 = use_i16
        self._moe_packed_torch_dtype = packed_torch_dtype
        self._moe_packed_np_dtype = packed_np_dtype
        self._moe_save_np_dtype = save_np_dtype
        self._moe_tp_size = max(1, int(os.environ.get("BENCH_TP_SIZE", "1") or 1))

        # Static [L, max_rows, K] int32 buffer for CUDA Graph pointer stability (skipped in replay_non_moe)
        max_rows = int(os.environ.get("MOE_MAX_ROWS", "65536"))
        self._moe_max_rows = max_rows
        dev_obj = torch.device(self.device)
        is_cuda = bool(dev_obj.type == "cuda")
        use_pin_memory = bool(is_cuda and torch.cuda.is_available())
        self._moe_is_cuda = is_cuda
        self._moe_buffers_allocated = False
        self._moe_static_buf: Any = None
        self._moe_gpu_u8_scratch: Any = None
        self._unmatched_mask_gpu: torch.Tensor | None = None
        self._last_unmatched_mask_end: int = 0
        self._unmatched_mask_stage_ring: list[torch.Tensor] = []
        self._unmatched_mask_stage_ring_np: list[np.ndarray] = []
        self._stage_u8_ring: list[torch.Tensor] = []
        self._stage_u8_ring_np: list[np.ndarray] = []
        self._stage_events: list[Any] = []
        self._stage_event_recorded: list[bool] = []
        self._stage_slot: int = 0
        self._moe_d2h_done_event: Any = None
        self._moe_d2h_pending: bool = False
        self._turn_output_lens: dict[str, Any] = {}

        if self._probe_mode in ("record", "record_solo", "diag_non_moe", "replay_moe"):
            lay_idx = torch.arange(num_layers, device=self.device, dtype=torch.int32).view(num_layers, 1, 1)
            rows_idx = torch.arange(max_rows, device=self.device, dtype=torch.int32).view(1, max_rows, 1)
            k_idx = torch.arange(top_k, device=self.device, dtype=torch.int32).view(1, 1, top_k)
            self._moe_static_buf = ((rows_idx * 13 + lay_idx * 7) + k_idx) % num_experts
            del lay_idx, rows_idx, k_idx
            self._moe_gpu_u8_scratch = torch.empty(
                (max_rows, num_layers, top_k), dtype=packed_torch_dtype, device=self.device
            )
            self._moe_buffers_allocated = True

        self._prompt_replay_mode = get_prompt_replay_mode()
        self._pending_step_slices: list[tuple[str, int, int, int, int]] | None = None
        self._pending_step_num_tokens: int = 0
        self._token_drift_mismatches: list[dict[str, Any]] = []
        self._token_verified_count: int = 0
        self._prompt_exact_match_count: int = 0
        self._prompt_drift_count: int = 0
        self._prompt_drift_details: list[dict[str, Any]] = []
        self._output_verified_count: int = 0
        self._output_token_drift_mismatches: list[dict[str, Any]] = []
        self._output_overrun_tokens: int = 0
        self._speculative_overrun_tokens: int = 0
        self._output_overrun_details: list[dict[str, Any]] = []
        self._stop_token_ids: frozenset[int] = frozenset(
            int(t) for t in (getattr(profile, "stop_token_ids", None) or ())
        )
        self._replay_moe_steps: int = 0
        self._replay_moe_total_tokens: int = 0
        self._replay_moe_fallback_rows: int = 0
        self._replay_moe_prefill_anchored_tokens: int = 0
        self._replay_moe_decode_anchored_tokens: int = 0
        self._replay_moe_unmatched_tokens: int = 0
        self._recorded_prompt_lens: dict[str, int] = {}
        self._actual_prompt_lens: dict[str, int] = {}
        self._replay_y_cursor: dict[str, int] = {}
        self._seen_prompt_ids: set[str] = set()
        self._step_unmatched_ranges: list[tuple[int, int]] = []
        self._step_has_unmatched: bool = False
        self._cg_mode_counts: dict[str, int] = {}
        self._cmd_lock = threading.Lock()

        if self._probe_mode in ("record", "record_solo", "diag_non_moe"):
            assert self._probe_trace_dir is not None
            self._probe_trace_dir.mkdir(parents=True, exist_ok=True)
            arena_tokens = int(os.environ.get("MOE_CAPTURE_ARENA_TOKENS", "1000000"))
            self._capture_arena = torch.empty(
                (arena_tokens, num_layers, top_k), dtype=packed_torch_dtype, pin_memory=use_pin_memory
            )
            self._capture_cursor = 0
            self._overflow_chunks: list[np.ndarray] = []
            self._overflow_cursor = 0
            self._capture_steps: list[tuple[list[tuple[str, int, int, int, int]], int, int]] = []
            self._moe_d2h_stream = torch.cuda.Stream(device=self.device) if is_cuda else None
            self._moe_d2h_done_event = torch.cuda.Event() if is_cuda else None
            self._moe_d2h_pending = False
            self._rec_X: dict[str, list[int]] = {}
            self._rec_Y: dict[str, list[int]] = {}
            self._flushed = False
            self._recording_enabled = (self._probe_mode != "record_solo")

            for m in moe_runners:
                assert isinstance(m.router, BaseRouter)
                lid = int(m.layer_id) - layer_offset
                if (
                    isinstance(m.router, FusedTopKRouter)
                    and m.router.eplb_state is None
                    and m.router.scoring_func == "softmax"
                ):
                    m.router.set_capture_fn(None)
                    m.router._compute_routing = partial(  # type: ignore[method-assign]
                        self._zero_copy_record_compute_routing, lid, m.router
                    )
                else:
                    m.router.set_capture_fn(partial(self._capture_router_layer, lid))

            if self._probe_mode == "record_solo":
                threading.Thread(
                    target=self._watch_solo_task_commands,
                    name="moe-solo-cmd-watcher",
                    daemon=True,
                ).start()
            else:
                threading.Thread(
                    target=self._watch_flush_signal,
                    name="moe-probe-flush-watcher",
                    daemon=True,
                ).start()

        elif self._probe_mode == "replay_moe":
            assert self._probe_trace_dir is not None
            self._dense_experts = np.load(self._probe_trace_dir / "dense_experts.npy", mmap_mode="r")
            self._dense_offsets: dict[str, list[int]] = json.loads(
                (self._probe_trace_dir / "dense_offsets.json").read_text(encoding="utf-8")
            )
            self._stage_u8_ring = [
                torch.zeros(
                    (max_rows, num_layers, top_k), dtype=packed_torch_dtype, pin_memory=use_pin_memory
                )
                for _ in range(STAGE_RING_DEPTH)
            ]
            self._stage_u8_ring_np = [b.numpy() for b in self._stage_u8_ring]
            self._stage_u8 = self._stage_u8_ring[0]
            self._stage_u8_np = self._stage_u8_ring_np[0]
            self._unmatched_mask_gpu = torch.zeros((max_rows,), dtype=torch.bool, device=self.device)
            self._unmatched_mask_stage_ring = [
                torch.zeros((max_rows,), dtype=torch.bool, pin_memory=use_pin_memory)
                for _ in range(STAGE_RING_DEPTH)
            ]
            self._unmatched_mask_stage_ring_np = [b.numpy() for b in self._unmatched_mask_stage_ring]
            self._stage_events = [torch.cuda.Event() for _ in range(STAGE_RING_DEPTH)] if is_cuda else []
            self._stage_event_recorded = [False] * STAGE_RING_DEPTH
            self._stage_slot = 0
            self._replay_moe_steps = 0
            self._replay_moe_total_tokens = 0
            self._replay_moe_fallback_rows = 0

            for m in moe_runners:
                assert isinstance(m.router, BaseRouter)
                lid = int(m.layer_id) - layer_offset
                m.router.set_capture_fn(None)
                orig_sel = m.router._select_experts
                m.router._select_experts = partial(  # type: ignore[method-assign]
                    self._zero_copy_replay_select_experts, lid, orig_sel
                )

        elif self._probe_mode == "replay_non_moe":
            for m in moe_runners:
                if isinstance(m.router, BaseRouter):
                    m.router.set_capture_fn(None)

        if self._probe_mode in ("replay_non_moe", "replay_moe", "diag_non_moe"):
            assert self._probe_trace_dir is not None
            self._worker_tokens: dict[str, dict[str, list[int]]] = pickle.loads(
                (self._probe_trace_dir / "worker_tokens.pkl").read_bytes()
            )
            lens_path = self._probe_trace_dir / "turn_output_lens.json"
            if lens_path.is_file():
                try:
                    raw_lens = json.loads(lens_path.read_text(encoding="utf-8"))
                    if isinstance(raw_lens, dict):
                        self._turn_output_lens = raw_lens
                except Exception:
                    self._turn_output_lens = {}
            self._tr_state = None
            if self.model_runner.sampler is not None:
                self._tr_state = TraceReplayState(self.model_runner.req_states)
                self.model_runner.sampler.trace_replay_state = self._tr_state

            if self._probe_mode in ("replay_non_moe", "replay_moe") and is_leader:
                self._flushed = False
                threading.Thread(
                    target=self._watch_flush_signal,
                    name="moe-probe-audit-watcher",
                    daemon=True,
                ).start()

        self._install_runner_wrappers()
        print(
            f"[BatchTraceWorker-v3-64k] Initialized MOE_PROBE_MODE={self._probe_mode!r} "
            f"rank={int(getattr(self, 'rank', 0) or 0)}/{self._moe_tp_size} "
            f"with ZERO-COPY pointer binding ([{num_layers}, {max_rows}, {top_k}], "
            f"E={num_experts}, dtype={packed_torch_dtype})",
            flush=True,
        )

    def compile_or_warm_up_model(self):
        if (
            getattr(self, "_probe_mode", "off") == "replay_moe"
            and getattr(self, "_moe_static_buf", None) is not None
        ):
            self._moe_static_buf.fill_(-1)
            unmatched_gpu = getattr(self, "_unmatched_mask_gpu", None)
            if unmatched_gpu is not None:
                unmatched_gpu.zero_()
                self._last_unmatched_mask_end = 0
            if getattr(self, "_moe_is_cuda", True) and self._moe_static_buf.is_cuda:
                grid = (self._moe_num_layers, 1)
                _stage_packed_to_layer_major_i32_kernel[grid](
                    self._moe_gpu_u8_scratch,
                    self._moe_static_buf,
                    self._moe_static_buf.stride(0),
                    0,
                    16,
                    NUM_LAYERS=self._moe_num_layers,
                    TOP_K=self._moe_top_k,
                    BLOCK_K=self._moe_block_k,
                    NUM_EXPERTS=self._moe_num_experts,
                    USE_VALID_PAD=False,
                    BLOCK_TOK=64,
                )
                torch.cuda.synchronize()
        elif (
            getattr(self, "_probe_mode", "off") in ("record", "record_solo", "diag_non_moe")
            and getattr(self, "_moe_static_buf", None) is not None
            and getattr(self, "_moe_is_cuda", True)
            and self._moe_static_buf.is_cuda
        ):
            grid = (self._moe_num_layers, 1)
            _pack_layer_major_i32_to_packed_kernel[grid](
                self._moe_static_buf,
                self._moe_static_buf.stride(0),
                self._moe_gpu_u8_scratch,
                16,
                NUM_LAYERS=self._moe_num_layers,
                TOP_K=self._moe_top_k,
                BLOCK_K=self._moe_block_k,
                OUT_IS_I16=self._moe_use_i16,
                BLOCK_TOK=64,
            )
            torch.cuda.synchronize()
        return super().compile_or_warm_up_model()

    def _zero_copy_record_compute_routing(
        self,
        layer_id: int,
        router_obj: Any,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M = hidden_states.size(0)
        topk = router_obj.top_k
        topk_weights = torch.empty(M, topk, dtype=torch.float32, device=hidden_states.device)
        topk_ids = (
            self._moe_static_buf[layer_id, :M]
            if M <= self._moe_max_rows
            else torch.empty(M, topk, dtype=torch.int32, device=hidden_states.device)
        )
        tok_exp_idx = torch.empty(M, topk, dtype=torch.int32, device=hidden_states.device)
        self._vllm_ops.topk_softmax(
            topk_weights,
            topk_ids,
            tok_exp_idx,
            router_logits,
            router_obj.renormalize,
            is_padding=self._get_moe_padding_mask(M),
        )
        if indices_type is not None and topk_ids.dtype != indices_type:
            topk_ids = topk_ids.to(dtype=indices_type)
        return topk_weights, topk_ids

    def _zero_copy_replay_select_experts(
        self,
        layer_id: int,
        orig_select: Any,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        topk_indices_dtype: torch.dtype | None = None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        topk_weights, topk_ids = orig_select(
            hidden_states,
            router_logits,
            topk_indices_dtype,
            input_ids=input_ids,
        )
        n = topk_ids.shape[0]
        if n <= self._moe_max_rows and getattr(self, "_moe_static_buf", None) is not None:
            target_dtype = topk_indices_dtype if topk_indices_dtype is not None else topk_ids.dtype
            out_ids = self._moe_static_buf[layer_id, :n]
            replay_t = out_ids if out_ids.dtype == target_dtype else out_ids.to(dtype=target_dtype)
            native_t = topk_ids if topk_ids.dtype == target_dtype else topk_ids.to(dtype=target_dtype)
            unmatched_gpu = getattr(self, "_unmatched_mask_gpu", None)
            if unmatched_gpu is not None:
                # Branchless, CUDA-Graph-identical selection regardless of unmatched requests.
                mask = unmatched_gpu[:n].unsqueeze(-1)
                return topk_weights, torch.where(mask, native_t, replay_t)
            if getattr(self, "_step_has_unmatched", False):
                merged = replay_t.clone()
                for u0, u1 in self._step_unmatched_ranges:
                    if u0 < n:
                        eu1 = min(u1, n)
                        if eu1 > u0:
                            merged[u0:eu1].copy_(native_t[u0:eu1])
                return topk_weights, merged
            return topk_weights, replay_t
        return topk_weights, topk_ids

    def _capture_router_layer(self, layer_id: int, topk_ids: torch.Tensor) -> None:
        n = topk_ids.shape[0]
        if n <= self._moe_max_rows:
            self._moe_static_buf[layer_id, :n].copy_(topk_ids)

    def _install_runner_wrappers(self) -> None:
        runner = self.model_runner
        orig_add_requests = runner.add_requests
        orig_prepare_inputs = runner.prepare_inputs
        orig_sample_tokens = runner.sample_tokens
        worker_self = self

        def _wrapped_add_requests(scheduler_output):
            orig_add_requests(scheduler_output)
            if getattr(worker_self, "_trace_suppress_depth", 0) > 0:
                return
            if not scheduler_output.scheduled_new_reqs:
                return

            if worker_self._probe_mode in ("record", "record_solo"):
                if not getattr(worker_self, "_recording_enabled", True):
                    return
                for new_req in scheduler_output.scheduled_new_reqs:
                    base_id = _strip_worker_suffix(new_req.req_id)
                    if base_id not in worker_self._rec_X:
                        p_len = int(new_req.prompt_len)
                        worker_self._rec_X[base_id] = [
                            int(t) for t in new_req.prefill_token_ids[:p_len]
                        ]
                        worker_self._rec_Y.setdefault(base_id, [])

            elif worker_self._probe_mode in ("replay_non_moe", "replay_moe", "diag_non_moe"):
                seen_prompt_ids = getattr(worker_self, "_seen_prompt_ids", None)
                if seen_prompt_ids is None:
                    seen_prompt_ids = set()
                    worker_self._seen_prompt_ids = seen_prompt_ids
                staged_any = False
                for new_req in scheduler_output.scheduled_new_reqs:
                    base_id = _strip_worker_suffix(new_req.req_id)
                    p_len = int(new_req.prompt_len)
                    worker_self._actual_prompt_lens[base_id] = p_len
                    rec = worker_self._worker_tokens.get(base_id)
                    if rec is None:
                        continue
                    req_idx = runner.req_states.req_id_to_index.get(new_req.req_id)
                    if req_idx is None:
                        continue
                    expected_X = rec["X"]
                    worker_self._recorded_prompt_lens[base_id] = len(expected_X)
                    prefill_ids = getattr(new_req, "prefill_token_ids", None)
                    if base_id not in seen_prompt_ids:
                        seen_prompt_ids.add(base_id)
                        actual_X = [int(t) for t in (prefill_ids[:p_len] if prefill_ids is not None else [])]
                        if actual_X != expected_X:
                            if worker_self._prompt_replay_mode == "live":
                                worker_self._prompt_drift_count += 1
                                if len(worker_self._prompt_drift_details) < 100:
                                    worker_self._prompt_drift_details.append(
                                        {
                                            "base_id": base_id,
                                            "actual_len": len(actual_X),
                                            "expected_len": len(expected_X),
                                            "len_delta": len(actual_X) - len(expected_X),
                                        }
                                    )
                                worker_self._token_verified_count += 1
                            else:
                                worker_self._token_drift_mismatches.append(
                                    {
                                        "base_id": base_id,
                                        "actual_len": len(actual_X),
                                        "expected_len": len(expected_X),
                                    }
                                )
                        else:
                            worker_self._prompt_exact_match_count += 1
                            worker_self._token_verified_count += 1
                    y_tokens = rec["Y"]
                    if y_tokens and worker_self._tr_state is not None:
                        worker_self._tr_state.trace_len.np[req_idx] = len(y_tokens)
                        worker_self._tr_state.trace_token_ids.stage_write(req_idx, 0, y_tokens)
                        if prefill_ids is not None:
                            resumed_k = max(0, len(prefill_ids) - p_len)
                            worker_self._replay_y_cursor[base_id] = resumed_k
                        else:
                            worker_self._replay_y_cursor.setdefault(base_id, 0)
                        staged_any = True
                if staged_any and worker_self._tr_state is not None:
                    worker_self._tr_state.apply_staged_writes()

        def _wrapped_prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras):
            ib = orig_prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras)
            if getattr(worker_self, "_trace_suppress_depth", 0) > 0:
                return ib

            cg_name = getattr(batch_desc.cg_mode, "name", str(batch_desc.cg_mode))
            worker_self._cg_mode_counts[cg_name] = worker_self._cg_mode_counts.get(cg_name, 0) + 1

            num_reqs = int(ib.num_reqs)
            num_tokens = int(ib.num_tokens)
            num_padded = int(ib.num_tokens_after_padding)

            if worker_self._probe_mode in ("record", "record_solo", "diag_non_moe"):
                if not getattr(worker_self, "_recording_enabled", True):
                    return ib
                slices: list[tuple[str, int, int, int, int]] = []
                q_np = ib.query_start_loc_np
                c_np = ib.num_computed_tokens_np
                s_np = ib.num_scheduled_tokens
                for i in range(num_reqs):
                    base_id = _strip_worker_suffix(ib.req_ids[i])
                    slices.append(
                        (
                            base_id,
                            int(c_np[i]),
                            int(s_np[i]),
                            int(q_np[i]),
                            int(q_np[i + 1]),
                        )
                    )
                worker_self._pending_step_slices = slices
                worker_self._pending_step_num_tokens = num_tokens

            elif worker_self._probe_mode == "replay_moe":
                worker_self._step_unmatched_ranges.clear()
                worker_self._step_has_unmatched = False
                if 0 < num_tokens <= worker_self._moe_max_rows:
                    q_np = ib.query_start_loc_np
                    c_np = ib.num_computed_tokens_np
                    s_np = ib.num_scheduled_tokens
                    dense = worker_self._dense_experts
                    offsets = worker_self._dense_offsets
                    max_rows = worker_self._moe_max_rows
                    eff_num_padded = min(max_rows, max(num_padded, num_tokens))
                    is_cuda = bool(getattr(worker_self, "_moe_is_cuda", worker_self._moe_gpu_u8_scratch.is_cuda))

                    stage_ring = getattr(worker_self, "_stage_u8_ring", None)
                    stage_events = getattr(worker_self, "_stage_events", None) or []
                    stage_recorded = getattr(worker_self, "_stage_event_recorded", None) or []
                    slot = 0
                    mask_t: torch.Tensor | None = None
                    mask_np: np.ndarray | None = None
                    if stage_ring:
                        ring_len = len(stage_ring)
                        slot = int(getattr(worker_self, "_stage_slot", 0)) % ring_len
                        worker_self._stage_slot = slot + 1
                        if is_cuda and slot < len(stage_events) and slot < len(stage_recorded) and stage_recorded[slot]:
                            stage_events[slot].synchronize()
                        stage_t = stage_ring[slot]
                        stage_np = worker_self._stage_u8_ring_np[slot]
                        mask_ring = getattr(worker_self, "_unmatched_mask_stage_ring", None)
                        if mask_ring:
                            mask_t = mask_ring[slot]
                            mask_np = worker_self._unmatched_mask_stage_ring_np[slot]
                    else:
                        stage_t = worker_self._stage_u8
                        stage_np = worker_self._stage_u8_np
                    last_end = int(getattr(worker_self, "_last_unmatched_mask_end", 0))
                    mask_end = min(max_rows, max(eff_num_padded, last_end))
                    cur_max_unmatched_end = 0
                    if mask_np is not None:
                        mask_np[:mask_end] = False

                    turn_lens = getattr(worker_self, "_turn_output_lens", None) or {}
                    for i in range(num_reqs):
                        w_rid = ib.req_ids[i]
                        base_id = _strip_worker_suffix(w_rid)
                        pos0 = int(c_np[i])
                        n_tok = int(s_np[i])
                        r0 = int(q_np[i])
                        if n_tok <= 0 or r0 < 0 or r0 >= max_rows:
                            continue
                        eff_s_tok = min(n_tok, max_rows - r0)
                        if eff_s_tok <= 0:
                            continue
                        worker_self._replay_moe_total_tokens = int(
                            getattr(worker_self, "_replay_moe_total_tokens", 0)
                        ) + eff_s_tok
                        info = offsets.get(base_id)
                        if info is not None:
                            if isinstance(info, dict):
                                base_off = int(info.get("offset", info.get("base_off", 0)))
                                seq_cap = int(info.get("len", info.get("seq_cap", 0)))
                            else:
                                base_off, seq_cap = int(info[0]), int(info[1])
                            rec = worker_self._worker_tokens.get(base_id)
                            p_rec = worker_self._recorded_prompt_lens.get(base_id, 0)
                            if p_rec <= 0 and rec and rec.get("X"):
                                p_rec = len(rec["X"])
                                worker_self._recorded_prompt_lens[base_id] = p_rec
                            p_actual = worker_self._actual_prompt_lens.get(base_id, 0)
                            if p_actual <= 0:
                                req_idx = runner.req_states.req_id_to_index.get(w_rid)
                                if req_idx is not None:
                                    p_actual = int(runner.req_states.prompt_len.np[req_idx])
                                    if p_actual > 0:
                                        worker_self._actual_prompt_lens[base_id] = p_actual
                            valid_len = extract_turn_valid_len(info, rec, turn_lens.get(base_id))
                            fb, pre_anc, dec_anc = fill_moe_replay_stage_slice(
                                stage_np=stage_np,
                                dense=dense,
                                base_off=base_off,
                                seq_cap=seq_cap,
                                pos0=pos0,
                                s_tok=eff_s_tok,
                                r0=r0,
                                packed_np_dtype=worker_self._moe_packed_np_dtype,
                                num_layers=worker_self._moe_num_layers,
                                top_k=worker_self._moe_top_k,
                                num_experts=worker_self._moe_num_experts,
                                prompt_replay_mode=worker_self._prompt_replay_mode,
                                p_rec=p_rec,
                                p_actual=p_actual,
                                valid_len=valid_len,
                            )
                            worker_self._replay_moe_fallback_rows += fb
                            worker_self._replay_moe_prefill_anchored_tokens += pre_anc
                            worker_self._replay_moe_decode_anchored_tokens += dec_anc
                        else:
                            _fill_deterministic_fallback(
                                stage_np,
                                r0,
                                eff_s_tok,
                                max(0, pos0),
                                worker_self._moe_num_layers,
                                worker_self._moe_top_k,
                                worker_self._moe_num_experts,
                                worker_self._moe_packed_np_dtype,
                            )
                            if worker_self._prompt_replay_mode == "live":
                                worker_self._replay_moe_unmatched_tokens += eff_s_tok
                                u1 = r0 + eff_s_tok
                                worker_self._step_unmatched_ranges.append((r0, u1))
                                worker_self._step_has_unmatched = True
                                if mask_np is not None:
                                    mask_np[r0:u1] = True
                                if u1 > cur_max_unmatched_end:
                                    cur_max_unmatched_end = u1
                            else:
                                worker_self._replay_moe_fallback_rows += eff_s_tok

                    unmatched_gpu = getattr(worker_self, "_unmatched_mask_gpu", None)
                    if unmatched_gpu is not None and mask_t is not None:
                        copy_end = min(mask_end, int(unmatched_gpu.shape[0]), int(mask_t.shape[0]))
                        unmatched_gpu[:copy_end].copy_(
                            mask_t[:copy_end], non_blocking=is_cuda
                        )
                        worker_self._last_unmatched_mask_end = cur_max_unmatched_end
                    elif unmatched_gpu is not None and last_end > 0:
                        unmatched_gpu[: min(last_end, int(unmatched_gpu.shape[0]))].zero_()
                        worker_self._last_unmatched_mask_end = 0
                    worker_self._moe_gpu_u8_scratch[:num_tokens].copy_(
                        stage_t[:num_tokens], non_blocking=is_cuda
                    )
                    if is_cuda:
                        if stage_ring and slot < len(stage_events):
                            stage_events[slot].record(torch.cuda.current_stream(worker_self._moe_gpu_u8_scratch.device))
                            if slot < len(stage_recorded):
                                stage_recorded[slot] = True
                        grid = (worker_self._moe_num_layers, triton.cdiv(max(1, eff_num_padded), 64))
                        _stage_packed_to_layer_major_i32_kernel[grid](
                            worker_self._moe_gpu_u8_scratch,
                            worker_self._moe_static_buf,
                            worker_self._moe_static_buf.stride(0),
                            num_tokens,
                            eff_num_padded,
                            NUM_LAYERS=worker_self._moe_num_layers,
                            TOP_K=worker_self._moe_top_k,
                            BLOCK_K=worker_self._moe_block_k,
                            NUM_EXPERTS=worker_self._moe_num_experts,
                            USE_VALID_PAD=False,
                            BLOCK_TOK=64,
                        )
                    else:
                        worker_self._moe_static_buf[:, :num_tokens, :].copy_(
                            worker_self._moe_gpu_u8_scratch[:num_tokens].permute(1, 0, 2).to(torch.int32)
                        )
                        if eff_num_padded > num_tokens:
                            worker_self._moe_static_buf[:, num_tokens:eff_num_padded, :].fill_(-1)
                    worker_self._replay_moe_steps += 1
                else:
                    last_end = int(getattr(worker_self, "_last_unmatched_mask_end", 0))
                    unmatched_gpu = getattr(worker_self, "_unmatched_mask_gpu", None)
                    if unmatched_gpu is not None and last_end > 0:
                        unmatched_gpu[: min(last_end, int(unmatched_gpu.shape[0]))].zero_()
                        worker_self._last_unmatched_mask_end = 0

            return ib

        def _wrapped_sample_tokens(grammar_output):
            res = orig_sample_tokens(grammar_output)
            if (
                res is not None
                and getattr(worker_self, "_trace_suppress_depth", 0) == 0
                and hasattr(res, "get_output")
            ):
                if (
                    worker_self._probe_mode in ("record", "record_solo")
                    and getattr(worker_self, "_recording_enabled", True)
                ):
                    orig_get_output = res.get_output

                    def _wrapped_get_output():
                        mro = orig_get_output()
                        if not getattr(res, "_moe_probe_recorded", False):
                            res._moe_probe_recorded = True
                            if mro is not None and mro.sampled_token_ids is not None:
                                for w_rid, tids in zip(mro.req_ids, mro.sampled_token_ids):
                                    if tids:
                                        b_id = _strip_worker_suffix(w_rid)
                                        worker_self._rec_Y.setdefault(b_id, []).extend(
                                            int(x) for x in tids
                                        )
                        return mro

                    res.get_output = _wrapped_get_output
                elif worker_self._probe_mode in ("replay_non_moe", "replay_moe"):
                    orig_get_output = res.get_output

                    def _wrapped_replay_get_output():
                        mro = orig_get_output()
                        if not getattr(res, "_moe_probe_verified", False):
                            res._moe_probe_verified = True
                            if mro is not None and mro.sampled_token_ids is not None:
                                for w_rid, tids in zip(mro.req_ids, mro.sampled_token_ids):
                                    if not tids:
                                        continue
                                    b_id = _strip_worker_suffix(w_rid)
                                    rec = worker_self._worker_tokens.get(b_id)
                                    if rec is None:
                                        continue
                                    y_seq = rec.get("Y") or []
                                    if not y_seq:
                                        continue
                                    cur_i = worker_self._replay_y_cursor.get(b_id, 0)
                                    for tok in tids:
                                        if cur_i < len(y_seq):
                                            exp_t = int(y_seq[cur_i])
                                            act_t = int(tok)
                                            if act_t == exp_t:
                                                worker_self._output_verified_count += 1
                                            elif len(worker_self._output_token_drift_mismatches) < 100:
                                                worker_self._output_token_drift_mismatches.append(
                                                    {
                                                        "base_id": b_id,
                                                        "step": cur_i,
                                                        "actual_token": act_t,
                                                        "expected_token": exp_t,
                                                    }
                                                )
                                        else:
                                            is_eos_term = False
                                            if cur_i == len(y_seq) and len(y_seq) > 0:
                                                turn_lens = getattr(worker_self, "_turn_output_lens", None)
                                                sp = turn_lens.get(b_id) if isinstance(turn_lens, dict) else None
                                                is_eos_term = bool(
                                                    (isinstance(sp, dict) and sp.get("stopped_by_eos"))
                                                    or (isinstance(rec, dict) and rec.get("stopped_by_eos"))
                                                )
                                                if not is_eos_term:
                                                    stop_ids = getattr(worker_self, "_stop_token_ids", None) or getattr(
                                                        worker_self, "stop_token_ids", None
                                                    )
                                                    if stop_ids and int(y_seq[-1]) in stop_ids:
                                                        is_eos_term = True
                                            if is_eos_term:
                                                worker_self._speculative_overrun_tokens = int(
                                                    getattr(worker_self, "_speculative_overrun_tokens", 0)
                                                ) + 1
                                            else:
                                                worker_self._output_overrun_tokens = int(
                                                    getattr(worker_self, "_output_overrun_tokens", 0)
                                                ) + 1
                                                details = getattr(worker_self, "_output_overrun_details", None)
                                                if details is None:
                                                    details = []
                                                    worker_self._output_overrun_details = details
                                                if len(details) < 100:
                                                    details.append(
                                                        {
                                                            "base_id": b_id,
                                                            "step": cur_i,
                                                            "actual_token": int(tok),
                                                            "expected_len": len(y_seq),
                                                        }
                                                    )
                                        cur_i += 1
                                    worker_self._replay_y_cursor[b_id] = cur_i
                        return mro

                    res.get_output = _wrapped_replay_get_output
            return res

        runner.add_requests = _wrapped_add_requests
        runner.prepare_inputs = _wrapped_prepare_inputs
        runner.sample_tokens = _wrapped_sample_tokens

    def load_model(self, *args, **kwargs):
        res = super().load_model(*args, **kwargs)
        self._init_moe_probe()
        return res

    def execute_model(self, scheduler_output):
        self._pending_step_slices = None
        self._pending_step_num_tokens = 0
        res = super().execute_model(scheduler_output)
        if (
            self._is_trace_leader()
            and self._probe_mode in ("record", "record_solo", "diag_non_moe")
            and getattr(self, "_recording_enabled", True)
            and self._pending_step_slices is not None
            and self._pending_step_num_tokens > 0
            and getattr(self, "_trace_suppress_depth", 0) == 0
        ):
            n_tok = self._pending_step_num_tokens
            if n_tok <= self._moe_max_rows and getattr(self, "_moe_is_cuda", True) and self._moe_d2h_stream is not None:
                main_st = (
                    self.model_runner.main_stream()
                    if callable(self.model_runner.main_stream)
                    else self.model_runner.main_stream
                )
                if main_st is None:
                    main_st = torch.cuda.current_stream(self._moe_gpu_u8_scratch.device)
                grid = (self._moe_num_layers, triton.cdiv(n_tok, 64))
                with torch.cuda.stream(main_st):
                    if getattr(self, "_moe_d2h_pending", False) and self._moe_d2h_done_event is not None:
                        main_st.wait_event(self._moe_d2h_done_event)
                    _pack_layer_major_i32_to_packed_kernel[grid](
                        self._moe_static_buf,
                        self._moe_static_buf.stride(0),
                        self._moe_gpu_u8_scratch,
                        n_tok,
                        NUM_LAYERS=self._moe_num_layers,
                        TOP_K=self._moe_top_k,
                        BLOCK_K=self._moe_block_k,
                        OUT_IS_I16=self._moe_use_i16,
                        BLOCK_TOK=64,
                    )
                cur = self._capture_cursor
                cap = self._capture_arena.shape[0]
                if cur + n_tok <= cap:
                    with torch.cuda.stream(self._moe_d2h_stream):
                        self._moe_d2h_stream.wait_stream(main_st)
                        self._capture_arena[cur : cur + n_tok].copy_(
                            self._moe_gpu_u8_scratch[:n_tok], non_blocking=True
                        )
                        if self._moe_d2h_done_event is not None:
                            self._moe_d2h_done_event.record(self._moe_d2h_stream)
                            self._moe_d2h_pending = True
                    global_cur = self._overflow_cursor + cur
                    self._capture_steps.append((self._pending_step_slices, global_cur, n_tok))
                    self._capture_cursor = cur + n_tok
                else:
                    # Spill current pinned arena into CPU numpy list and continue seamlessly
                    self._moe_d2h_stream.synchronize()
                    self._moe_d2h_pending = False
                    if cur > 0:
                        self._overflow_chunks.append(self._capture_arena[:cur].numpy().copy())
                        self._overflow_cursor += cur
                        self._capture_cursor = 0
                    with torch.cuda.stream(self._moe_d2h_stream):
                        self._moe_d2h_stream.wait_stream(main_st)
                        self._capture_arena[0:n_tok].copy_(
                            self._moe_gpu_u8_scratch[:n_tok], non_blocking=True
                        )
                        if self._moe_d2h_done_event is not None:
                            self._moe_d2h_done_event.record(self._moe_d2h_stream)
                            self._moe_d2h_pending = True
                    global_cur = self._overflow_cursor
                    self._capture_steps.append((self._pending_step_slices, global_cur, n_tok))
                    self._capture_cursor = n_tok
            self._pending_step_slices = None
            self._pending_step_num_tokens = 0
        return res

    def _reset_solo_buffers_locked(self, enable_recording: bool) -> None:
        if self._moe_d2h_stream is not None:
            self._moe_d2h_stream.synchronize()
        self._moe_d2h_pending = False
        self._capture_cursor = 0
        self._overflow_chunks.clear()
        self._overflow_cursor = 0
        self._capture_steps.clear()
        self._rec_X.clear()
        self._rec_Y.clear()
        self._recording_enabled = enable_recording

    def _watch_solo_task_commands(self) -> None:
        """Per-task IPC watcher (strictly outside task online timing window)."""
        assert self._probe_trace_dir is not None
        ipc_dir = self._probe_trace_dir / "ipc"
        ipc_dir.mkdir(parents=True, exist_ok=True)
        req_file = ipc_dir / "cmd_req.json"
        ack_file = ipc_dir / "cmd_ack.json"

        while True:
            if req_file.is_file():
                cmd: Any = None
                try:
                    cmd = json.loads(req_file.read_text(encoding="utf-8"))
                    req_file.unlink(missing_ok=True)
                    cmd_id = cmd.get("cmd_id")
                    action = cmd.get("action")
                    t0 = time.monotonic()

                    with self._cmd_lock:
                        if action == "start_task":
                            self._reset_solo_buffers_locked(enable_recording=True)
                            ack_payload = {
                                "cmd_id": cmd_id,
                                "ok": True,
                                "action": action,
                                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                            }
                        elif action == "flush_task":
                            self._recording_enabled = False
                            if self._moe_d2h_stream is not None:
                                self._moe_d2h_stream.synchronize()
                            out_dir = Path(cmd["out_dir"])
                            out_dir.mkdir(parents=True, exist_ok=True)

                            cur = self._capture_cursor
                            if self._overflow_chunks:
                                tail = [self._capture_arena[:cur].numpy().copy()] if cur > 0 else []
                                arena_np = np.concatenate(self._overflow_chunks + tail, axis=0)
                            else:
                                arena_np = self._capture_arena[:cur].numpy().copy()

                            if arena_np.dtype != self._moe_save_np_dtype:
                                arena_np = arena_np.astype(self._moe_save_np_dtype, copy=False)
                            total_tok = int(arena_np.shape[0])
                            np.save(out_dir / "record_arena_u8.npy", arena_np)
                            with (out_dir / "recorded_XY.pkl").open("wb") as pf:
                                pickle.dump(
                                    {"X": dict(self._rec_X), "Y": dict(self._rec_Y)},
                                    pf,
                                    protocol=pickle.HIGHEST_PROTOCOL,
                                )
                            with (out_dir / "record_steps_meta.pkl").open("wb") as mf:
                                pickle.dump(
                                    {
                                        "mode": "record_solo",
                                        "hook_version": "v5_64k_tp_zerocopy",
                                        "num_layers": self._moe_num_layers,
                                        "top_k": self._moe_top_k,
                                        "num_experts": self._moe_num_experts,
                                        "dtype": str(np.dtype(self._moe_save_np_dtype)),
                                        "tp_size": self._moe_tp_size,
                                        "total_captured_tokens": total_tok,
                                        "num_steps": len(self._capture_steps),
                                        "steps": list(self._capture_steps),
                                    },
                                    mf,
                                    protocol=pickle.HIGHEST_PROTOCOL,
                                )
                            num_reqs = len(self._rec_X)
                            num_steps = len(self._capture_steps)
                            self._reset_solo_buffers_locked(enable_recording=False)
                            ack_payload = {
                                "cmd_id": cmd_id,
                                "ok": True,
                                "action": action,
                                "flushed_tokens": total_tok,
                                "num_reqs": num_reqs,
                                "num_steps": num_steps,
                                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                            }
                        elif action == "stop_watcher":
                            self._reset_solo_buffers_locked(enable_recording=False)
                            ack_payload = {"cmd_id": cmd_id, "ok": True, "action": action}
                            tmp_ack = ipc_dir / ".cmd_ack.tmp"
                            tmp_ack.write_text(json.dumps(ack_payload), encoding="utf-8")
                            tmp_ack.replace(ack_file)
                            return
                        else:
                            ack_payload = {"cmd_id": cmd_id, "ok": False, "error": f"Unknown action {action!r}"}

                    tmp_ack = ipc_dir / ".cmd_ack.tmp"
                    tmp_ack.write_text(json.dumps(ack_payload), encoding="utf-8")
                    tmp_ack.replace(ack_file)
                except Exception as exc:
                    err_payload: dict[str, Any] = {"ok": False, "error": str(exc)}
                    if isinstance(cmd, dict) and "cmd_id" in cmd:
                        err_payload["cmd_id"] = cmd["cmd_id"]
                    tmp_ack = ipc_dir / ".cmd_ack.tmp"
                    tmp_ack.write_text(json.dumps(err_payload), encoding="utf-8")
                    tmp_ack.replace(ack_file)
            time.sleep(0.025)

    def _flush_probe_data(self) -> None:
        with self._cmd_lock:
            if getattr(self, "_flushed", True):
                return
            self._flushed = True
            assert self._probe_trace_dir is not None
            t0 = time.monotonic()
            from vllm.compilation.counter import compilation_counter

            comp_stats = {
                "num_graphs_seen": getattr(compilation_counter, "num_graphs_seen", None),
                "num_piecewise_graphs_seen": getattr(compilation_counter, "num_piecewise_graphs_seen", None),
                "num_piecewise_capturable_graphs_seen": getattr(
                    compilation_counter, "num_piecewise_capturable_graphs_seen", None
                ),
                "num_cudagraph_captured": getattr(compilation_counter, "num_cudagraph_captured", None),
            }
            if self._probe_mode in ("record", "diag_non_moe"):
                if self._moe_d2h_stream is not None:
                    self._moe_d2h_stream.synchronize()
                cur = self._capture_cursor
                if self._overflow_chunks:
                    tail = [self._capture_arena[:cur].numpy().copy()] if cur > 0 else []
                    arena_np = np.concatenate(self._overflow_chunks + tail, axis=0)
                else:
                    arena_np = self._capture_arena[:cur].numpy().copy()
                if arena_np.dtype != self._moe_save_np_dtype:
                    arena_np = arena_np.astype(self._moe_save_np_dtype, copy=False)
                total_captured = int(arena_np.shape[0])
                prefix = "record" if self._probe_mode == "record" else "diag"
                np.save(self._probe_trace_dir / f"{prefix}_arena_u8.npy", arena_np)
                meta = {
                    "mode": self._probe_mode,
                    "hook_version": "v5_64k_tp_zerocopy",
                    "num_layers": self._moe_num_layers,
                    "top_k": self._moe_top_k,
                    "num_experts": self._moe_num_experts,
                    "dtype": str(np.dtype(self._moe_save_np_dtype)),
                    "tp_size": self._moe_tp_size,
                    "total_captured_tokens": total_captured,
                    "num_steps": len(self._capture_steps),
                    "steps": self._capture_steps,
                    "token_verified_count": self._token_verified_count,
                    "token_drift_mismatches": self._token_drift_mismatches,
                    "cg_mode_counts": self._cg_mode_counts,
                    "compilation_counter": comp_stats,
                }
                if self._probe_mode == "record":
                    with (self._probe_trace_dir / "recorded_XY.pkl").open("wb") as pf:
                        pickle.dump({"X": self._rec_X, "Y": self._rec_Y}, pf, protocol=pickle.HIGHEST_PROTOCOL)
                with (self._probe_trace_dir / f"{prefix}_steps_meta.pkl").open("wb") as mf:
                    pickle.dump(meta, mf, protocol=pickle.HIGHEST_PROTOCOL)
                done_file = self._probe_trace_dir / f"WORKER_FLUSH_DONE_{self._probe_mode}"
                done_file.write_text(
                    json.dumps(
                        {
                            "hook_version": "v3_64k_zerocopy",
                            "flushed_tokens": total_captured,
                            "num_steps": len(self._capture_steps),
                            "elapsed_s": round(time.monotonic() - t0, 3),
                            "token_drift_mismatches": len(self._token_drift_mismatches),
                            "cg_mode_counts": self._cg_mode_counts,
                            "compilation_counter": comp_stats,
                        }
                    ),
                    encoding="utf-8",
                )
            elif self._probe_mode in ("replay_non_moe", "replay_moe"):
                audit_info = {
                    "mode": self._probe_mode,
                    "hook_version": "v5_64k_tp_zerocopy",
                    "num_layers": self._moe_num_layers,
                    "top_k": self._moe_top_k,
                    "num_experts": self._moe_num_experts,
                    "dtype": str(np.dtype(self._moe_save_np_dtype)),
                    "tp_size": self._moe_tp_size,
                    "prompt_replay_mode": getattr(self, "_prompt_replay_mode", "override"),
                    "token_verified_count": self._token_verified_count,
                    "token_drift_mismatches": self._token_drift_mismatches,
                    "prompt_exact_match_count": getattr(self, "_prompt_exact_match_count", 0),
                    "prompt_drift_count": getattr(self, "_prompt_drift_count", 0),
                    "prompt_drift_details": getattr(self, "_prompt_drift_details", []),
                    "output_verified_count": getattr(self, "_output_verified_count", 0),
                    "output_token_drift_mismatches": getattr(self, "_output_token_drift_mismatches", []),
                    "output_overrun_tokens": int(getattr(self, "_output_overrun_tokens", 0)),
                    "speculative_overrun_tokens": int(getattr(self, "_speculative_overrun_tokens", 0)),
                    "output_overrun_details": getattr(self, "_output_overrun_details", []),
                    "replay_moe_steps": getattr(self, "_replay_moe_steps", 0),
                    "replay_moe_total_tokens": int(getattr(self, "_replay_moe_total_tokens", 0)),
                    "replay_moe_fallback_rows": getattr(self, "_replay_moe_fallback_rows", 0),
                    "replay_moe_prefill_anchored_tokens": getattr(self, "_replay_moe_prefill_anchored_tokens", 0),
                    "replay_moe_decode_anchored_tokens": getattr(self, "_replay_moe_decode_anchored_tokens", 0),
                    "replay_moe_unmatched_tokens": getattr(self, "_replay_moe_unmatched_tokens", 0),
                    "cg_mode_counts": self._cg_mode_counts,
                    "compilation_counter": comp_stats,
                }
                done_file = self._probe_trace_dir / f"WORKER_FLUSH_DONE_{self._probe_mode}"
                tmp_done = self._probe_trace_dir / f".tmp_WORKER_FLUSH_DONE_{self._probe_mode}.{os.getpid()}"
                tmp_done.write_text(json.dumps(audit_info, indent=2), encoding="utf-8")
                tmp_done.replace(done_file)

    def _watch_flush_signal(self) -> None:
        assert self._probe_trace_dir is not None
        trig = self._probe_trace_dir / f"FLUSH_NOW_{self._probe_mode}"
        while not getattr(self, "_flushed", False):
            if trig.exists():
                try:
                    self._flush_probe_data()
                except Exception as exc:
                    err_file = self._probe_trace_dir / f"WORKER_FLUSH_ERROR_{self._probe_mode}"
                    err_file.write_text(str(exc), encoding="utf-8")
                return
            time.sleep(0.1)
