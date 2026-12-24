"""Engine-agnostic CUDA-Graph-safe Zero-Copy Token + 40-Layer MoE Record & Replay Core."""
from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import threading
import time
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

from bench.probes.shm_req_map import ReplayBundleStore, ShmRequestRegistry


@triton.jit
def _stage_packed_to_layer_major_i32_kernel(
    packed_in_ptr,   # [num_tokens, NUM_LAYERS, TOP_K] uint8 or int16 contiguous
    i32_out_ptr,     # [NUM_LAYERS, max_rows, TOP_K] int32 layer-major
    out_layer_stride,
    num_tokens,
    num_padded,
    NUM_LAYERS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    USE_VALID_PAD: tl.constexpr,
    BLOCK_TOK: tl.constexpr,
):
    layer_id = tl.program_id(0)
    tok_block = tl.program_id(1)
    tok_offs = tok_block * BLOCK_TOK + tl.arange(0, BLOCK_TOK)
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs[None, :] < TOP_K

    tok_mask = (tok_offs[:, None] < num_padded) & k_mask
    valid_mask = (tok_offs[:, None] < num_tokens) & k_mask

    in_idx = tok_offs[:, None] * (NUM_LAYERS * TOP_K) + layer_id * TOP_K + k_offs[None, :]
    vals = tl.load(packed_in_ptr + in_idx, mask=valid_mask, other=0).to(tl.int32)
    if USE_VALID_PAD:
        pad_vals = ((tok_offs[:, None] * 13 + layer_id * 7) + k_offs[None, :]) % NUM_EXPERTS
        out_vals = tl.where(valid_mask, vals, pad_vals)
    else:
        out_vals = tl.where(valid_mask, vals, -1)

    out_idx = layer_id * out_layer_stride + tok_offs[:, None] * TOP_K + k_offs[None, :]
    tl.store(i32_out_ptr + out_idx, out_vals, mask=tok_mask)


@triton.jit
def _pack_layer_major_i32_to_packed_kernel(
    i32_in_ptr,      # [NUM_LAYERS, max_rows, TOP_K] int32 layer-major
    in_layer_stride,
    packed_out_ptr,  # [num_tokens, NUM_LAYERS, TOP_K] uint8 or int16 contiguous
    num_tokens,
    NUM_LAYERS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    OUT_IS_I16: tl.constexpr,
    BLOCK_TOK: tl.constexpr,
):
    layer_id = tl.program_id(0)
    tok_block = tl.program_id(1)
    tok_offs = tok_block * BLOCK_TOK + tl.arange(0, BLOCK_TOK)
    k_offs = tl.arange(0, BLOCK_K)
    mask = (tok_offs[:, None] < num_tokens) & (k_offs[None, :] < TOP_K)

    in_idx = layer_id * in_layer_stride + tok_offs[:, None] * TOP_K + k_offs[None, :]
    raw_vals = tl.load(i32_in_ptr + in_idx, mask=mask, other=0)
    vals = raw_vals.to(tl.int16) if OUT_IS_I16 else raw_vals.to(tl.uint8)

    out_idx = tok_offs[:, None] * (NUM_LAYERS * TOP_K) + layer_id * TOP_K + k_offs[None, :]
    tl.store(packed_out_ptr + out_idx, vals, mask=mask)


_stage_u8_to_layer_major_i32_kernel = _stage_packed_to_layer_major_i32_kernel
_pack_layer_major_i32_to_u8_kernel = _pack_layer_major_i32_to_packed_kernel


def get_prompt_replay_mode() -> str:
    mode = os.environ.get("MOE_PROMPT_REPLAY_MODE", "override").strip().lower()
    return "live" if mode == "live" else "override"


DEFAULT_MAX_MODEL_LEN = 65536
STAGE_RING_DEPTH = 4
PIN_TOK_RING_DEPTH = 4
PIN_TOK_INIT_CAP = 4096


def clamp_replay_max_tokens(target_max: int, actual_prompt_len: int, max_model_len: int) -> int:
    target = max(1, int(target_max))
    if actual_prompt_len > 0 and max_model_len > 0 and (actual_prompt_len + target) > max_model_len:
        return max(0, int(max_model_len) - int(actual_prompt_len))
    return target


def extract_turn_valid_len(
    offset_info: Any,
    wt_rec: Any = None,
    lens_rec: Any = None,
) -> int | None:
    """Read optional per-turn `valid_len` from `dense_offsets` entry or worker/lens metadata."""
    if isinstance(offset_info, (list, tuple)) and len(offset_info) >= 3 and offset_info[2] is not None:
        return int(offset_info[2])
    if isinstance(offset_info, dict):
        for key in ("valid_len", "moe_valid_len"):
            if offset_info.get(key) is not None:
                return int(offset_info[key])
    for rec in (wt_rec, lens_rec):
        if isinstance(rec, dict):
            for key in ("valid_len", "moe_valid_len"):
                if rec.get(key) is not None:
                    return int(rec[key])
    return None


def _fill_deterministic_fallback(
    stage_np: np.ndarray,
    r_start: int,
    count: int,
    pos_start: int,
    num_layers: int,
    top_k: int,
    num_experts: int,
    packed_np_dtype: Any,
) -> None:
    if count <= 0:
        return
    tok_idx = (pos_start + np.arange(count, dtype=np.int32))[:, None, None]
    lay_idx = np.arange(num_layers, dtype=np.int32)[None, :, None]
    k_idx = np.arange(top_k, dtype=np.int32)[None, None, :]
    tok_vec = ((tok_idx * 13 + lay_idx * 7) + k_idx) % num_experts
    stage_np[r_start : r_start + count] = tok_vec.astype(packed_np_dtype, copy=False)


def fill_moe_replay_stage_slice(
    *,
    stage_np: np.ndarray,
    dense: np.ndarray,
    base_off: int,
    seq_cap: int,
    pos0: int,
    s_tok: int,
    r0: int,
    packed_np_dtype: Any,
    num_layers: int,
    top_k: int,
    num_experts: int,
    prompt_replay_mode: str = "override",
    p_rec: int = 0,
    p_actual: int = 0,
    valid_len: int | None = None,
) -> tuple[int, int, int]:
    """Copy scheduled slice `(pos0, s_tok)` into `stage_np[r0 : r0 + eff_s_tok]`.

    In `"override"` mode (or when `p_actual == p_rec` / lengths unavailable), performs the
    exact contiguous fast-path copy. In `"live"` mode with `p_actual != p_rec`, performs
    Decode-Anchored MoE Indexing:
      - Prefill `[pos0, min(pos0 + s_tok, p_actual))`:
        * `p_live < p_rec`: contiguous copy from `dense[base_off + p_live]`.
        * `p_rec <= p_live < p_actual`: vectorized modulo wrap strictly inside the recorded
          prefill tail `[max(0, p_rec - 64), p_rec)` (NEVER reads decode rows `[p_rec, seq_cap)`).
      - Decode `[max(pos0, p_actual), pos0 + s_tok)`:
        * Anchored at `moe_start = p_rec + (dec_start - p_actual)` so decode steps `0..C-1`
          receive bit-for-bit exact recorded decode expert IDs with zero drift.

    Returns `(fallback_rows, prefill_anchored_tokens, decode_anchored_tokens)`.
    """
    max_rows = int(stage_np.shape[0])
    if s_tok <= 0 or r0 < 0 or r0 >= max_rows:
        return 0, 0, 0
    eff_s_tok = min(int(s_tok), max_rows - int(r0))
    if eff_s_tok <= 0:
        return 0, 0, 0

    pos0 = max(0, int(pos0))
    base_off = int(base_off)
    seq_cap = max(0, int(seq_cap))
    eff_cap = min(seq_cap, max(0, int(valid_len))) if valid_len is not None else seq_cap
    p_rec = int(p_rec)
    p_actual = int(p_actual)

    if prompt_replay_mode != "live" or p_actual == p_rec or p_rec <= 0 or p_actual <= 0:
        avail = max(0, min(eff_s_tok, eff_cap - pos0))
        if avail > 0:
            src_s = dense[base_off + pos0 : base_off + pos0 + avail]
            stage_np[r0 : r0 + avail] = (
                src_s.astype(packed_np_dtype, copy=False)
                if src_s.dtype != packed_np_dtype
                else src_s
            )
        fallback_rows = eff_s_tok - avail
        if fallback_rows > 0:
            _fill_deterministic_fallback(
                stage_np,
                r0 + avail,
                fallback_rows,
                pos0 + avail,
                num_layers,
                top_k,
                num_experts,
                packed_np_dtype,
            )
        return fallback_rows, 0, 0

    slice_end = pos0 + eff_s_tok
    fallback_rows = 0
    prefill_anchored = 0
    decode_anchored = 0

    # 1) Prefill portion [pos0, pre_end)
    pre_end = min(slice_end, p_actual)
    if pos0 < pre_end:
        rec_pre_limit = min(p_rec, eff_cap)
        direct_end = min(pre_end, rec_pre_limit)
        if pos0 < direct_end:
            n_direct = direct_end - pos0
            src_s = dense[base_off + pos0 : base_off + direct_end]
            stage_np[r0 : r0 + n_direct] = (
                src_s.astype(packed_np_dtype, copy=False)
                if src_s.dtype != packed_np_dtype
                else src_s
            )

        tail_start = max(pos0, rec_pre_limit)
        if tail_start < pre_end:
            n_extra = pre_end - tail_start
            r_tail = r0 + (tail_start - pos0)
            if rec_pre_limit > 0 and not (valid_len is not None and eff_cap < p_rec):
                window = min(rec_pre_limit, 64)
                tail_view = dense[base_off + rec_pre_limit - window : base_off + rec_pre_limit]
                if tail_view.dtype != packed_np_dtype:
                    tail_view = tail_view.astype(packed_np_dtype, copy=False)
                p_live_arr = np.arange(tail_start, pre_end, dtype=np.int64)
                local_idx = (window - 1) - ((p_live_arr - rec_pre_limit) % window)
                stage_np[r_tail : r_tail + n_extra] = tail_view[local_idx]
                prefill_anchored += n_extra
            else:
                _fill_deterministic_fallback(
                    stage_np,
                    r_tail,
                    n_extra,
                    tail_start,
                    num_layers,
                    top_k,
                    num_experts,
                    packed_np_dtype,
                )
                fallback_rows += n_extra

    # 2) Decode portion [dec_start, slice_end)
    dec_start = max(pos0, p_actual)
    if dec_start < slice_end:
        n_dec = slice_end - dec_start
        r_dec = r0 + (dec_start - pos0)
        decode_step_0 = dec_start - p_actual
        moe_start = p_rec + decode_step_0
        avail = max(0, min(n_dec, eff_cap - moe_start))
        if avail > 0:
            src_d = dense[base_off + moe_start : base_off + moe_start + avail]
            stage_np[r_dec : r_dec + avail] = (
                src_d.astype(packed_np_dtype, copy=False)
                if src_d.dtype != packed_np_dtype
                else src_d
            )
            decode_anchored += avail
        if avail < n_dec:
            rem_fb = n_dec - avail
            fallback_rows += rem_fb
            _fill_deterministic_fallback(
                stage_np,
                r_dec + avail,
                rem_fb,
                dec_start + avail,
                num_layers,
                top_k,
                num_experts,
                packed_np_dtype,
            )

    return fallback_rows, prefill_anchored, decode_anchored


class BatchStepTraceWriter:
    """Emits `gpu-worker-steps.jsonl` compatible with 4-Way Audit & Waveform Viewer."""

    def __init__(self, path_str: str | None) -> None:
        self.path = Path(path_str) if path_str else None
        self._stream = None
        self._step = 0
        self._last_at_ns = 0
        self._known_prompt_lens: dict[str, int] = {}
        self._active_reqs: set[str] = set()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._stream = self.path.open("a", encoding="utf-8", buffering=1)

    def close(self) -> None:
        st = self._stream
        self._stream = None
        if st is not None:
            try:
                st.close()
            except Exception:
                pass

    def emit_step(
        self,
        *,
        before_ns: int,
        slices: list[tuple[str | None, int, int, int, int]],
        prompt_lens_hint: dict[str, int] | None = None,
    ) -> None:
        if self._stream is None or not slices:
            return
        at_ns = time.monotonic_ns()
        if at_ns <= self._last_at_ns:
            at_ns = self._last_at_ns + 1
        self._last_at_ns = at_ns
        if before_ns >= at_ns:
            before_ns = at_ns - 1

        tokens_by_req: dict[str, int] = {}
        prefill_by_req: dict[str, int] = {}
        computed_by_req: dict[str, int] = {}
        new_requests: dict[str, dict[str, int]] = {}

        for canonical_rid, pos0, s_tok, _, _ in slices:
            if canonical_rid is None or s_tok <= 0:
                continue
            p_len = (prompt_lens_hint or {}).get(canonical_rid) or self._known_prompt_lens.get(canonical_rid)
            if p_len is None:
                p_len = pos0 + s_tok if s_tok > 1 else pos0
            if canonical_rid not in self._known_prompt_lens:
                self._known_prompt_lens[canonical_rid] = int(p_len)
                new_requests[canonical_rid] = {
                    "prompt_length": int(p_len),
                    "computed_before": int(min(pos0, p_len)),
                }
            self._active_reqs.add(canonical_rid)
            prefill_part = max(0, min(int(s_tok), int(p_len) - int(pos0)))
            tokens_by_req[canonical_rid] = tokens_by_req.get(canonical_rid, 0) + int(s_tok)
            prefill_by_req[canonical_rid] = prefill_by_req.get(canonical_rid, 0) + int(prefill_part)
            computed_by_req[canonical_rid] = int(pos0) + int(s_tok)

        if not tokens_by_req:
            return

        self._step += 1
        rec = {
            "step": self._step,
            "before_ns": before_ns,
            "at_ns": at_ns,
            "scheduled_tokens": sum(tokens_by_req.values()),
            "new_requests": new_requests,
            # Kept as empty lists for JSONL wire-schema compatibility; evaluator gates reporting
            # on `EngineCapabilities.has_worker_preemption_events` so uninstrumented engines report None.
            "resumed_request_ids": [],
            "preempted_request_ids": [],
            "finished_request_ids": [],
            "tokens_by_request": tokens_by_req,
            "prefill_by_request": prefill_by_req,
            "computed_tokens_by_request": computed_by_req,
        }
        self._stream.write(json.dumps(rec, separators=(",", ":")) + "\n")


class ZeroCopyMoEProbeCore:
    """Shared CUDA-Graph-safe Zero-Copy Token & 40-Layer MoE Record/Replay Engine Core."""

    def __init__(
        self,
        *,
        engine_name: str,
        device: torch.device | str = "cuda:0",
        num_layers: int = 40,
        top_k: int = 8,
        num_experts: int = 256,
        pad_expert_mode: str = "neg_one",
        stop_token_ids: Any = None,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        self.engine_name = engine_name
        self.device = torch.device(device)
        self._is_cuda = bool(self.device.type == "cuda")
        self._use_pin_memory = bool(self._is_cuda and torch.cuda.is_available())
        self.num_layers = int(num_layers)
        self.top_k = int(top_k)
        self.block_k = int(triton.next_power_of_2(max(1, self.top_k)))
        self.num_experts = int(num_experts)
        self.tp_rank = int(tp_rank)
        self.tp_size = max(1, int(tp_size))
        self.is_leader = (self.tp_rank == 0)
        self.use_i16 = bool(self.num_experts > 256)
        self.packed_torch_dtype = torch.int16 if self.use_i16 else torch.uint8
        self.packed_np_dtype = np.int16 if self.use_i16 else np.uint8
        self.save_np_dtype = np.uint16 if self.use_i16 else np.uint8
        self.use_valid_pad = bool(pad_expert_mode == "valid_template")
        self.probe_mode = os.environ.get("MOE_PROBE_MODE", "off").strip()
        trace_dir_str = os.environ.get("MOE_TRACE_DIR", "").strip()
        self.trace_dir = Path(trace_dir_str) if trace_dir_str else None
        self.max_rows = int(os.environ.get("MOE_MAX_ROWS", "65536"))

        self.req_registry = ShmRequestRegistry(self.trace_dir)
        self.step_writer = BatchStepTraceWriter(os.environ.get("AGENT_BATCH_TRACE") if self.is_leader else None)
        self.suppress_depth = 0
        self._cmd_lock = threading.Lock()

        self._prompt_replay_mode = get_prompt_replay_mode()
        self.prompt_replay_mode = self._prompt_replay_mode
        self.token_verified_count = 0
        self.token_drift_mismatches: list[dict[str, Any]] = []
        self.prompt_exact_match_count = 0
        self.prompt_drift_count = 0
        self.prompt_drift_details: list[dict[str, Any]] = []
        self.output_verified_count = 0
        self.output_token_drift_mismatches: list[dict[str, Any]] = []
        self.output_overrun_tokens = 0
        self.speculative_overrun_tokens = 0
        self.output_overrun_details: list[dict[str, Any]] = []
        self.stop_token_ids: frozenset[int] = (
            frozenset(int(t) for t in stop_token_ids) if stop_token_ids else frozenset()
        )
        self.replay_moe_steps = 0
        self.replay_moe_total_tokens = 0
        self.replay_moe_fallback_rows = 0
        self.replay_moe_prefill_anchored_tokens = 0
        self.replay_moe_decode_anchored_tokens = 0
        self.replay_moe_unmatched_tokens = 0
        self._prompt_lens_map: dict[str, int] = {}
        self._recorded_prompt_lens: dict[str, int] = {}
        self._actual_prompt_lens: dict[str, int] = {}
        self._admitted_cids: set[str] = set()
        self._step_unmatched_ranges: list[tuple[int, int]] = []
        self._step_has_unmatched: bool = False
        self._unmatched_mask_gpu: torch.Tensor | None = None
        self._last_unmatched_mask_end = 0
        self._unmatched_mask_stage_ring: list[torch.Tensor] = []
        self._unmatched_mask_stage_ring_np: list[np.ndarray] = []
        self._stage_u8_ring: list[torch.Tensor] = []
        self._stage_u8_ring_np: list[np.ndarray] = []
        self._stage_events: list[Any] = []
        self._stage_event_recorded: list[bool] = []
        self._stage_slot = 0
        self._moe_d2h_done_event: Any = None
        self._moe_d2h_pending = False

        # Per-request active token replay cursors: canonical_rid -> (expected_Y_list, next_idx)
        self._replay_y_seqs: dict[str, list[int]] = {}
        self._replay_y_cursor: dict[str, int] = {}
        self._pin_tok_ring = [
            torch.empty((PIN_TOK_INIT_CAP,), dtype=torch.int64, pin_memory=self._use_pin_memory)
            for _ in range(PIN_TOK_RING_DEPTH)
        ]
        self._pin_tok_ring_np = [b.numpy() for b in self._pin_tok_ring]
        self._pin_idx_ring = [
            torch.empty((PIN_TOK_INIT_CAP,), dtype=torch.int64, pin_memory=self._use_pin_memory)
            for _ in range(PIN_TOK_RING_DEPTH)
        ]
        self._pin_idx_ring_np = [b.numpy() for b in self._pin_idx_ring]
        self._pin_tok_gpu_ring: list[torch.Tensor | None] = [None] * PIN_TOK_RING_DEPTH
        self._pin_idx_gpu_ring: list[torch.Tensor | None] = [None] * PIN_TOK_RING_DEPTH
        self._pin_tok_events: list[Any] = [None] * PIN_TOK_RING_DEPTH
        self._pin_tok_event_recorded: list[bool] = [False] * PIN_TOK_RING_DEPTH
        self._pin_tok_slot = 0
        self._pin_tok_buf = self._pin_tok_ring[0]
        self._pin_tok_np = self._pin_tok_ring_np[0]
        self._pin_idx_buf = self._pin_idx_ring[0]
        self._pin_idx_np = self._pin_idx_ring_np[0]

        self._record_active = bool(self.probe_mode in ("record", "record_solo") and self.is_leader)
        self._moe_buffers_allocated = False
        self.moe_static_buf: Any = None
        self.moe_gpu_u8_scratch: Any = None
        self.moe_gpu_packed_scratch: Any = None

        if self.probe_mode == "off" or (self.probe_mode in ("record", "record_solo") and not self.is_leader):
            self.bundle = None
            return

        if self._record_active or self.probe_mode == "replay_moe":
            # Allocate static [L, max_rows, K] int32 buffer for CUDA Graph pointer stability
            lay_idx = torch.arange(self.num_layers, device=self.device, dtype=torch.int32).view(self.num_layers, 1, 1)
            rows_idx = torch.arange(self.max_rows, device=self.device, dtype=torch.int32).view(1, self.max_rows, 1)
            k_idx = torch.arange(self.top_k, device=self.device, dtype=torch.int32).view(1, 1, self.top_k)
            self.moe_static_buf = ((rows_idx * 13 + lay_idx * 7) + k_idx) % self.num_experts
            del lay_idx, rows_idx, k_idx
            self.moe_gpu_u8_scratch = torch.empty(
                (self.max_rows, self.num_layers, self.top_k), dtype=self.packed_torch_dtype, device=self.device
            )
            self.moe_gpu_packed_scratch = self.moe_gpu_u8_scratch
            self._moe_buffers_allocated = True

        self._pending_slices: list[tuple[str, int, int, int, int]] | None = None
        self._pending_num_tokens: int = 0

        if self._record_active:
            assert self.trace_dir is not None, "MOE_TRACE_DIR required for record/record_solo"
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            arena_tokens = int(os.environ.get("MOE_CAPTURE_ARENA_TOKENS", "1000000"))
            self._capture_arena = torch.empty(
                (arena_tokens, self.num_layers, self.top_k),
                dtype=self.packed_torch_dtype,
                pin_memory=self._use_pin_memory,
            )
            self._capture_cursor = 0
            self._overflow_chunks: list[np.ndarray] = []
            self._overflow_cursor = 0
            self._capture_steps: list[tuple[list[tuple[str, int, int, int, int]], int, int]] = []
            self._moe_d2h_stream = torch.cuda.Stream(device=self.device) if self._is_cuda else None
            self._moe_d2h_done_event = torch.cuda.Event() if self._is_cuda else None
            self._moe_d2h_pending = False
            self._rec_X: dict[str, list[int]] = {}
            self._rec_Y: dict[str, list[int]] = {}
            self._flushed = False
            self._recording_enabled = (self.probe_mode != "record_solo")
            self.bundle = None

            if self.probe_mode == "record_solo":
                threading.Thread(
                    target=self._watch_solo_task_commands,
                    name=f"{self.engine_name}-solo-ipc-watcher",
                    daemon=True,
                ).start()
            else:
                threading.Thread(
                    target=self._watch_flush_signal,
                    name=f"{self.engine_name}-flush-watcher",
                    daemon=True,
                ).start()

        elif self.probe_mode in ("replay_non_moe", "replay_moe"):
            assert self.trace_dir is not None, "MOE_TRACE_DIR required for replay modes"
            self.bundle = ReplayBundleStore(
                self.trace_dir, load_moe=(self.probe_mode == "replay_moe")
            )
            if self.probe_mode == "replay_moe":
                self._stage_u8_ring = [
                    torch.zeros(
                        (self.max_rows, self.num_layers, self.top_k),
                        dtype=self.packed_torch_dtype,
                        pin_memory=self._use_pin_memory,
                    )
                    for _ in range(STAGE_RING_DEPTH)
                ]
                self._stage_u8_ring_np = [b.numpy() for b in self._stage_u8_ring]
                self._stage_u8 = self._stage_u8_ring[0]
                self._stage_u8_np = self._stage_u8_ring_np[0]
                self._unmatched_mask_gpu = torch.zeros((self.max_rows,), dtype=torch.bool, device=self.device)
                self._unmatched_mask_stage_ring = [
                    torch.zeros((self.max_rows,), dtype=torch.bool, pin_memory=self._use_pin_memory)
                    for _ in range(STAGE_RING_DEPTH)
                ]
                self._unmatched_mask_stage_ring_np = [b.numpy() for b in self._unmatched_mask_stage_ring]
                self._stage_events = [torch.cuda.Event() for _ in range(STAGE_RING_DEPTH)] if self._is_cuda else []
                self._stage_event_recorded = [False] * STAGE_RING_DEPTH
                self._stage_slot = 0
            self._flushed = False
            if self.is_leader:
                threading.Thread(
                    target=self._watch_flush_signal,
                    name=f"{self.engine_name}-replay-audit-watcher",
                    daemon=True,
                ).start()
        else:
            self.bundle = None

    def warmup_triton_kernels(self) -> None:
        if not self._moe_buffers_allocated or not self._is_cuda:
            return
        grid = (self.num_layers, 1)
        if self.probe_mode == "replay_moe":
            _stage_packed_to_layer_major_i32_kernel[grid](
                self.moe_gpu_u8_scratch,
                self.moe_static_buf,
                self.moe_static_buf.stride(0),
                0,
                16,
                NUM_LAYERS=self.num_layers,
                TOP_K=self.top_k,
                BLOCK_K=self.block_k,
                NUM_EXPERTS=self.num_experts,
                USE_VALID_PAD=self.use_valid_pad,
                BLOCK_TOK=64,
            )
        elif self._record_active:
            _pack_layer_major_i32_to_packed_kernel[grid](
                self.moe_static_buf,
                self.moe_static_buf.stride(0),
                self.moe_gpu_u8_scratch,
                16,
                NUM_LAYERS=self.num_layers,
                TOP_K=self.top_k,
                BLOCK_K=self.block_k,
                OUT_IS_I16=self.use_i16,
                BLOCK_TOK=64,
            )
        torch.cuda.synchronize(self.device)

    def resolve_and_admit_request(
        self,
        internal_id: Any,
        actual_X: list[int],
        *,
        explicit_canonical_rid: str | None = None,
        is_resumed: bool = False,
    ) -> str | None:
        """Resolve canonical `chatcmpl-...` ID, record or verify `X_r`, and prime `Y_r` cursor."""
        if self.suppress_depth > 0:
            return None
        cid = explicit_canonical_rid or self.req_registry.resolve(internal_id)
        if cid is None and self.bundle is not None:
            cid = self.bundle.pop_by_prompt_hash(actual_X)
            if cid is not None and self.is_leader:
                self.req_registry.register(internal_id, cid)
        if cid is None:
            return None

        if cid not in self._prompt_lens_map:
            self._prompt_lens_map[cid] = len(actual_X)
        if cid not in self._actual_prompt_lens:
            self._actual_prompt_lens[cid] = len(actual_X)
        p_orig = self._actual_prompt_lens[cid]

        if self._record_active:
            if getattr(self, "_recording_enabled", True) and cid not in self._rec_X:
                self._rec_X[cid] = [int(t) for t in actual_X]
                self._rec_Y.setdefault(cid, [])
        elif self.probe_mode in ("replay_non_moe", "replay_moe") and self.bundle is not None:
            exp_X, exp_Y, _ = self.bundle.get_turn_spec(cid)
            if exp_X is not None:
                if cid not in self._admitted_cids:
                    self._admitted_cids.add(cid)
                    self._recorded_prompt_lens[cid] = len(exp_X)
                    if list(actual_X) != exp_X:
                        if self._prompt_replay_mode == "live":
                            self.prompt_drift_count += 1
                            if len(self.prompt_drift_details) < 100:
                                self.prompt_drift_details.append(
                                    {
                                        "base_id": cid,
                                        "actual_len": len(actual_X),
                                        "expected_len": len(exp_X),
                                        "len_delta": len(actual_X) - len(exp_X),
                                    }
                                )
                            self.token_verified_count += 1
                        else:
                            self.token_drift_mismatches.append(
                                {
                                    "base_id": cid,
                                    "actual_len": len(actual_X),
                                    "expected_len": len(exp_X),
                                }
                            )
                    else:
                        self.prompt_exact_match_count += 1
                        self.token_verified_count += 1
                if exp_Y is not None:
                    self._replay_y_seqs.setdefault(cid, exp_Y)
                    self._replay_y_cursor.setdefault(cid, 0)
                    resumed_k = max(0, len(actual_X) - p_orig)
                    if is_resumed or resumed_k > 0:
                        self._replay_y_cursor[cid] = resumed_k
        return cid

    def on_step_begin(
        self,
        slices: list[tuple[str | None, int, int, int, int]],
        num_tokens: int,
        num_padded: int | None = None,
    ) -> int:
        """Call right before model forward. Returns `before_ns` for step trace writer."""
        before_ns = time.monotonic_ns()
        self._step_unmatched_ranges.clear()
        self._step_has_unmatched = False
        if self.suppress_depth > 0 or not slices or num_tokens <= 0:
            if self.suppress_depth <= 0:
                last_end = int(getattr(self, "_last_unmatched_mask_end", 0))
                unmatched_gpu = getattr(self, "_unmatched_mask_gpu", None)
                if unmatched_gpu is not None and last_end > 0:
                    unmatched_gpu[: min(last_end, int(unmatched_gpu.shape[0]))].zero_()
                    self._last_unmatched_mask_end = 0
            self._pending_slices = None
            self._pending_num_tokens = 0
            return before_ns

        eff_padded = min(
            self.max_rows,
            int(num_padded) if (num_padded is not None and num_padded >= num_tokens) else int(num_tokens),
        )

        if self._record_active:
            if getattr(self, "_recording_enabled", True):
                rec_slices = [s for s in slices if s[0] is not None]
                self._pending_slices = rec_slices if rec_slices else None
                self._pending_num_tokens = int(num_tokens) if rec_slices else 0
        elif (
            self.probe_mode == "replay_moe"
            and self._moe_buffers_allocated
            and self.bundle is not None
            and self.bundle.dense_experts is not None
        ):
            dense = self.bundle.dense_experts
            offsets = self.bundle.dense_offsets
            if num_tokens <= self.max_rows:
                slot = self._stage_slot % STAGE_RING_DEPTH
                self._stage_slot += 1
                if self._is_cuda and self._stage_events and self._stage_event_recorded[slot]:
                    self._stage_events[slot].synchronize()
                stage_t = self._stage_u8_ring[slot]
                stage_np = self._stage_u8_ring_np[slot]
                mask_t = self._unmatched_mask_stage_ring[slot] if self._unmatched_mask_stage_ring else None
                mask_np = self._unmatched_mask_stage_ring_np[slot] if self._unmatched_mask_stage_ring_np else None
                last_end = int(getattr(self, "_last_unmatched_mask_end", 0))
                mask_end = min(self.max_rows, max(eff_padded, last_end))
                cur_max_unmatched_end = 0
                if mask_np is not None:
                    mask_np[:mask_end] = False
                for cid, pos0, s_tok, r0, _ in slices:
                    if s_tok <= 0 or r0 < 0 or r0 >= self.max_rows:
                        continue
                    eff_s_tok = min(int(s_tok), self.max_rows - int(r0))
                    if eff_s_tok <= 0:
                        continue
                    self.replay_moe_total_tokens += eff_s_tok
                    info = offsets.get(cid) if cid is not None else None
                    if info is not None and cid is not None:
                        if isinstance(info, dict):
                            base_off = int(info.get("offset", info.get("base_off", 0)))
                            seq_cap = int(info.get("len", info.get("seq_cap", 0)))
                        else:
                            base_off, seq_cap = int(info[0]), int(info[1])
                        wt_rec = self.bundle.worker_tokens.get(cid)
                        lens_rec = self.bundle.turn_output_lens.get(cid)
                        p_rec = self._recorded_prompt_lens.get(cid, 0)
                        if p_rec <= 0 and wt_rec and wt_rec.get("X"):
                            p_rec = len(wt_rec["X"])
                            self._recorded_prompt_lens[cid] = p_rec
                        p_actual = self._actual_prompt_lens.get(cid, self._prompt_lens_map.get(cid, 0))
                        valid_len = extract_turn_valid_len(info, wt_rec, lens_rec)
                        fb, pre_anc, dec_anc = fill_moe_replay_stage_slice(
                            stage_np=stage_np,
                            dense=dense,
                            base_off=base_off,
                            seq_cap=seq_cap,
                            pos0=pos0,
                            s_tok=eff_s_tok,
                            r0=r0,
                            packed_np_dtype=self.packed_np_dtype,
                            num_layers=self.num_layers,
                            top_k=self.top_k,
                            num_experts=self.num_experts,
                            prompt_replay_mode=self._prompt_replay_mode,
                            p_rec=p_rec,
                            p_actual=p_actual,
                            valid_len=valid_len,
                        )
                        self.replay_moe_fallback_rows += fb
                        self.replay_moe_prefill_anchored_tokens += pre_anc
                        self.replay_moe_decode_anchored_tokens += dec_anc
                    else:
                        _fill_deterministic_fallback(
                            stage_np,
                            r0,
                            eff_s_tok,
                            max(0, int(pos0)),
                            self.num_layers,
                            self.top_k,
                            self.num_experts,
                            self.packed_np_dtype,
                        )
                        if self._prompt_replay_mode == "live":
                            self.replay_moe_unmatched_tokens += eff_s_tok
                            u1 = r0 + eff_s_tok
                            self._step_unmatched_ranges.append((r0, u1))
                            self._step_has_unmatched = True
                            if mask_np is not None:
                                mask_np[r0:u1] = True
                            if u1 > cur_max_unmatched_end:
                                cur_max_unmatched_end = u1
                        else:
                            self.replay_moe_fallback_rows += eff_s_tok
                unmatched_gpu = getattr(self, "_unmatched_mask_gpu", None)
                if unmatched_gpu is not None and mask_t is not None:
                    copy_end = min(mask_end, int(unmatched_gpu.shape[0]), int(mask_t.shape[0]))
                    unmatched_gpu[:copy_end].copy_(
                        mask_t[:copy_end], non_blocking=self._is_cuda
                    )
                    self._last_unmatched_mask_end = cur_max_unmatched_end
                elif unmatched_gpu is not None and last_end > 0:
                    unmatched_gpu[: min(last_end, int(unmatched_gpu.shape[0]))].zero_()
                    self._last_unmatched_mask_end = 0
                self.moe_gpu_u8_scratch[:num_tokens].copy_(
                    stage_t[:num_tokens], non_blocking=self._is_cuda
                )
                if self._is_cuda:
                    if self._stage_events:
                        self._stage_events[slot].record(torch.cuda.current_stream(self.device))
                        self._stage_event_recorded[slot] = True
                    grid = (self.num_layers, triton.cdiv(max(1, eff_padded), 64))
                    _stage_packed_to_layer_major_i32_kernel[grid](
                        self.moe_gpu_u8_scratch,
                        self.moe_static_buf,
                        self.moe_static_buf.stride(0),
                        int(num_tokens),
                        eff_padded,
                        NUM_LAYERS=self.num_layers,
                        TOP_K=self.top_k,
                        BLOCK_K=self.block_k,
                        NUM_EXPERTS=self.num_experts,
                        USE_VALID_PAD=self.use_valid_pad,
                        BLOCK_TOK=64,
                    )
                else:
                    self.moe_static_buf[:, :num_tokens, :].copy_(
                        self.moe_gpu_u8_scratch[:num_tokens].permute(1, 0, 2).to(torch.int32)
                    )
                    if eff_padded > num_tokens:
                        if self.use_valid_pad:
                            lay_i = torch.arange(self.num_layers, dtype=torch.int32).view(self.num_layers, 1, 1)
                            tok_i = torch.arange(num_tokens, eff_padded, dtype=torch.int32).view(1, -1, 1)
                            k_i = torch.arange(self.top_k, dtype=torch.int32).view(1, 1, self.top_k)
                            self.moe_static_buf[:, num_tokens:eff_padded, :].copy_(
                                ((tok_i * 13 + lay_i * 7) + k_i) % self.num_experts
                            )
                        else:
                            self.moe_static_buf[:, num_tokens:eff_padded, :].fill_(-1)
                self.replay_moe_steps += 1
            else:
                last_end = int(getattr(self, "_last_unmatched_mask_end", 0))
                unmatched_gpu = getattr(self, "_unmatched_mask_gpu", None)
                if unmatched_gpu is not None and last_end > 0:
                    unmatched_gpu[: min(last_end, int(unmatched_gpu.shape[0]))].zero_()
                    self._last_unmatched_mask_end = 0

        return before_ns

    def record_or_replay_layer_topk(
        self,
        layer_id: int,
        native_topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """CUDA-Graph-safe in-graph hook for layer `layer_id` (`0..39`)."""
        if not self._moe_buffers_allocated or self.suppress_depth > 0:
            return native_topk_ids
        n = int(native_topk_ids.shape[0])
        if n <= 0 or n > self.max_rows:
            return native_topk_ids
        if self._record_active:
            self.moe_static_buf[layer_id, :n].copy_(native_topk_ids)
            return native_topk_ids
        if self.probe_mode == "replay_moe":
            out = self.moe_static_buf[layer_id, :n]
            replay_t = out if out.dtype == native_topk_ids.dtype else out.to(dtype=native_topk_ids.dtype)
            unmatched_gpu = getattr(self, "_unmatched_mask_gpu", None)
            if unmatched_gpu is not None:
                # Branchless, CUDA-Graph-identical selection regardless of unmatched requests.
                mask = unmatched_gpu[:n].unsqueeze(-1)
                return torch.where(mask, native_topk_ids, replay_t)
            if self._step_has_unmatched:
                merged = replay_t.clone()
                for u0, u1 in self._step_unmatched_ranges:
                    if u0 < n:
                        eu1 = min(u1, n)
                        if eu1 > u0:
                            merged[u0:eu1].copy_(native_topk_ids[u0:eu1])
                return merged
            return replay_t
        return native_topk_ids

    def on_step_end(
        self,
        *,
        before_ns: int,
        slices: list[tuple[str | None, int, int, int, int]],
        main_stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Call right after model forward to pack recorded MoE arena asynchronously and log step."""
        if self.suppress_depth > 0 or not slices:
            self._pending_slices = None
            self._pending_num_tokens = 0
            return

        self.step_writer.emit_step(
            before_ns=before_ns,
            slices=slices,
            prompt_lens_hint=self._prompt_lens_map,
        )

        if (
            self._record_active
            and getattr(self, "_recording_enabled", True)
            and self._pending_slices is not None
            and self._pending_num_tokens > 0
        ):
            n_tok = self._pending_num_tokens
            if n_tok <= self.max_rows and self._is_cuda and self._moe_d2h_stream is not None:
                st = main_stream or torch.cuda.current_stream(self.device)
                grid = (self.num_layers, triton.cdiv(n_tok, 64))
                with torch.cuda.stream(st):
                    if self._moe_d2h_pending and self._moe_d2h_done_event is not None:
                        st.wait_event(self._moe_d2h_done_event)
                    _pack_layer_major_i32_to_packed_kernel[grid](
                        self.moe_static_buf,
                        self.moe_static_buf.stride(0),
                        self.moe_gpu_u8_scratch,
                        n_tok,
                        NUM_LAYERS=self.num_layers,
                        TOP_K=self.top_k,
                        BLOCK_K=self.block_k,
                        OUT_IS_I16=self.use_i16,
                        BLOCK_TOK=64,
                    )
                cur = self._capture_cursor
                cap = self._capture_arena.shape[0]
                if cur + n_tok <= cap:
                    with torch.cuda.stream(self._moe_d2h_stream):
                        self._moe_d2h_stream.wait_stream(st)
                        self._capture_arena[cur : cur + n_tok].copy_(
                            self.moe_gpu_u8_scratch[:n_tok], non_blocking=True
                        )
                        if self._moe_d2h_done_event is not None:
                            self._moe_d2h_done_event.record(self._moe_d2h_stream)
                            self._moe_d2h_pending = True
                    global_cur = self._overflow_cursor + cur
                    self._capture_steps.append((self._pending_slices, global_cur, n_tok))
                    self._capture_cursor = cur + n_tok
                else:
                    self._moe_d2h_stream.synchronize()
                    self._moe_d2h_pending = False
                    if cur > 0:
                        self._overflow_chunks.append(self._capture_arena[:cur].numpy().copy())
                        self._overflow_cursor += cur
                        self._capture_cursor = 0
                    with torch.cuda.stream(self._moe_d2h_stream):
                        self._moe_d2h_stream.wait_stream(st)
                        self._capture_arena[0:n_tok].copy_(
                            self.moe_gpu_u8_scratch[:n_tok], non_blocking=True
                        )
                        if self._moe_d2h_done_event is not None:
                            self._moe_d2h_done_event.record(self._moe_d2h_stream)
                            self._moe_d2h_pending = True
                    global_cur = self._overflow_cursor
                    self._capture_steps.append((self._pending_slices, global_cur, n_tok))
                    self._capture_cursor = n_tok
            self._pending_slices = None
            self._pending_num_tokens = 0

    def stage_and_copy_token_overrides(
        self,
        target_device: torch.device | str,
        target_dtype: torch.dtype,
        override_indices: list[int],
        override_vals: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage `(indices, values)` through a 4-slot pinned host + device ring with CUDA Event sync."""
        dev = torch.device(target_device)
        dst_is_cuda = bool(dev.type == "cuda")
        pin_mem = bool(dst_is_cuda and torch.cuda.is_available())
        n_ov = len(override_indices)

        slot = self._pin_tok_slot % PIN_TOK_RING_DEPTH
        self._pin_tok_slot += 1
        if dst_is_cuda and self._pin_tok_event_recorded[slot] and self._pin_tok_events[slot] is not None:
            self._pin_tok_events[slot].synchronize()

        cur_cap = int(self._pin_tok_ring[slot].shape[0])
        if n_ov > cur_cap or (pin_mem and not self._pin_tok_ring[slot].is_pinned()):
            new_cap = max(n_ov, cur_cap * 2 if n_ov > cur_cap else cur_cap)
            self._pin_tok_ring[slot] = torch.empty((new_cap,), dtype=torch.int64, pin_memory=pin_mem)
            self._pin_tok_ring_np[slot] = self._pin_tok_ring[slot].numpy()
            self._pin_idx_ring[slot] = torch.empty((new_cap,), dtype=torch.int64, pin_memory=pin_mem)
            self._pin_idx_ring_np[slot] = self._pin_idx_ring[slot].numpy()
            if slot == 0:
                self._pin_tok_buf = self._pin_tok_ring[0]
                self._pin_tok_np = self._pin_tok_ring_np[0]
                self._pin_idx_buf = self._pin_idx_ring[0]
                self._pin_idx_np = self._pin_idx_ring_np[0]

        host_tok_np = self._pin_tok_ring_np[slot]
        host_idx_np = self._pin_idx_ring_np[slot]
        host_tok_np[:n_ov] = override_vals
        host_idx_np[:n_ov] = override_indices
        host_tok = self._pin_tok_ring[slot][:n_ov]
        host_idx = self._pin_idx_ring[slot][:n_ov]

        if not dst_is_cuda:
            idx_out = host_idx.clone() if dev.type == "cpu" else host_idx.to(device=dev)
            val_out = host_tok.to(dtype=target_dtype, copy=True) if dev.type == "cpu" else host_tok.to(device=dev, dtype=target_dtype)
            return idx_out, val_out

        dev_tok_buf = self._pin_tok_gpu_ring[slot]
        dev_idx_buf = self._pin_idx_gpu_ring[slot]
        if (
            dev_tok_buf is None
            or dev_idx_buf is None
            or dev_tok_buf.device != dev
            or int(dev_tok_buf.shape[0]) < n_ov
        ):
            alloc_cap = int(self._pin_tok_ring[slot].shape[0])
            dev_tok_buf = torch.empty((alloc_cap,), dtype=torch.int64, device=dev)
            dev_idx_buf = torch.empty((alloc_cap,), dtype=torch.int64, device=dev)
            self._pin_tok_gpu_ring[slot] = dev_tok_buf
            self._pin_idx_gpu_ring[slot] = dev_idx_buf

        dev_tok = dev_tok_buf[:n_ov]
        dev_idx = dev_idx_buf[:n_ov]
        dev_tok.copy_(host_tok, non_blocking=True)
        dev_idx.copy_(host_idx, non_blocking=True)
        ev = self._pin_tok_events[slot]
        if ev is None:
            ev = torch.cuda.Event()
            self._pin_tok_events[slot] = ev
        ev.record(torch.cuda.current_stream(dev))
        self._pin_tok_event_recorded[slot] = True
        gpu_vals = dev_tok if target_dtype == torch.int64 else dev_tok.to(dtype=target_dtype)
        return dev_idx, gpu_vals

    def apply_sampled_tokens_hook(
        self,
        canonical_rids_in_batch: list[str | None],
        sampled_token_ids_gpu: torch.Tensor,
    ) -> torch.Tensor:
        """Post-sampler hook: record `Y_r` in `record_solo`, or overwrite `sampled_token_ids_gpu` in `replay_*`."""
        if self.suppress_depth > 0 or not canonical_rids_in_batch:
            return sampled_token_ids_gpu

        bsz = len(canonical_rids_in_batch)
        if self._record_active and getattr(self, "_recording_enabled", True):
            cpu_toks = sampled_token_ids_gpu[:bsz].detach().to("cpu").tolist()
            for cid, tok in zip(canonical_rids_in_batch, cpu_toks):
                if cid is not None:
                    val = int(tok[0]) if isinstance(tok, list) else int(tok)
                    self._rec_Y.setdefault(cid, []).append(val)
            return sampled_token_ids_gpu

        if self.probe_mode in ("replay_non_moe", "replay_moe"):
            any_override = False
            override_indices: list[int] = []
            override_vals: list[int] = []
            for row_i, cid in enumerate(canonical_rids_in_batch):
                if cid is None:
                    continue
                y_seq = self._replay_y_seqs.get(cid)
                if not y_seq:
                    continue
                cur_idx = self._replay_y_cursor.get(cid, 0)
                if cur_idx < len(y_seq):
                    target_tok = int(y_seq[cur_idx])
                    self._replay_y_cursor[cid] = cur_idx + 1
                    override_indices.append(row_i)
                    override_vals.append(target_tok)
                    any_override = True
                else:
                    self._replay_y_cursor[cid] = cur_idx + 1
                    is_eos_term = False
                    if cur_idx == len(y_seq) and len(y_seq) > 0:
                        bundle = getattr(self, "bundle", None)
                        if bundle is not None:
                            sp = getattr(bundle, "turn_output_lens", {}).get(cid)
                            wt = getattr(bundle, "worker_tokens", {}).get(cid)
                            is_eos_term = bool(
                                (isinstance(sp, dict) and sp.get("stopped_by_eos"))
                                or (isinstance(wt, dict) and wt.get("stopped_by_eos"))
                            )
                        if not is_eos_term:
                            stop_ids = getattr(self, "stop_token_ids", None)
                            if stop_ids and int(y_seq[-1]) in stop_ids:
                                is_eos_term = True
                    if is_eos_term:
                        self.speculative_overrun_tokens = int(getattr(self, "speculative_overrun_tokens", 0)) + 1
                    else:
                        self.output_overrun_tokens += 1
                        if len(self.output_overrun_details) < 100:
                            self.output_overrun_details.append(
                                {"base_id": cid, "step": cur_idx, "expected_len": len(y_seq)}
                            )
            if any_override:
                n_ov = len(override_indices)
                max_b = int(sampled_token_ids_gpu.shape[0])
                if all(0 <= idx_v < max_b for idx_v in override_indices) and (
                    sampled_token_ids_gpu.ndim == 1
                    or (sampled_token_ids_gpu.ndim == 2 and sampled_token_ids_gpu.shape[1] == 1)
                ):
                    idx_t, gpu_vals = self.stage_and_copy_token_overrides(
                        sampled_token_ids_gpu.device,
                        sampled_token_ids_gpu.dtype,
                        override_indices,
                        override_vals,
                    )
                    if sampled_token_ids_gpu.ndim == 1:
                        sampled_token_ids_gpu = sampled_token_ids_gpu.clone()
                        sampled_token_ids_gpu.index_copy_(0, idx_t, gpu_vals)
                    else:
                        sampled_token_ids_gpu = sampled_token_ids_gpu.clone()
                        sampled_token_ids_gpu.index_copy_(0, idx_t, gpu_vals.unsqueeze(1))
                    self.output_verified_count += n_ov
                else:
                    if len(self.output_token_drift_mismatches) < 100:
                        self.output_token_drift_mismatches.append(
                            {
                                "reason": "unsupported_sampled_tensor_shape_or_index",
                                "shape": list(sampled_token_ids_gpu.shape),
                                "override_indices": list(override_indices),
                            }
                        )
        return sampled_token_ids_gpu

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
        self.req_registry.clear_map_files()
        self._recording_enabled = enable_recording

    def _watch_solo_task_commands(self) -> None:
        assert self.trace_dir is not None
        ipc_dir = self.trace_dir / "ipc"
        ipc_dir.mkdir(parents=True, exist_ok=True)
        req_file = ipc_dir / "cmd_req.json"
        ack_file = ipc_dir / "cmd_ack.json"

        while True:
            if req_file.is_file():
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
                                "engine": self.engine_name,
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
                                arena_np = (
                                    np.concatenate(self._overflow_chunks + tail, axis=0)
                                    if (self._overflow_chunks or tail)
                                    else np.zeros((0, self.num_layers, self.top_k), dtype=self.packed_np_dtype)
                                )
                            else:
                                arena_np = self._capture_arena[:cur].numpy().copy()

                            if arena_np.dtype != self.save_np_dtype:
                                arena_np = arena_np.astype(self.save_np_dtype, copy=False)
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
                                        "engine": self.engine_name,
                                        "hook_version": "v5_multi_engine_tp_zerocopy",
                                        "num_layers": self.num_layers,
                                        "top_k": self.top_k,
                                        "num_experts": self.num_experts,
                                        "dtype": str(np.dtype(self.save_np_dtype)),
                                        "tp_size": self.tp_size,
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
                                "engine": self.engine_name,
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
                    tmp_ack = ipc_dir / ".cmd_ack.tmp"
                    tmp_ack.write_text(json.dumps({"ok": False, "error": str(exc)}), encoding="utf-8")
                    tmp_ack.replace(ack_file)
            time.sleep(0.025)

    def build_replay_audit_dict(self) -> dict[str, Any]:
        return {
            "mode": self.probe_mode,
            "engine": self.engine_name,
            "hook_version": "v5_multi_engine_tp_zerocopy",
            "num_layers": self.num_layers,
            "top_k": self.top_k,
            "num_experts": self.num_experts,
            "dtype": str(np.dtype(self.save_np_dtype)),
            "tp_size": self.tp_size,
            "prompt_replay_mode": self._prompt_replay_mode,
            "token_verified_count": self.token_verified_count,
            "token_drift_mismatches": self.token_drift_mismatches,
            "prompt_exact_match_count": self.prompt_exact_match_count,
            "prompt_drift_count": self.prompt_drift_count,
            "prompt_drift_details": self.prompt_drift_details,
            "output_verified_count": self.output_verified_count,
            "output_token_drift_mismatches": self.output_token_drift_mismatches,
            "output_overrun_tokens": int(self.output_overrun_tokens),
            "speculative_overrun_tokens": int(getattr(self, "speculative_overrun_tokens", 0)),
            "output_overrun_details": self.output_overrun_details,
            "replay_moe_steps": self.replay_moe_steps,
            "replay_moe_total_tokens": int(self.replay_moe_total_tokens),
            "replay_moe_fallback_rows": self.replay_moe_fallback_rows,
            "replay_moe_prefill_anchored_tokens": self.replay_moe_prefill_anchored_tokens,
            "replay_moe_decode_anchored_tokens": self.replay_moe_decode_anchored_tokens,
            "replay_moe_unmatched_tokens": self.replay_moe_unmatched_tokens,
        }

    def flush_audit(self) -> None:
        self._flush_probe_data()

    def _flush_probe_data(self) -> None:
        with self._cmd_lock:
            if getattr(self, "_flushed", True):
                return
            self._flushed = True
            assert self.trace_dir is not None
            if self.probe_mode in ("replay_non_moe", "replay_moe"):
                audit_info = self.build_replay_audit_dict()
                done_file = self.trace_dir / f"WORKER_FLUSH_DONE_{self.probe_mode}"
                tmp_done = self.trace_dir / f".tmp_WORKER_FLUSH_DONE_{self.probe_mode}.{os.getpid()}"
                tmp_done.write_text(json.dumps(audit_info, indent=2), encoding="utf-8")
                tmp_done.replace(done_file)
            self.step_writer.close()

    def _watch_flush_signal(self) -> None:
        assert self.trace_dir is not None
        trig = self.trace_dir / f"FLUSH_NOW_{self.probe_mode}"
        while not getattr(self, "_flushed", False):
            if trig.exists():
                try:
                    self._flush_probe_data()
                except Exception as exc:
                    err_file = self.trace_dir / f"WORKER_FLUSH_ERROR_{self.probe_mode}"
                    err_file.write_text(str(exc), encoding="utf-8")
                return
            time.sleep(0.1)
