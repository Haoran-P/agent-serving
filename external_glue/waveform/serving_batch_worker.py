"""Observe CPU worker scheduling metadata without synchronizing the GPU (vLLM 0.34.0 V2)."""

from __future__ import annotations

import contextlib
import json
import os
import time

from vllm.v1.worker.gpu_worker import Worker


def _resolve_prompt_length(request) -> int:
    if request.prompt_token_ids is not None:
        return len(request.prompt_token_ids)
    prompt_embeds = getattr(request, "prompt_embeds", None)
    if prompt_embeds is not None:
        return int(prompt_embeds.shape[0])
    prompt_len = getattr(request, "prompt_len", None)
    if isinstance(prompt_len, int) and prompt_len > 0:
        return prompt_len
    return len(getattr(request, "prefill_token_ids", None) or ())


class BatchTraceWorker(Worker):
    """Step-level CPU trace wrapper compatible with vLLM 0.34.0 Model Runner V2.

    In Model Runner V2, `CachedRequestData.resumed_req_ids` was removed; preempted
    requests have their worker state evicted (`scheduler_output.preempted_req_ids`)
    and later re-enter via `scheduler_output.scheduled_new_reqs` carrying
    `prefill_token_ids = prompt_token_ids + output_token_ids`.

    State machine invariants:
      1. Non-driver TP ranks (`self.is_driver_worker is False`) and startup/warmup
         lifecycle phases (`determine_available_memory`, `initialize_from_config`,
         `compile_or_warm_up_model` / `_compile_or_warm_up_model`, `extend_kv_cache`)
         suppress tracing completely so synthetic `_v2_mixed_warmup*` batches never
         pollute `gpu-worker-steps.jsonl` or `_trace_prompt_lengths`.
      2. `finished_req_ids` retires active request state first.
      3. `preempted_req_ids` buffers preempted IDs across any 0-token steps until
         the next active (`assigned`) worker step is flushed.
      4. In `scheduled_new_reqs`, a `req_id` absent from `_trace_prompt_lengths` is
         recorded once as a true first admission (`new_requests`), accounting for
         SWA bounded replay (`prefix_replay_tokens` / `request.replay_start`) so
         `computed_before` matches `PrefillStats` (`prompt_tokens_by_source_total`),
         whereas `computed[req_id]` tracks actual post-rewind GPU prefill positions.
         A `req_id` already present in `_trace_prompt_lengths` is classified as a V2
         preemption resume (`resumed_request_ids`) without polluting `new_requests`.
      5. Every emitted step has non-empty `tokens_by_request`, exact key equality
         `set(tokens_by_request) == set(prefill_by_request)`, `0 <= prefill <= tokens`,
         and strictly increasing `at_ns`.
    """

    @contextlib.contextmanager
    def _suppress_trace(self):
        self._trace_suppress_depth = getattr(self, "_trace_suppress_depth", 0) + 1
        try:
            yield
        finally:
            self._trace_suppress_depth -= 1

    def _is_trace_leader(self) -> bool:
        return bool(getattr(self, "is_driver_worker", True) and int(getattr(self, "rank", 0) or 0) == 0)

    def _ensure_trace_state(self) -> None:
        if not hasattr(self, "_trace_prompt_lengths"):
            self._trace_prompt_lengths: dict[str, int] = {}
            self._trace_pending_new: dict[str, dict[str, int]] = {}
            self._trace_pending_resumed: set[str] = set()
            self._trace_pending_preempted: set[str] = set()
            self._trace_step: int = 0
            self._trace_last_at_ns: int = 0
            self._trace_stream = open(
                os.environ["AGENT_BATCH_TRACE"], "x", encoding="utf-8", buffering=1
            )

    def determine_available_memory(self) -> int:
        with self._suppress_trace():
            return super().determine_available_memory()

    def initialize_from_config(self, kv_cache_config) -> None:
        self._trace_prefix_replay_tokens = max(
            (
                int(getattr(getattr(group, "kv_cache_spec", None), "prefix_replay_tokens", 0) or 0)
                for group in (getattr(kv_cache_config, "kv_cache_groups", None) or ())
            ),
            default=0,
        )
        with self._suppress_trace():
            return super().initialize_from_config(kv_cache_config)

    def compile_or_warm_up_model(self):
        with self._suppress_trace():
            res = super().compile_or_warm_up_model()
        if self._is_trace_leader() and os.environ.get("AGENT_BATCH_TRACE"):
            self._ensure_trace_state()
        return res

    def _compile_or_warm_up_model(self):
        with self._suppress_trace():
            return super()._compile_or_warm_up_model()

    def extend_kv_cache(self, num_blocks: int) -> None:
        with self._suppress_trace():
            return super().extend_kv_cache(num_blocks)

    def execute_model(self, scheduler_output):
        if (
            scheduler_output is None
            or getattr(self, "_trace_suppress_depth", 0) > 0
            or not self._is_trace_leader()
        ):
            return super().execute_model(scheduler_output)

        self._ensure_trace_state()

        for request_id in scheduler_output.finished_req_ids or ():
            self._trace_prompt_lengths.pop(request_id, None)
            self._trace_pending_new.pop(request_id, None)
            self._trace_pending_resumed.discard(request_id)

        for request_id in scheduler_output.preempted_req_ids or ():
            self._trace_pending_preempted.add(request_id)
            self._trace_pending_resumed.discard(request_id)

        cached = scheduler_output.scheduled_cached_reqs
        computed: dict[str, int] = {
            req_id: max(0, int(comp))
            for req_id, comp in zip(cached.req_ids, cached.num_computed_tokens)
        }

        replay_win = int(getattr(self, "_trace_prefix_replay_tokens", 0) or 0)
        for request in scheduler_output.scheduled_new_reqs or ():
            req_id = request.req_id
            comp_before = max(0, int(request.num_computed_tokens))
            computed[req_id] = comp_before
            if req_id not in self._trace_prompt_lengths:
                length = _resolve_prompt_length(request)
                self._trace_prompt_lengths[req_id] = length
                replay_start = int(getattr(request, "replay_start", 0) or 0)
                if replay_win > 0 and comp_before > 0 and replay_start == comp_before:
                    cached_for_stats = min(length, comp_before + replay_win)
                else:
                    cached_for_stats = min(length, comp_before)
                self._trace_pending_new[req_id] = {
                    "prompt_length": length,
                    "computed_before": cached_for_stats,
                }
            else:
                # Re-scheduled via scheduled_new_reqs after V2 preemption eviction.
                self._trace_pending_resumed.add(req_id)

        assigned: dict[str, int] = {
            req_id: int(tokens)
            for req_id, tokens in (scheduler_output.num_scheduled_tokens or {}).items()
            if int(tokens) > 0
        }
        prefill: dict[str, int] = {
            req_id: min(
                tokens,
                max(0, self._trace_prompt_lengths.get(req_id, 0) - computed.get(req_id, 0)),
            )
            for req_id, tokens in assigned.items()
        }

        raw_before = time.monotonic_ns()
        result = super().execute_model(scheduler_output)
        raw_after = time.monotonic_ns()

        if assigned:
            self._trace_step += 1
            if self._trace_last_at_ns > 0:
                at_ns = max(raw_after, raw_before, self._trace_last_at_ns + 1)
            else:
                at_ns = max(raw_after, raw_before)
            before_ns = min(raw_before, at_ns)
            self._trace_last_at_ns = at_ns

            step_new_requests = {
                req_id: self._trace_pending_new.pop(req_id)
                for req_id in assigned
                if req_id in self._trace_pending_new
            }
            step_resumed = sorted(
                req_id for req_id in assigned if req_id in self._trace_pending_resumed
            )
            self._trace_pending_resumed.difference_update(step_resumed)
            step_preempted = sorted(self._trace_pending_preempted)
            self._trace_pending_preempted.clear()

            record = {
                "step": self._trace_step,
                "before_ns": before_ns,
                "at_ns": at_ns,
                "tokens_by_request": assigned,
                "prefill_by_request": prefill,
                "new_requests": step_new_requests,
                "resumed_request_ids": step_resumed,
                "preempted_request_ids": step_preempted,
            }
            self._trace_stream.write(json.dumps(record, separators=(",", ":")) + "\n")

        return result
