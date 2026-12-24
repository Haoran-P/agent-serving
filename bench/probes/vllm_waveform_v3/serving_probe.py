"""Zero-intrusion ASGI ChatTiming shim + Request Recorder & Replay Length Forcer (v3_64k)."""
from __future__ import annotations

import asyncio
import contextvars
import json
import os
import time
from pathlib import Path
from typing import Any

_CURRENT_REPLAY_REQ_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_current_replay_req_id", default=None
)

_PROBE_MODE = os.environ.get("MOE_PROBE_MODE", "off").strip()
_TRACE_DIR_STR = os.environ.get("MOE_TRACE_DIR", "").strip()
_TURN_OUTPUT_LENS: dict[str, dict[str, Any]] = {}

if _PROBE_MODE in ("replay_non_moe", "replay_moe", "diag_non_moe") and _TRACE_DIR_STR:
    _lens_path = Path(_TRACE_DIR_STR) / "turn_output_lens.json"
    if _lens_path.is_file():
        _TURN_OUTPUT_LENS = {
            str(k): (v if isinstance(v, dict) else {"completion_tokens": int(v), "stopped_by_eos": False})
            for k, v in json.loads(_lens_path.read_text(encoding="utf-8")).items()
        }


DEFAULT_MAX_MODEL_LEN = 65536


def _clamp_replay_max_tokens(target_max: int, actual_prompt_len: int, max_model_len: int) -> int:
    # Mirrors `bench.probes.moe_probe_core.clamp_replay_max_tokens` (kept local to avoid eager torch/triton import).
    target = max(1, int(target_max))
    if actual_prompt_len > 0 and max_model_len > 0 and (actual_prompt_len + target) > max_model_len:
        return max(0, int(max_model_len) - int(actual_prompt_len))
    return target


def _force_sampling_params_len(
    sp: Any,
    spec: dict[str, Any],
    *,
    prompt_len: int | None = None,
    max_model_len: int | None = None,
    max_tokens_budget: int | None = None,
) -> None:
    exp_c = max(1, int(spec["completion_tokens"]))
    if spec.get("stopped_by_eos", False):
        target_max = max(exp_c + 4, int(spec.get("worker_sampled_len") or exp_c) + 2)
        sp.min_tokens = 0
        sp.ignore_eos = False
    else:
        target_max = exp_c
        sp.min_tokens = 0
        sp.ignore_eos = True
        if hasattr(sp, "_eos_token_id"):
            sp._eos_token_id = None
        sp.stop = []
        sp.stop_token_ids = []
        if hasattr(sp, "_all_stop_token_ids"):
            sp._all_stop_token_ids = set()
    if max_tokens_budget is not None:
        target_max = min(target_max, max(0, int(max_tokens_budget)))
    if target_max > 0 and prompt_len is not None and max_model_len is not None:
        target_max = _clamp_replay_max_tokens(target_max, int(prompt_len), int(max_model_len))
    sp.max_tokens = target_max


def _install_replay_api_hooks() -> None:
    if _PROBE_MODE not in ("replay_non_moe", "replay_moe", "diag_non_moe") or not _TURN_OUTPUT_LENS:
        return

    try:
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

        if not getattr(ChatCompletionRequest, "_moe_probe_patched", False):
            _orig_to_sp = ChatCompletionRequest.to_sampling_params

            def _patched_to_sp(self, max_tokens: int, default_sampling_params: dict):
                rid = _CURRENT_REPLAY_REQ_ID.get()
                if not rid and getattr(self, "request_id", None):
                    rid = f"chatcmpl-{self.request_id}"
                spec = _TURN_OUTPUT_LENS.get(rid) if rid else None
                eff_max = (
                    int(spec["completion_tokens"]) + 4
                    if (spec and spec.get("stopped_by_eos"))
                    else (int(spec["completion_tokens"]) if spec is not None else max_tokens)
                )
                prompt_replay_mode = os.environ.get("MOE_PROMPT_REPLAY_MODE", "override").strip().lower()
                budget: int | None = None
                if (
                    spec is not None
                    and prompt_replay_mode == "live"
                    and max_tokens is not None
                ):
                    user_req_max = (
                        self.max_completion_tokens
                        if getattr(self, "max_completion_tokens", None) is not None
                        else getattr(self, "max_tokens", None)
                    )
                    if (
                        int(max_tokens) <= 0
                        or user_req_max is None
                        or int(user_req_max) >= eff_max
                        or int(max_tokens) < int(user_req_max)
                    ):
                        budget = max(0, int(max_tokens))
                        eff_max = min(eff_max, budget)
                sp = _orig_to_sp(self, eff_max, default_sampling_params)
                if spec is not None:
                    _force_sampling_params_len(sp, spec, max_tokens_budget=budget)
                return sp

            ChatCompletionRequest.to_sampling_params = _patched_to_sp  # type: ignore[method-assign]
            ChatCompletionRequest._moe_probe_patched = True  # type: ignore[attr-defined]
    except Exception as exc:
        print(f"[serving_probe] Warning patching ChatCompletionRequest: {exc}", flush=True)

    try:
        from vllm.v1.engine.async_llm import AsyncLLM

        if not getattr(AsyncLLM, "_moe_probe_patched", False):
            _orig_gen = AsyncLLM.generate

            def _patched_gen(self, prompt, sampling_params, request_id: str, *args, **kwargs):
                target_len = _TURN_OUTPUT_LENS.get(request_id)
                if target_len is None and "_" in request_id:
                    target_len = _TURN_OUTPUT_LENS.get(request_id.rsplit("_", 1)[0])
                if target_len is not None:
                    prompt_replay_mode = os.environ.get("MOE_PROMPT_REPLAY_MODE", "override").strip().lower()
                    p_len: int | None = None
                    mml: int | None = None
                    if (
                        prompt_replay_mode == "live"
                        and isinstance(prompt, dict)
                        and "prompt_token_ids" in prompt
                    ):
                        p_len = len(prompt["prompt_token_ids"])
                        mml = int(
                            getattr(getattr(self, "model_config", None), "max_model_len", 0)
                            or os.environ.get("BENCH_MAX_MODEL_LEN", "")
                            or DEFAULT_MAX_MODEL_LEN
                        )
                    _force_sampling_params_len(
                        sampling_params,
                        target_len,
                        prompt_len=p_len,
                        max_model_len=mml,
                    )
                return _orig_gen(self, prompt, sampling_params, request_id, *args, **kwargs)

            AsyncLLM.generate = _patched_gen  # type: ignore[method-assign]
            AsyncLLM._moe_probe_patched = True  # type: ignore[attr-defined]
    except Exception as exc:
        print(f"[serving_probe] Warning patching AsyncLLM.generate: {exc}", flush=True)


_install_replay_api_hooks()


class ChatTiming:
    """Drop-in replacement for original ChatTiming supporting both record and record_solo."""

    def __init__(self, app):
        self.app = app
        self.path = Path(os.environ["AGENT_HTTP_TRACE"])
        self.participants = int(os.environ.get("AGENT_INITIAL_REQUESTS", "0"))
        self.timeout = float(os.environ.get("AGENT_INITIAL_GATE_TIMEOUT_S", "60"))
        self.ready = asyncio.Event() if self.participants else None
        self.arrivals = 0
        self.gate_timeout = False
        self.probe_mode = _PROBE_MODE
        self.http_turns_path: Path | None = None
        if self.probe_mode in ("record", "record_solo") and _TRACE_DIR_STR:
            tdir = Path(_TRACE_DIR_STR)
            tdir.mkdir(parents=True, exist_ok=True)
            self.http_turns_path = tdir / "http_turns.jsonl"

    async def __call__(self, scope, receive, send):
        if scope.get("path") != "/v1/chat/completions" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)

        now = time.monotonic_ns
        start = now()
        self.arrivals += 1
        order = self.arrivals
        gated = self.ready is not None and order <= self.participants and not self.ready.is_set()
        if gated:
            if order == self.participants:
                self.ready.set()
            try:
                await asyncio.wait_for(self.ready.wait(), self.timeout)
            except asyncio.TimeoutError:
                self.gate_timeout = True
                self.ready.set()

        req_headers_dict: dict[str, str] = {}
        x_req_id: str | None = None
        for k_bytes, v_bytes in scope.get("headers", ()):
            k_low = k_bytes.decode("latin1").lower()
            if k_low in ("x-task-id", "x-task-priority", "x-task-role", "x-request-id", "x-branch-idx", "content-type"):
                val_str = v_bytes.decode("latin1")
                req_headers_dict[k_low] = val_str
                if k_low == "x-request-id":
                    x_req_id = val_str

        raw_req_bytes: bytes | None = None
        downstream_receive = receive
        if self.http_turns_path is not None:
            chunks = bytearray()
            more = True
            while more:
                msg = await receive()
                if msg["type"] == "http.request":
                    chunks.extend(msg.get("body", b""))
                    more = bool(msg.get("more_body", False))
                elif msg["type"] == "http.disconnect":
                    more = False
            raw_req_bytes = bytes(chunks)
            sent_body = False

            async def _replay_receive():
                nonlocal sent_body
                if not sent_body:
                    sent_body = True
                    return {"type": "http.request", "body": raw_req_bytes, "more_body": False}
                return await receive()

            downstream_receive = _replay_receive

        record = dict(
            order=order,
            server_arrival_ns=start,
            gated=gated,
            gate_timeout=gated and self.gate_timeout,
            request_id=None,
            usage=None,
            metrics=None,
            first_stream_output_ns=None,
        )
        body = bytearray()
        streamed = False

        def inspect(fragment):
            try:
                value = json.loads(fragment)
            except (ValueError, UnicodeDecodeError):
                return
            if not isinstance(value, dict):
                return
            for key, target in (("id", "request_id"), ("usage", "usage"), ("metrics", "metrics")):
                if value.get(key) is not None:
                    record[target] = value[key]
            if streamed and record["first_stream_output_ns"] is None:
                for choice in value.get("choices", []):
                    delta = choice.get("delta") or {}
                    if any(delta.get(key) for key in ("content", "reasoning", "reasoning_content", "tool_calls")):
                        record["first_stream_output_ns"] = now()
                        break

        async def observe(message):
            nonlocal streamed
            if message["type"] == "http.response.start":
                record["http_status"] = message["status"]
                streamed = any(
                    k.lower() == b"content-type" and b"text/event-stream" in v
                    for k, v in message.get("headers", ())
                )
                record["streamed"] = streamed
            elif message["type"] == "http.response.body":
                chunk = message.get("body") or b""
                body.extend(chunk)
                saw_done = False
                if streamed:
                    while (i := body.find(b"\n")) >= 0:
                        line = bytes(body[:i]).strip()
                        del body[: i + 1]
                        if line.startswith(b"data:"):
                            payload = line[5:].strip()
                            if payload == b"[DONE]":
                                saw_done = True
                            else:
                                inspect(payload)
                elif not message.get("more_body"):
                    inspect(body)
                    body.clear()
                if record.get("server_end_ns") is None and (
                    not message.get("more_body", False) or saw_done or b"data: [DONE]" in chunk
                ):
                    record["server_end_ns"] = now()
            await send(message)

        ctx_tok = _CURRENT_REPLAY_REQ_ID.set(f"chatcmpl-{x_req_id}" if x_req_id else None)
        try:
            record["server_dispatch_ns"] = now()
            await self.app(scope, downstream_receive, observe)
        finally:
            _CURRENT_REPLAY_REQ_ID.reset(ctx_tok)
            if record.get("server_end_ns") is None:
                record["server_end_ns"] = now()
            with self.path.open("a", encoding="utf-8") as stream:
                print(json.dumps(record, separators=(",", ":")), file=stream)
            if (
                self.http_turns_path is not None
                and raw_req_bytes is not None
                and "x-task-id" in req_headers_dict
            ):
                turn_rec = {
                    "order": order,
                    "request_id": record["request_id"],
                    "x_request_id": x_req_id,
                    "headers": req_headers_dict,
                    "raw_body": raw_req_bytes.decode("utf-8", errors="replace"),
                    "http_status": record.get("http_status"),
                    "streamed": streamed,
                    "usage": record.get("usage"),
                    "metrics": record.get("metrics"),
                    "server_arrival_ns": record["server_arrival_ns"],
                    "first_stream_output_ns": record["first_stream_output_ns"],
                    "server_end_ns": record["server_end_ns"],
                }
                with self.http_turns_path.open("a", encoding="utf-8") as tf:
                    print(json.dumps(turn_rec, ensure_ascii=False, separators=(",", ":")), file=tf)
