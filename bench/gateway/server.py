"""FastAPI Layer 2 Task-Aware Scheduling Gateway server (Multi-Engine Ready)."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import math
import os
from pathlib import Path
import time
from typing import Any, AsyncIterator, Coroutine
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import httpx

from bench.contracts import (
    DEFAULT_MAX_MODEL_LEN,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_GATEWAY_TASKS_JSONL,
    FILE_VLLM_HTTP_JSONL,
    GatewayRequestRecord,
    HDR_TASK_ID,
    HDR_TASK_PRIORITY,
    HDR_TASK_ROLE,
    ROUTE_CHAT_COMPLETIONS,
    ROUTE_HEALTH,
    ROUTE_MODELS,
    ROUTE_TASK_END,
    ROUTE_TASK_START,
    ROUTE_TOKENIZE,
    SchedulerPolicy,
    TaskContext,
    VALID_PRIORITIES,
    VALID_ROLES,
)
from bench.gateway.policy import NoOpPolicy
from bench.gateway.qwen3_normalizer import (
    LocalTokenizerService,
    Qwen3StreamNormalizer,
    normalize_non_stream_response,
)

_FORBIDDEN_TASK_KEYS: frozenset[str] = frozenset({"solo_agent_s", "case_id"})

_HOP_BY_HOP_REQ_HEADERS: frozenset[str] = frozenset(
    {
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "upgrade",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "accept-encoding",
    }
)

_HOP_BY_HOP_RESP_HEADERS: frozenset[str] = frozenset(
    {
        "content-length",
        "transfer-encoding",
        "content-encoding",
        "connection",
        "keep-alive",
        "upgrade",
        "te",
        "trailers",
    }
)


def _find_forbidden_key(obj: Any) -> str | None:
    """Recursively check for forbidden privacy-boundary keys in JSON structures."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in _FORBIDDEN_TASK_KEYS:
                return str(key)
            nested = _find_forbidden_key(value)
            if nested is not None:
                return nested
    elif isinstance(obj, list):
        for item in obj:
            nested = _find_forbidden_key(item)
            if nested is not None:
                return nested
    return None


_PAYLOAD_CONTENT_EXEMPT_KEYS: frozenset[str] = frozenset({"messages", "tools"})


def _find_forbidden_top_level_key(obj: dict[str, Any]) -> str | None:
    """Check only top-level keys of a JSON object for forbidden privacy-boundary keys."""
    for key in obj.keys():
        if key in _FORBIDDEN_TASK_KEYS:
            return str(key)
    return None


def _find_forbidden_payload_key(obj: dict[str, Any]) -> str | None:
    """Recursively scan all top-level keys except prompt/tool-schema containers (`messages`, `tools`)."""
    for key, value in obj.items():
        if key in _FORBIDDEN_TASK_KEYS:
            return str(key)
        if key in _PAYLOAD_CONTENT_EXEMPT_KEYS:
            continue
        nested = _find_forbidden_key(value)
        if nested is not None:
            return nested
    return None


def _find_forbidden_header(headers: Any) -> str | None:
    """Check HTTP header names for forbidden privacy-boundary tokens."""
    for hdr in headers.keys():
        normalized = hdr.lower().replace("-", "_")
        if "solo_agent_s" in normalized or "case_id" in normalized:
            return str(hdr)
    return None


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_number(val: Any) -> bool:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    try:
        return math.isfinite(val)
    except OverflowError:
        return False


def _filter_request_headers(headers: Any) -> dict[str, str]:
    return {
        k: v
        for k, v in headers.items()
        if k.lower() not in _HOP_BY_HOP_REQ_HEADERS
    }


def _filter_response_headers(headers: httpx.Headers) -> dict[str, str]:
    return {
        k: v
        for k, v in headers.items()
        if k.lower() not in _HOP_BY_HOP_RESP_HEADERS and k.lower() != "content-type"
    }


def _make_vllm_client(base_url: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=base_url,
        timeout=httpx.Timeout(connect=30.0, read=3600.0, write=300.0, pool=3600.0),
        trust_env=False,
        limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
    )


def _prepare_upstream_payload(
    payload: dict[str, Any],
    engine_name: str,
    is_stream: bool,
    model_profile: Any | None = None,
) -> dict[str, Any]:
    """Ensure upstream engine receives compatible OpenAI parameters and forced usage reporting."""
    is_dsv41 = bool(model_profile is not None and getattr(model_profile, "is_deepseek_v41", False))
    if engine_name == "vllm" and not is_dsv41:
        return payload
    out = dict(payload)
    if engine_name != "vllm" and is_stream:
        so = out.get("stream_options")
        if not isinstance(so, dict) or not so.get("include_usage"):
            out["stream_options"] = {**(so if isinstance(so, dict) else {}), "include_usage": True}
    if is_dsv41:
        ctk = dict(out.get("chat_template_kwargs") or {}) if isinstance(out.get("chat_template_kwargs"), dict) else {}
        if "enable_thinking" in ctk:
            en = bool(ctk["enable_thinking"])
            ctk.setdefault("thinking", en)
            if en and "reasoning_effort" not in ctk and getattr(model_profile, "default_reasoning_effort", None) is not None:
                ctk["reasoning_effort"] = int(model_profile.default_reasoning_effort)
            out["chat_template_kwargs"] = ctk
            if engine_name == "sglang" and "thinking" not in out:
                out["thinking"] = {"type": "enabled" if en else "disabled"}
                if en and "reasoning_effort" not in out and getattr(model_profile, "default_reasoning_effort", None) is not None:
                    out["reasoning_effort"] = int(model_profile.default_reasoning_effort)
            elif engine_name == "trtllm" and "reasoning_effort" not in out and en:
                if getattr(model_profile, "default_reasoning_effort", None) is not None:
                    out["reasoning_effort"] = int(model_profile.default_reasoning_effort)
        return out
    if engine_name == "lmdeploy":
        if "chat_template_kwargs" in out:
            ctk = out.pop("chat_template_kwargs")
            if isinstance(ctk, dict) and "enable_thinking" in ctk and "enable_thinking" not in out:
                out["enable_thinking"] = ctk["enable_thinking"]
    return out


class _ManagedStreamingResponse(StreamingResponse):
    def __init__(self, sse_gen: Any, on_exit: Any, *args: Any, **kwargs: Any) -> None:
        super().__init__(sse_gen, *args, **kwargs)
        self._sse_gen = sse_gen
        self._on_exit = on_exit

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._on_exit()


def create_gateway_app(
    *,
    vllm_base_url: str,
    run_dir: Path,
    policy: SchedulerPolicy | None = None,
    engine_name: str = "vllm",
    model_path: Path | None = None,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    emit_engine_http_trace: bool = False,
    normalize_tool_calls: bool = True,
) -> FastAPI:
    """Create the Layer 2 Scheduling Gateway FastAPI application."""
    run_dir_path = Path(run_dir)
    run_dir_path.mkdir(parents=True, exist_ok=True)

    tasks_jsonl_path = run_dir_path / FILE_GATEWAY_TASKS_JSONL
    requests_jsonl_path = run_dir_path / FILE_GATEWAY_REQUESTS_JSONL
    engine_http_jsonl_path = Path(
        os.environ.get("AGENT_HTTP_TRACE", str(run_dir_path / FILE_VLLM_HTTP_JSONL))
    )

    probe_mode = os.environ.get("MOE_PROBE_MODE", "off").strip()
    probe_trace_dir_str = os.environ.get("MOE_TRACE_DIR", "").strip()
    http_turns_path: Path | None = None
    if emit_engine_http_trace and probe_mode in ("record", "record_solo") and probe_trace_dir_str:
        tdir = Path(probe_trace_dir_str)
        tdir.mkdir(parents=True, exist_ok=True)
        http_turns_path = tdir / "http_turns.jsonl"

    from bench.model_profile import resolve_model_profile

    model_profile = resolve_model_profile(model_path)
    is_replay_mode = probe_mode.startswith("replay_")
    is_live_tool_replay = (
        os.environ.get("BENCH_LIVE_TOOL_REPLAY", "").strip().lower() in ("1", "true", "yes")
    )
    replay_map_path = os.environ.get("BENCH_GATEWAY_REPLAY_MAP", "").strip()
    replay_stats_out = os.environ.get("BENCH_GATEWAY_REPLAY_STATS_OUT", "").strip()
    replay_router: Any | None = None
    if replay_map_path:
        from bench.replay.gateway_router import GatewayReplayRouter

        replay_router = GatewayReplayRouter.from_json_file(Path(replay_map_path))
    replay_stats_path: Path | None = None
    if replay_stats_out:
        replay_stats_path = Path(replay_stats_out)
    elif replay_router is not None:
        replay_stats_path = run_dir_path / "gateway-replay-router-stats.json"

    use_canonical_rid = (engine_name != "vllm") or emit_engine_http_trace
    enable_parser_norm = bool(
        normalize_tool_calls
        and model_profile.enable_qwen3_normalizer
        and (not is_replay_mode or is_live_tool_replay)
        and engine_name != "vllm"
    )

    tokenizer_svc = LocalTokenizerService(model_path=model_path, max_model_len=max_model_len)

    normalized_vllm_url = vllm_base_url.rstrip("/")
    active_policy: SchedulerPolicy = policy if policy is not None else NoOpPolicy()

    tasks: dict[str, TaskContext] = {}
    cleanup_tasks: set[asyncio.Task[Any]] = set()
    tasks_lock = asyncio.Lock()
    jsonl_lock = asyncio.Lock()
    engine_trace_lock = asyncio.Lock()
    client_lock = asyncio.Lock()
    wire_order_counter = 0
    replay_resolve_counter = 0

    def _dump_replay_stats_sync() -> None:
        if replay_router is not None and replay_stats_path is not None:
            try:
                replay_router.dump_stats(replay_stats_path)
            except Exception:
                pass

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        run_dir_path.mkdir(parents=True, exist_ok=True)
        if getattr(app.state, "cleanup_tasks", None) is None:
            app.state.cleanup_tasks = cleanup_tasks
        client = _make_vllm_client(normalized_vllm_url)
        app.state.client = client
        if tokenizer_svc.available:
            await asyncio.to_thread(tokenizer_svc._get_tokenizer)
        try:
            yield
        finally:
            await asyncio.gather(*list(app.state.cleanup_tasks), return_exceptions=True)
            _dump_replay_stats_sync()
            current = getattr(app.state, "client", None)
            app.state.client = None
            if current is not None:
                await current.aclose()

    app = FastAPI(
        title="Agent Serving Benchmark Layer 2 Gateway",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.client = None
    app.state.tasks = tasks
    app.state.cleanup_tasks = cleanup_tasks
    app.state.policy = active_policy
    app.state.run_dir = run_dir_path
    app.state.vllm_base_url = vllm_base_url
    app.state.engine_name = engine_name
    app.state.is_live_tool_replay = is_live_tool_replay
    app.state.enable_parser_norm = enable_parser_norm
    app.state.replay_router = replay_router
    app.state.replay_stats_path = replay_stats_path

    def _spawn_cleanup(coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        app.state.cleanup_tasks.add(task)
        task.add_done_callback(app.state.cleanup_tasks.discard)
        return task

    async def _get_client() -> httpx.AsyncClient:
        client: httpx.AsyncClient | None = getattr(app.state, "client", None)
        if client is not None:
            return client
        async with client_lock:
            client = getattr(app.state, "client", None)
            if client is None:
                client = _make_vllm_client(normalized_vllm_url)
                app.state.client = client
            return client

    async def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        async with jsonl_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()

    async def _write_engine_wire_trace(
        *,
        order: int,
        server_arrival_ns: int,
        server_dispatch_ns: int,
        first_stream_output_ns: int | None,
        last_stream_output_ns: int | None,
        server_end_ns: int,
        http_status: int,
        streamed: bool,
        request_id: str | None,
        x_request_id: str | None,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        upstream_metrics: dict[str, Any] | None,
        req_headers_dict: dict[str, str],
        orig_raw_body_str: str,
    ) -> bool:
        if not emit_engine_http_trace:
            return False
        usage_obj: dict[str, int] | None = None
        if prompt_tokens is not None and completion_tokens is not None:
            usage_obj = {
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "total_tokens": int(prompt_tokens) + int(completion_tokens),
            }
        metrics_obj = upstream_metrics
        if metrics_obj is None and http_status == 200:
            if streamed and first_stream_output_ns is not None:
                ttft_ms: float | None = round(max(0.0, (first_stream_output_ns - server_arrival_ns) / 1e6), 4)
                if (
                    last_stream_output_ns is not None
                    and completion_tokens is not None
                    and completion_tokens > 1
                    and last_stream_output_ns > first_stream_output_ns
                ):
                    itl_ms: float | None = round(
                        (last_stream_output_ns - first_stream_output_ns)
                        / max(1, completion_tokens - 1)
                        / 1e6,
                        4,
                    )
                else:
                    itl_ms = None
                metrics_source = "gateway_sse"
            else:
                ttft_ms = None
                itl_ms = None
                metrics_source = "gateway_wire_unavailable"
            metrics_obj = {
                "time_to_first_token_ms": ttft_ms,
                "mean_itl_ms": itl_ms,
                "metrics_source": metrics_source,
            }

        http_rec = {
            "order": order,
            "server_arrival_ns": server_arrival_ns,
            "gated": False,
            "gate_timeout": False,
            "request_id": request_id,
            "usage": usage_obj,
            "metrics": metrics_obj,
            "first_stream_output_ns": first_stream_output_ns,
            "http_status": http_status,
            "streamed": streamed,
            "server_dispatch_ns": server_dispatch_ns,
            "server_end_ns": server_end_ns,
        }
        http_line = json.dumps(http_rec, separators=(",", ":")) + "\n"

        turn_line: str | None = None
        if http_turns_path is not None and "x-task-id" in req_headers_dict:
            turn_rec = {
                "order": order,
                "request_id": request_id,
                "x_request_id": x_request_id,
                "headers": req_headers_dict,
                "raw_body": orig_raw_body_str,
                "http_status": http_status,
                "streamed": streamed,
                "usage": usage_obj,
                "metrics": metrics_obj,
                "server_arrival_ns": server_arrival_ns,
                "first_stream_output_ns": first_stream_output_ns,
                "server_end_ns": server_end_ns,
            }
            turn_line = json.dumps(turn_rec, ensure_ascii=False, separators=(",", ":")) + "\n"

        async with engine_trace_lock:
            engine_http_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with engine_http_jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(http_line)
            if turn_line is not None and http_turns_path is not None:
                with http_turns_path.open("a", encoding="utf-8") as tf:
                    tf.write(turn_line)
        return True

    async def _passthrough(request: Request, method: str, route_path: str) -> Response:
        forbidden_hdr = _find_forbidden_header(request.headers)
        if forbidden_hdr is not None:
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"Information boundary violation: forbidden header {forbidden_hdr!r}."
                },
            )
        client = await _get_client()
        upstream_url = route_path if not request.url.query else f"{route_path}?{request.url.query}"
        fwd_headers = _filter_request_headers(request.headers)
        body = await request.body() if method == "POST" else b""
        req = client.build_request(
            method,
            upstream_url,
            content=body if method == "POST" else None,
            headers=fwd_headers,
        )
        try:
            resp = await client.send(req)
        except httpx.RequestError as exc:
            return JSONResponse(
                status_code=502,
                content={"error": f"Upstream engine request failed: {exc}"},
            )
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            headers=_filter_response_headers(resp.headers),
            media_type=resp.headers.get("content-type"),
        )

    @app.get("/gateway/health")
    async def gateway_health() -> dict[str, Any]:
        async with tasks_lock:
            active_tasks = sum(1 for ctx in tasks.values() if ctx.state != "FINISHED")
        return {
            "ok": True,
            "active_tasks": active_tasks,
            "vllm_base_url": vllm_base_url,
            "engine_name": engine_name,
        }

    @app.get("/v1/replay/stats")
    async def replay_stats() -> dict[str, Any]:
        if replay_router is None:
            return {}
        return replay_router.get_stats()

    @app.get(ROUTE_HEALTH)
    async def vllm_health(request: Request) -> Response:
        return await _passthrough(request, "GET", ROUTE_HEALTH)

    @app.get(ROUTE_MODELS)
    async def vllm_models(request: Request) -> Response:
        return await _passthrough(request, "GET", ROUTE_MODELS)

    @app.post(ROUTE_TOKENIZE)
    async def vllm_tokenize(request: Request) -> Response:
        forbidden_hdr = _find_forbidden_header(request.headers)
        if forbidden_hdr is not None:
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"Information boundary violation: forbidden header {forbidden_hdr!r}."
                },
            )
        raw_role = request.headers.get(HDR_TASK_ROLE)
        if raw_role is not None:
            role = raw_role.strip()
            if role not in VALID_ROLES:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": f"Invalid {HDR_TASK_ROLE!r}: {raw_role!r}. Must be one of {VALID_ROLES}."
                    },
                )
        raw_body = await request.body()
        parsed_body: Any = None
        if raw_body:
            try:
                parsed_body = json.loads(raw_body)
            except Exception:
                parsed_body = None
            if isinstance(parsed_body, dict):
                forbidden_key = _find_forbidden_payload_key(parsed_body)
                if forbidden_key is not None:
                    return JSONResponse(
                        status_code=400,
                        content={
                            "error": f"Information boundary violation: forbidden key {forbidden_key!r}."
                        },
                    )
        if isinstance(parsed_body, dict) and tokenizer_svc.available:
            try:
                local_tok = await asyncio.to_thread(tokenizer_svc.tokenize_payload, parsed_body)
                if local_tok is not None:
                    return JSONResponse(status_code=200, content=local_tok)
            except Exception as exc:
                return JSONResponse(
                    status_code=400,
                    content={"error": f"Gateway local /tokenize error: {exc}"},
                )
        return await _passthrough(request, "POST", ROUTE_TOKENIZE)

    @app.post(ROUTE_TASK_START)
    async def task_start(request: Request) -> Response:
        forbidden_hdr = _find_forbidden_header(request.headers)
        if forbidden_hdr is not None:
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"Information boundary violation: forbidden header {forbidden_hdr!r}."
                },
            )
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "Invalid JSON body."})

        if not isinstance(body, dict):
            return JSONResponse(
                status_code=400, content={"error": "Expected JSON object."}
            )

        forbidden = _find_forbidden_key(body)
        if forbidden is not None:
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"Information boundary violation: forbidden key {forbidden!r}."
                },
            )

        run_task_id = body.get("run_task_id")
        priority = body.get("priority")
        submitted_ns = body.get("submitted_ns")
        deadline_s = body.get("deadline_s", None)
        benchmark = body.get("benchmark", None)

        if not isinstance(run_task_id, str) or not run_task_id.strip():
            return JSONResponse(
                status_code=400, content={"error": "Invalid or missing 'run_task_id'."}
            )
        if not isinstance(priority, str) or priority not in VALID_PRIORITIES:
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"Invalid 'priority': {priority!r}. Must be one of {VALID_PRIORITIES}."
                },
            )
        if not _is_strict_int(submitted_ns):
            return JSONResponse(
                status_code=400, content={"error": "Invalid or missing 'submitted_ns'."}
            )
        if deadline_s is not None and not _is_strict_number(deadline_s):
            return JSONResponse(
                status_code=400, content={"error": "Invalid 'deadline_s'."}
            )
        if benchmark is not None and not isinstance(benchmark, str):
            return JSONResponse(
                status_code=400, content={"error": "Invalid 'benchmark'."}
            )

        run_task_id = run_task_id.strip()
        deadline_val = float(deadline_s) if deadline_s is not None else None
        gateway_registered_ns = time.monotonic_ns()

        async with tasks_lock:
            existing = tasks.get(run_task_id)
            if existing is None:
                ctx = TaskContext(
                    run_task_id=run_task_id,
                    priority=priority,
                    submitted_ns=submitted_ns,
                    gateway_registered_ns=gateway_registered_ns,
                    deadline_s=deadline_val,
                    benchmark=benchmark,
                    state="ARRIVED",
                )
                tasks[run_task_id] = ctx
            else:
                existing.priority = priority
                existing.submitted_ns = submitted_ns
                existing.gateway_registered_ns = gateway_registered_ns
                existing.deadline_s = deadline_val
                existing.benchmark = benchmark
                if existing.in_flight_requests == 0:
                    existing.state = "ARRIVED"
                ctx = existing
            state_snapshot = ctx.state

        await active_policy.on_task_start(ctx)
        gateway_admitted_ns = time.monotonic_ns()

        await _append_jsonl(
            tasks_jsonl_path,
            {
                "event": "task_start",
                "run_task_id": run_task_id,
                "priority": priority,
                "submitted_ns": submitted_ns,
                "gateway_registered_ns": gateway_registered_ns,
                "gateway_admitted_ns": gateway_admitted_ns,
                "deadline_s": deadline_val,
                "benchmark": benchmark,
                "state": state_snapshot,
            },
        )

        return JSONResponse(
            status_code=200,
            content={"ok": True, "gateway_registered_ns": gateway_registered_ns},
        )

    @app.post(ROUTE_TASK_END)
    async def task_end(request: Request) -> Response:
        forbidden_hdr = _find_forbidden_header(request.headers)
        if forbidden_hdr is not None:
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"Information boundary violation: forbidden header {forbidden_hdr!r}."
                },
            )
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "Invalid JSON body."})

        if not isinstance(body, dict):
            return JSONResponse(
                status_code=400, content={"error": "Expected JSON object."}
            )

        forbidden = _find_forbidden_key(body)
        if forbidden is not None:
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"Information boundary violation: forbidden key {forbidden!r}."
                },
            )

        run_task_id = body.get("run_task_id")
        finished_ns = body.get("finished_ns")
        status = body.get("status")

        if not isinstance(run_task_id, str) or not run_task_id.strip():
            return JSONResponse(
                status_code=400, content={"error": "Invalid or missing 'run_task_id'."}
            )
        if not _is_strict_int(finished_ns):
            return JSONResponse(
                status_code=400, content={"error": "Invalid or missing 'finished_ns'."}
            )
        if not isinstance(status, str) or not status.strip():
            return JSONResponse(
                status_code=400, content={"error": "Invalid or missing 'status'."}
            )

        run_task_id = run_task_id.strip()
        status = status.strip()
        gateway_finished_ns = time.monotonic_ns()

        async with tasks_lock:
            ctx = tasks.get(run_task_id)
            if ctx is None:
                ctx = TaskContext(
                    run_task_id=run_task_id,
                    priority="normal",
                    submitted_ns=finished_ns,
                    gateway_registered_ns=gateway_finished_ns,
                    state="FINISHED",
                )
                tasks[run_task_id] = ctx
            else:
                ctx.state = "FINISHED"
            priority_snapshot = ctx.priority
            turn_count_snapshot = ctx.turn_count
            prompt_tok_snapshot = ctx.total_prompt_tokens
            comp_tok_snapshot = ctx.total_completion_tokens

        await active_policy.on_task_end(ctx, status)

        await _append_jsonl(
            tasks_jsonl_path,
            {
                "event": "task_end",
                "run_task_id": run_task_id,
                "priority": priority_snapshot,
                "finished_ns": finished_ns,
                "gateway_finished_ns": gateway_finished_ns,
                "status": status,
                "state": "FINISHED",
                "turn_count": turn_count_snapshot,
                "total_prompt_tokens": prompt_tok_snapshot,
                "total_completion_tokens": comp_tok_snapshot,
            },
        )

        if replay_router is not None and replay_stats_path is not None:
            await asyncio.to_thread(_dump_replay_stats_sync)

        return JSONResponse(
            status_code=200,
            content={"ok": True, "gateway_finished_ns": gateway_finished_ns},
        )

    async def _finalize_llm_turn(
        *,
        ctx: TaskContext,
        priority: str,
        role: str,
        turn_index: int,
        request_id: str | None,
        streamed: bool,
        http_status: int,
        gateway_arrival_ns: int,
        gateway_forward_ns: int,
        gateway_first_byte_ns: int | None,
        gateway_end_ns: int,
        gateway_hold_ms: float,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        error: str | None,
    ) -> None:
        async with tasks_lock:
            ctx.in_flight_requests = max(0, ctx.in_flight_requests - 1)
            if prompt_tokens is not None:
                ctx.last_prompt_tokens = prompt_tokens
                ctx.total_prompt_tokens += prompt_tokens
            if completion_tokens is not None:
                ctx.total_completion_tokens += completion_tokens
            ctx.last_response_end_ns = gateway_end_ns
            if ctx.state != "FINISHED" and ctx.in_flight_requests == 0:
                ctx.state = "TOOL_WAITING"

        record = GatewayRequestRecord(
            run_task_id=ctx.run_task_id,
            priority=priority,
            role=role,
            turn_index=turn_index,
            request_id=request_id,
            streamed=streamed,
            http_status=http_status,
            gateway_arrival_ns=gateway_arrival_ns,
            gateway_forward_ns=gateway_forward_ns,
            gateway_first_byte_ns=gateway_first_byte_ns,
            gateway_end_ns=gateway_end_ns,
            gateway_hold_ms=gateway_hold_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            error=error,
        )
        try:
            await active_policy.after_llm_response(ctx, record)
        finally:
            await _append_jsonl(requests_jsonl_path, record.to_dict())

    @app.post(ROUTE_CHAT_COMPLETIONS)
    async def chat_completions(request: Request) -> Response:
        nonlocal wire_order_counter, replay_resolve_counter
        gateway_arrival_ns = time.monotonic_ns()

        forbidden_hdr = _find_forbidden_header(request.headers)
        if forbidden_hdr is not None:
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"Information boundary violation: forbidden header {forbidden_hdr!r}."
                },
            )

        raw_task_id = request.headers.get(HDR_TASK_ID)
        if raw_task_id is None or not raw_task_id.strip():
            return JSONResponse(
                status_code=400,
                content={"error": f"Missing required header {HDR_TASK_ID!r}."},
            )
        run_task_id = raw_task_id.strip()

        raw_priority = request.headers.get(HDR_TASK_PRIORITY)
        hdr_priority: str | None = None
        if raw_priority is not None and raw_priority.strip():
            hdr_priority = raw_priority.strip()
            if hdr_priority not in VALID_PRIORITIES:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": f"Invalid {HDR_TASK_PRIORITY!r}: {hdr_priority!r}. Must be one of {VALID_PRIORITIES}."
                    },
                )

        raw_role = request.headers.get(HDR_TASK_ROLE)
        if raw_role is None:
            role = "agent"
        else:
            role = raw_role.strip()
            if role not in VALID_ROLES:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": f"Invalid {HDR_TASK_ROLE!r}: {raw_role!r}. Must be one of {VALID_ROLES}."
                    },
                )

        raw_req_bytes_orig = await request.body()
        try:
            payload = json.loads(raw_req_bytes_orig)
        except Exception:
            return JSONResponse(status_code=400, content={"error": "Invalid JSON body."})

        if not isinstance(payload, dict):
            return JSONResponse(
                status_code=400, content={"error": "Expected JSON object."}
            )

        forbidden_key = _find_forbidden_payload_key(payload)
        if forbidden_key is not None:
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"Information boundary violation: forbidden key {forbidden_key!r}."
                },
            )

        raw_n = payload.get("n")
        if raw_n is not None and (not _is_strict_int(raw_n) or raw_n != 1):
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"Unsupported parallel sampling parameter n={raw_n!r}; benchmark contract requires n=1."
                },
            )

        async with tasks_lock:
            ctx = tasks.get(run_task_id)
            if ctx is None:
                effective_priority = hdr_priority if hdr_priority is not None else "normal"
                ctx = TaskContext(
                    run_task_id=run_task_id,
                    priority=effective_priority,
                    submitted_ns=gateway_arrival_ns,
                    gateway_registered_ns=gateway_arrival_ns,
                    state="IN_LLM",
                )
                tasks[run_task_id] = ctx
            else:
                effective_priority = (
                    hdr_priority if hdr_priority is not None else ctx.priority
                )
            ctx.in_flight_requests += 1
            if ctx.state != "FINISHED":
                ctx.state = "IN_LLM"

        fwd_headers = _filter_request_headers(request.headers)
        fwd_headers["content-type"] = "application/json"

        orig_payload = payload
        try:
            payload, fwd_headers = await active_policy.before_llm_request(
                ctx, payload, fwd_headers
            )
            async with tasks_lock:
                ctx.turn_count += 1
                turn_index = ctx.turn_count
        except BaseException:
            async with tasks_lock:
                ctx.in_flight_requests = max(0, ctx.in_flight_requests - 1)
                if ctx.state != "FINISHED" and ctx.in_flight_requests == 0:
                    ctx.state = "ARRIVED" if ctx.turn_count == 0 else "TOOL_WAITING"
            raise

        gateway_forward_ns = time.monotonic_ns()
        gateway_hold_ms = round((gateway_forward_ns - gateway_arrival_ns) / 1e6, 4)

        is_stream = payload.get("stream") is True
        resp: httpx.Response | None = None
        gateway_first_byte_ns: int | None = None
        handed_to_stream = False
        finalized = False

        matched_replay_turn: dict[str, Any] | None = None
        if replay_router is not None:
            req_branch_idx = request.headers.get("x-branch-idx")
            matched_replay_turn = replay_router.resolve_turn(
                run_task_id, role, payload, branch_idx=req_branch_idx
            )
            replay_resolve_counter += 1
            if replay_stats_path is not None and (replay_resolve_counter % 32 == 0):
                _spawn_cleanup(asyncio.to_thread(_dump_replay_stats_sync))
            if matched_replay_turn is not None:
                matched_xrid = str(matched_replay_turn["x_request_id"]).strip()
                for existing_hdr in [k for k in fwd_headers.keys() if k.lower() == "x-request-id"]:
                    del fwd_headers[existing_hdr]
                fwd_headers["X-Request-Id"] = matched_xrid

        incoming_xrid: str | None = None
        for hk, hv in fwd_headers.items():
            if hk.lower() == "x-request-id" and hv.strip():
                incoming_xrid = hv.strip()
                break
        if use_canonical_rid and not incoming_xrid:
            incoming_xrid = f"{run_task_id}-t{turn_index}-{uuid4().hex[:10]}"
            fwd_headers["X-Request-Id"] = incoming_xrid

        if matched_replay_turn is not None:
            matched_canon = str(matched_replay_turn.get("canonical_rid") or "").strip()
            if not matched_canon and incoming_xrid:
                matched_canon = (
                    incoming_xrid
                    if incoming_xrid.startswith("chatcmpl-")
                    else f"chatcmpl-{incoming_xrid}"
                )
            canonical_rid: str | None = matched_canon or None
        else:
            canonical_rid = (
                (incoming_xrid if incoming_xrid.startswith("chatcmpl-") else f"chatcmpl-{incoming_xrid}")
                if (use_canonical_rid and incoming_xrid)
                else None
            )

        wire_order_counter += 1
        my_wire_order = wire_order_counter
        orig_raw_body_str = (
            raw_req_bytes_orig.decode("utf-8", errors="replace")
            if http_turns_path is not None
            else ""
        )
        req_headers_lower = {k.lower(): v for k, v in fwd_headers.items()}
        server_arrival_ns: int | None = None
        server_dispatch_ns: int | None = None
        wire_trace_written = False

        async def _emit_wire_trace(**kwargs: Any) -> None:
            nonlocal wire_trace_written
            if not emit_engine_http_trace or wire_trace_written:
                return
            if await _write_engine_wire_trace(**kwargs):
                wire_trace_written = True

        async def _run_finalize(**kwargs: Any) -> None:
            nonlocal finalized
            finalized = True
            await asyncio.shield(_spawn_cleanup(_finalize_llm_turn(**kwargs)))

        try:
            clean_fwd_headers = _filter_request_headers(fwd_headers)
            clean_fwd_headers["content-type"] = "application/json"
            upstream_payload = _prepare_upstream_payload(payload, engine_name, is_stream, model_profile=model_profile)
            if (
                type(active_policy) is NoOpPolicy
                and payload is orig_payload
                and upstream_payload is payload
            ):
                body_bytes = raw_req_bytes_orig
            else:
                body_bytes = json.dumps(upstream_payload, ensure_ascii=False).encode("utf-8")

            client = await _get_client()
            upstream_url = (
                ROUTE_CHAT_COMPLETIONS
                if not request.url.query
                else f"{ROUTE_CHAT_COMPLETIONS}?{request.url.query}"
            )
            req = client.build_request(
                "POST",
                upstream_url,
                content=body_bytes,
                headers=clean_fwd_headers,
            )

            server_arrival_ns = time.monotonic_ns()
            server_dispatch_ns = server_arrival_ns

            if is_stream:
                try:
                    resp = await client.send(req, stream=True)
                except httpx.RequestError as exc:
                    server_end_ns = time.monotonic_ns()
                    gateway_end_ns = time.monotonic_ns()
                    err_msg = f"{type(exc).__name__}: {exc}"
                    await _emit_wire_trace(
                        order=my_wire_order,
                        server_arrival_ns=server_arrival_ns,
                        server_dispatch_ns=server_dispatch_ns,
                        first_stream_output_ns=None,
                        last_stream_output_ns=None,
                        server_end_ns=server_end_ns,
                        http_status=502,
                        streamed=True,
                        request_id=None,
                        x_request_id=incoming_xrid,
                        prompt_tokens=None,
                        completion_tokens=None,
                        upstream_metrics=None,
                        req_headers_dict=req_headers_lower,
                        orig_raw_body_str=orig_raw_body_str,
                    )
                    await _run_finalize(
                        ctx=ctx,
                        priority=effective_priority,
                        role=role,
                        turn_index=turn_index,
                        request_id=None,
                        streamed=True,
                        http_status=502,
                        gateway_arrival_ns=gateway_arrival_ns,
                        gateway_forward_ns=gateway_forward_ns,
                        gateway_first_byte_ns=None,
                        gateway_end_ns=gateway_end_ns,
                        gateway_hold_ms=gateway_hold_ms,
                        prompt_tokens=None,
                        completion_tokens=None,
                        error=err_msg,
                    )
                    return JSONResponse(
                        status_code=502,
                        content={"error": f"Upstream vLLM request failed: {exc}"},
                    )

                if resp.status_code >= 400:
                    err_chunks: list[bytes] = []
                    err_read_exc: httpx.RequestError | None = None
                    try:
                        async for chunk in resp.aiter_bytes():
                            if not chunk:
                                continue
                            if gateway_first_byte_ns is None:
                                gateway_first_byte_ns = time.monotonic_ns()
                            err_chunks.append(chunk)
                    except httpx.RequestError as exc:
                        err_read_exc = exc
                    await resp.aclose()
                    server_end_ns = time.monotonic_ns()
                    resp_status = resp.status_code
                    resp_headers = _filter_response_headers(resp.headers)
                    resp_media_type = resp.headers.get("content-type", "application/json")
                    resp = None

                    gateway_end_ns = time.monotonic_ns()
                    raw_err = b"".join(err_chunks)
                    if err_read_exc is not None and not raw_err:
                        err_text = f"{type(err_read_exc).__name__}: {err_read_exc}"
                    else:
                        err_text = raw_err.decode("utf-8", errors="replace")[:500] or (
                            f"HTTP {resp_status}"
                        )
                    await _emit_wire_trace(
                        order=my_wire_order,
                        server_arrival_ns=server_arrival_ns,
                        server_dispatch_ns=server_dispatch_ns,
                        first_stream_output_ns=None,
                        last_stream_output_ns=None,
                        server_end_ns=server_end_ns,
                        http_status=resp_status,
                        streamed=True,
                        request_id=None,
                        x_request_id=incoming_xrid,
                        prompt_tokens=None,
                        completion_tokens=None,
                        upstream_metrics=None,
                        req_headers_dict=req_headers_lower,
                        orig_raw_body_str=orig_raw_body_str,
                    )
                    await _run_finalize(
                        ctx=ctx,
                        priority=effective_priority,
                        role=role,
                        turn_index=turn_index,
                        request_id=None,
                        streamed=True,
                        http_status=resp_status,
                        gateway_arrival_ns=gateway_arrival_ns,
                        gateway_forward_ns=gateway_forward_ns,
                        gateway_first_byte_ns=gateway_first_byte_ns,
                        gateway_end_ns=gateway_end_ns,
                        gateway_hold_ms=gateway_hold_ms,
                        prompt_tokens=None,
                        completion_tokens=None,
                        error=err_text,
                    )
                    return Response(
                        content=raw_err,
                        status_code=resp_status,
                        headers=resp_headers,
                        media_type=resp_media_type,
                    )

                sse_headers = _filter_response_headers(resp.headers)
                sse_headers.setdefault("Cache-Control", "no-cache")
                sse_headers.setdefault("X-Accel-Buffering", "no")
                stream_resp = resp

                first_byte_ns: int | None = None
                first_stream_tok_ns: int | None = None
                last_stream_tok_ns: int | None = None
                stamped_server_end_ns: int | None = None
                stamped_gateway_end_ns: int | None = None

                def _stamp_stream_end() -> None:
                    nonlocal last_stream_tok_ns, stamped_server_end_ns, stamped_gateway_end_ns
                    now_end = time.monotonic_ns()
                    if last_stream_tok_ns is None:
                        last_stream_tok_ns = now_end
                    if stamped_server_end_ns is None:
                        stamped_server_end_ns = now_end
                    if stamped_gateway_end_ns is None:
                        gw_end = time.monotonic_ns()
                        stamped_gateway_end_ns = max(stamped_server_end_ns, gw_end)
                req_id: str | None = canonical_rid
                prompt_toks: int | None = None
                comp_toks: int | None = None
                upstream_metrics: dict[str, Any] | None = None
                stream_error: str | None = None
                completed_cleanly = False
                saw_done = False
                sse_buf = bytearray()
                stream_cleanup_task: asyncio.Task[Any] | None = None
                need_sse_transform = bool(canonical_rid is not None or enable_parser_norm)
                stream_norm = (
                    Qwen3StreamNormalizer(
                        payload,
                        canonical_id=canonical_rid,
                        enable_parser_fallback=enable_parser_norm,
                    )
                    if need_sse_transform
                    else None
                )

                def _observe_parsed_sse_json(data_str: str) -> None:
                    nonlocal req_id, prompt_toks, comp_toks, upstream_metrics, first_stream_tok_ns, last_stream_tok_ns, saw_done
                    if data_str == "[DONE]":
                        saw_done = True
                        return
                    try:
                        obj = json.loads(data_str)
                    except Exception:
                        return
                    if not isinstance(obj, dict):
                        return
                    if req_id is None and isinstance(obj.get("id"), str):
                        req_id = obj["id"]
                    if isinstance(obj.get("metrics"), dict):
                        upstream_metrics = obj["metrics"]
                    usage = obj.get("usage")
                    if isinstance(usage, dict):
                        pt = usage.get("prompt_tokens")
                        ct = usage.get("completion_tokens")
                        if _is_strict_int(pt):
                            prompt_toks = pt
                        if _is_strict_int(ct):
                            comp_toks = ct
                    for ch in obj.get("choices") or []:
                        if not isinstance(ch, dict):
                            continue
                        delta = ch.get("delta") or {}
                        if isinstance(delta, dict) and any(
                            delta.get(k) for k in ("content", "reasoning", "reasoning_content", "tool_calls")
                        ):
                            now_tok = time.monotonic_ns()
                            if first_stream_tok_ns is None:
                                first_stream_tok_ns = now_tok
                            last_stream_tok_ns = now_tok
                            break

                def _handle_one_sse_line(raw_line_with_nl: bytes) -> bytes:
                    stripped = raw_line_with_nl.strip()
                    if not stripped.startswith(b"data:"):
                        return raw_line_with_nl
                    data_str = stripped[5:].strip().decode("utf-8", errors="replace")
                    if not data_str:
                        return raw_line_with_nl
                    # Observe raw upstream SSE before stream_norm buffering so
                    # multi-chunk XML <tool_call> buffering never collapses first == last.
                    _observe_parsed_sse_json(data_str)
                    if stream_norm is None:
                        return raw_line_with_nl
                    transformed_list = stream_norm.process_sse_data_line(data_str)
                    emitted = bytearray()
                    for item_str in transformed_list:
                        emitted.extend(f"data: {item_str}\n\n".encode("utf-8"))
                    return bytes(emitted)

                def _drain_sse_buffer(flush: bool = False) -> bytes:
                    nonlocal saw_done
                    out_bytes = bytearray()
                    while True:
                        idx = sse_buf.find(b"\n")
                        if idx == -1:
                            if sse_buf:
                                rem_check = bytes(sse_buf).strip()
                                if (
                                    rem_check.startswith(b"data:")
                                    and rem_check[5:].strip() == b"[DONE]"
                                ):
                                    saw_done = True
                                if flush:
                                    rem = bytes(sse_buf)
                                    sse_buf.clear()
                                    out_bytes.extend(_handle_one_sse_line(rem))
                            break
                        raw_line = bytes(sse_buf[: idx + 1])
                        del sse_buf[: idx + 1]
                        out_bytes.extend(_handle_one_sse_line(raw_line))
                    return bytes(out_bytes)

                async def _cleanup() -> None:
                    try:
                        await stream_resp.aclose()
                    except Exception:
                        pass
                    server_end_ns = (
                        stamped_server_end_ns
                        if stamped_server_end_ns is not None
                        else time.monotonic_ns()
                    )
                    end_ns = (
                        stamped_gateway_end_ns
                        if stamped_gateway_end_ns is not None
                        else time.monotonic_ns()
                    )
                    if end_ns < server_end_ns:
                        end_ns = server_end_ns
                    eff_last_tok_ns = (
                        last_stream_tok_ns if last_stream_tok_ns is not None else server_end_ns
                    )
                    await _emit_wire_trace(
                        order=my_wire_order,
                        server_arrival_ns=server_arrival_ns,
                        server_dispatch_ns=server_dispatch_ns,
                        first_stream_output_ns=first_stream_tok_ns,
                        last_stream_output_ns=eff_last_tok_ns,
                        server_end_ns=server_end_ns,
                        http_status=stream_resp.status_code,
                        streamed=True,
                        request_id=req_id,
                        x_request_id=incoming_xrid,
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        upstream_metrics=upstream_metrics,
                        req_headers_dict=req_headers_lower,
                        orig_raw_body_str=orig_raw_body_str,
                    )
                    await _finalize_llm_turn(
                        ctx=ctx,
                        priority=effective_priority,
                        role=role,
                        turn_index=turn_index,
                        request_id=req_id,
                        streamed=True,
                        http_status=stream_resp.status_code,
                        gateway_arrival_ns=gateway_arrival_ns,
                        gateway_forward_ns=gateway_forward_ns,
                        gateway_first_byte_ns=first_byte_ns,
                        gateway_end_ns=end_ns,
                        gateway_hold_ms=gateway_hold_ms,
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        error=stream_error,
                    )

                def _ensure_stream_cleanup(
                    fallback_err: str = "stream_aborted",
                ) -> asyncio.Task[Any]:
                    nonlocal stream_cleanup_task, stream_error
                    if stream_cleanup_task is not None:
                        return stream_cleanup_task
                    _drain_sse_buffer(flush=True)
                    if not (completed_cleanly or saw_done) and stream_error is None:
                        stream_error = fallback_err
                    stream_cleanup_task = _spawn_cleanup(_cleanup())
                    return stream_cleanup_task

                async def _sse_stream() -> AsyncIterator[bytes]:
                    nonlocal first_byte_ns, stream_error, completed_cleanly
                    try:
                        async for chunk in stream_resp.aiter_bytes():
                            if not chunk:
                                continue
                            if first_byte_ns is None:
                                first_byte_ns = time.monotonic_ns()
                            sse_buf.extend(chunk)
                            out_b = _drain_sse_buffer(flush=False)
                            if saw_done:
                                _stamp_stream_end()
                            if stream_norm is None:
                                yield chunk
                            elif out_b:
                                yield out_b
                        tail_b = _drain_sse_buffer(flush=True)
                        _stamp_stream_end()
                        if stream_norm is not None and tail_b:
                            yield tail_b
                        completed_cleanly = True
                    except Exception as exc:
                        stream_error = f"{type(exc).__name__}: {exc}"
                        raise
                    finally:
                        await asyncio.shield(_ensure_stream_cleanup("stream_aborted"))

                sse_gen = _sse_stream()

                async def _on_response_exit() -> None:
                    async def _exit_cleanup() -> None:
                        if not getattr(sse_gen, "ag_running", False):
                            try:
                                await sse_gen.aclose()
                            except BaseException:
                                pass
                        await _ensure_stream_cleanup("client_cancelled_or_aborted")

                    await asyncio.shield(_spawn_cleanup(_exit_cleanup()))

                streaming_response = _ManagedStreamingResponse(
                    sse_gen,
                    _on_response_exit,
                    status_code=stream_resp.status_code,
                    media_type="text/event-stream",
                    headers=sse_headers,
                )
                handed_to_stream = True
                if (mw_stack := request.scope.get("fastapi_middleware_astack")) is not None:
                    mw_stack.callback(
                        lambda: _ensure_stream_cleanup("client_cancelled_or_aborted")
                    )
                return streaming_response

            # Non-streaming path (stream is False / omitted)
            try:
                resp = await client.send(req, stream=True)
            except httpx.RequestError as exc:
                server_end_ns = time.monotonic_ns()
                gateway_end_ns = time.monotonic_ns()
                err_msg = f"{type(exc).__name__}: {exc}"
                await _emit_wire_trace(
                    order=my_wire_order,
                    server_arrival_ns=server_arrival_ns,
                    server_dispatch_ns=server_dispatch_ns,
                    first_stream_output_ns=None,
                    last_stream_output_ns=None,
                    server_end_ns=server_end_ns,
                    http_status=502,
                    streamed=False,
                    request_id=None,
                    x_request_id=incoming_xrid,
                    prompt_tokens=None,
                    completion_tokens=None,
                    upstream_metrics=None,
                    req_headers_dict=req_headers_lower,
                    orig_raw_body_str=orig_raw_body_str,
                )
                await _run_finalize(
                    ctx=ctx,
                    priority=effective_priority,
                    role=role,
                    turn_index=turn_index,
                    request_id=None,
                    streamed=False,
                    http_status=502,
                    gateway_arrival_ns=gateway_arrival_ns,
                    gateway_forward_ns=gateway_forward_ns,
                    gateway_first_byte_ns=None,
                    gateway_end_ns=gateway_end_ns,
                    gateway_hold_ms=gateway_hold_ms,
                    prompt_tokens=None,
                    completion_tokens=None,
                    error=err_msg,
                )
                return JSONResponse(
                    status_code=502,
                    content={"error": f"Upstream vLLM request failed: {exc}"},
                )

            body_chunks: list[bytes] = []
            read_error: str | None = None
            try:
                async for chunk in resp.aiter_bytes():
                    if not chunk:
                        continue
                    if gateway_first_byte_ns is None:
                        gateway_first_byte_ns = time.monotonic_ns()
                    body_chunks.append(chunk)
            except httpx.RequestError as exc:
                read_error = f"{type(exc).__name__}: {exc}"

            await resp.aclose()
            server_end_ns = time.monotonic_ns()
            resp_status = resp.status_code
            resp_headers = _filter_response_headers(resp.headers)
            resp_media_type = resp.headers.get("content-type", "application/json")
            resp = None

            if read_error is not None:
                gateway_end_ns = time.monotonic_ns()
                await _emit_wire_trace(
                    order=my_wire_order,
                    server_arrival_ns=server_arrival_ns,
                    server_dispatch_ns=server_dispatch_ns,
                    first_stream_output_ns=None,
                    last_stream_output_ns=None,
                    server_end_ns=server_end_ns,
                    http_status=502,
                    streamed=False,
                    request_id=None,
                    x_request_id=incoming_xrid,
                    prompt_tokens=None,
                    completion_tokens=None,
                    upstream_metrics=None,
                    req_headers_dict=req_headers_lower,
                    orig_raw_body_str=orig_raw_body_str,
                )
                await _run_finalize(
                    ctx=ctx,
                    priority=effective_priority,
                    role=role,
                    turn_index=turn_index,
                    request_id=None,
                    streamed=False,
                    http_status=502,
                    gateway_arrival_ns=gateway_arrival_ns,
                    gateway_forward_ns=gateway_forward_ns,
                    gateway_first_byte_ns=gateway_first_byte_ns,
                    gateway_end_ns=gateway_end_ns,
                    gateway_hold_ms=gateway_hold_ms,
                    prompt_tokens=None,
                    completion_tokens=None,
                    error=read_error,
                )
                return JSONResponse(
                    status_code=502,
                    content={"error": f"Upstream vLLM response read failed: {read_error}"},
                )

            raw_body = b"".join(body_chunks)
            request_id: str | None = canonical_rid
            prompt_tokens: int | None = None
            completion_tokens: int | None = None
            upstream_metrics_ns: dict[str, Any] | None = None
            error_msg: str | None = None

            try:
                parsed = json.loads(raw_body)
            except Exception:
                parsed = None

            if isinstance(parsed, dict) and resp_status == 200:
                if canonical_rid is not None or enable_parser_norm:
                    if enable_parser_norm:
                        parsed = normalize_non_stream_response(
                            parsed, payload, canonical_id=canonical_rid
                        )
                    elif canonical_rid is not None:
                        parsed["id"] = canonical_rid
                    raw_body = json.dumps(parsed, ensure_ascii=False).encode("utf-8")

            if isinstance(parsed, dict):
                if isinstance(parsed.get("id"), str):
                    request_id = parsed["id"]
                if isinstance(parsed.get("metrics"), dict):
                    upstream_metrics_ns = parsed["metrics"]
                usage = parsed.get("usage")
                if isinstance(usage, dict):
                    pt = usage.get("prompt_tokens")
                    ct = usage.get("completion_tokens")
                    if _is_strict_int(pt):
                        prompt_tokens = pt
                    if _is_strict_int(ct):
                        completion_tokens = ct

            if resp_status >= 400:
                request_id = None
                if isinstance(parsed, dict) and "error" in parsed:
                    error_msg = json.dumps(parsed["error"], ensure_ascii=False)[:500]
                else:
                    error_msg = raw_body.decode("utf-8", errors="replace")[:500] or (
                        f"HTTP {resp_status}"
                    )

            gateway_end_ns = time.monotonic_ns()
            await _emit_wire_trace(
                order=my_wire_order,
                server_arrival_ns=server_arrival_ns,
                server_dispatch_ns=server_dispatch_ns,
                first_stream_output_ns=None,
                last_stream_output_ns=None,
                server_end_ns=server_end_ns,
                http_status=resp_status,
                streamed=False,
                request_id=request_id,
                x_request_id=incoming_xrid,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                upstream_metrics=upstream_metrics_ns,
                req_headers_dict=req_headers_lower,
                orig_raw_body_str=orig_raw_body_str,
            )

            await _run_finalize(
                ctx=ctx,
                priority=effective_priority,
                role=role,
                turn_index=turn_index,
                request_id=request_id,
                streamed=False,
                http_status=resp_status,
                gateway_arrival_ns=gateway_arrival_ns,
                gateway_forward_ns=gateway_forward_ns,
                gateway_first_byte_ns=gateway_first_byte_ns,
                gateway_end_ns=gateway_end_ns,
                gateway_hold_ms=gateway_hold_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                error=error_msg,
            )

            return Response(
                content=raw_body,
                status_code=resp_status,
                headers=resp_headers,
                media_type=resp_media_type,
            )
        finally:
            if not handed_to_stream and not finalized:
                finalized = True
                pending_resp = resp
                aborted_status = (
                    pending_resp.status_code
                    if (pending_resp is not None and pending_resp.status_code >= 400)
                    else 499
                )

                async def _abort_cleanup() -> None:
                    if pending_resp is not None:
                        try:
                            await pending_resp.aclose()
                        except Exception:
                            pass
                    end_ns = time.monotonic_ns()
                    eff_srv_arr = server_arrival_ns if server_arrival_ns is not None else gateway_forward_ns
                    eff_srv_disp = server_dispatch_ns if server_dispatch_ns is not None else eff_srv_arr
                    await _emit_wire_trace(
                        order=my_wire_order,
                        server_arrival_ns=eff_srv_arr,
                        server_dispatch_ns=eff_srv_disp,
                        first_stream_output_ns=None,
                        last_stream_output_ns=None,
                        server_end_ns=end_ns,
                        http_status=aborted_status,
                        streamed=is_stream,
                        request_id=None,
                        x_request_id=incoming_xrid,
                        prompt_tokens=None,
                        completion_tokens=None,
                        upstream_metrics=None,
                        req_headers_dict=req_headers_lower,
                        orig_raw_body_str=orig_raw_body_str,
                    )
                    await _finalize_llm_turn(
                        ctx=ctx,
                        priority=effective_priority,
                        role=role,
                        turn_index=turn_index,
                        request_id=None,
                        streamed=is_stream,
                        http_status=aborted_status,
                        gateway_arrival_ns=gateway_arrival_ns,
                        gateway_forward_ns=gateway_forward_ns,
                        gateway_first_byte_ns=gateway_first_byte_ns,
                        gateway_end_ns=end_ns,
                        gateway_hold_ms=gateway_hold_ms,
                        prompt_tokens=None,
                        completion_tokens=None,
                        error="client_cancelled_or_aborted",
                    )

                _spawn_cleanup(_abort_cleanup())

    return app
