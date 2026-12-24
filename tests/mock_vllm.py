"""Local Mock Layer-3 vLLM server, Uvicorn server runner, and custom test policies."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import socket
import threading
import time
from typing import Any, AsyncIterator
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
import uvicorn

from bench.contracts import (
    DEFAULT_MODEL_ID,
    FILE_METRICS_FINAL_PROM,
    FILE_METRICS_INITIAL_PROM,
    FILE_VLLM_HTTP_JSONL,
    FILE_VLLM_WORKER_JSONL,
    GatewayRequestRecord,
    SchedulerPolicy,
    TaskContext,
)


def find_ephemeral_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_http_ok(url: str, timeout_s: float = 10.0) -> None:
    from urllib.request import ProxyHandler, Request as UrlRequest, build_opener

    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            req = UrlRequest(url, method="GET")
            with opener.open(req, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # pragma: no cover - startup poll
            last_err = exc
        time.sleep(0.03)
    raise TimeoutError(f"Timed out waiting for {url}: {last_err}")


class UvicornThreadServer:
    """Runs a FastAPI app inside a background thread on a dedicated loopback port."""

    def __init__(self, app: FastAPI, host: str = "127.0.0.1", port: int | None = None) -> None:
        self.app = app
        self.host = host
        self.port = port if port is not None else find_ephemeral_port(host)
        self.base_url = f"http://{self.host}:{self.port}"
        config = uvicorn.Config(
            app,
            host=self.host,
            port=self.port,
            log_level="critical",
            access_log=False,
            lifespan="on",
        )
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._thread = threading.Thread(target=self._server.run, name=f"uvicorn-{self.port}", daemon=True)

    def start(self, readiness_path: str = "/health") -> "UvicornThreadServer":
        self._thread.start()
        wait_http_ok(f"{self.base_url}{readiness_path}")
        return self

    def stop(self) -> None:
        self._server.should_exit = True
        if self._thread.is_alive():
            self._thread.join(timeout=10.0)


class SlowPolicy(SchedulerPolicy):
    """Test SchedulerPolicy that holds every LLM turn by ~50ms and records lifecycle events."""

    instances: list["SlowPolicy"] = []

    def __init__(self, hold_s: float = 0.05) -> None:
        self.hold_s = hold_s
        self.events: list[dict[str, Any]] = []
        SlowPolicy.instances.append(self)

    async def on_task_start(self, ctx: TaskContext) -> None:
        self.events.append(
            {
                "hook": "on_task_start",
                "run_task_id": ctx.run_task_id,
                "priority": ctx.priority,
                "benchmark": ctx.benchmark,
                "at_ns": time.monotonic_ns(),
            }
        )

    async def before_llm_request(
        self,
        ctx: TaskContext,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        await asyncio.sleep(self.hold_s)
        updated_headers = dict(headers)
        updated_headers["X-Scheduler-Tag"] = f"held-{ctx.priority}"
        self.events.append(
            {
                "hook": "before_llm_request",
                "run_task_id": ctx.run_task_id,
                "priority": ctx.priority,
                "at_ns": time.monotonic_ns(),
            }
        )
        return payload, updated_headers

    async def after_llm_response(self, ctx: TaskContext, record: GatewayRequestRecord) -> None:
        self.events.append(
            {
                "hook": "after_llm_response",
                "run_task_id": ctx.run_task_id,
                "request_id": record.request_id,
                "hold_ms": record.gateway_hold_ms,
                "http_status": record.http_status,
                "at_ns": time.monotonic_ns(),
            }
        )

    async def on_task_end(self, ctx: TaskContext, status: str) -> None:
        self.events.append(
            {
                "hook": "on_task_end",
                "run_task_id": ctx.run_task_id,
                "status": status,
                "at_ns": time.monotonic_ns(),
            }
        )


class RaisingPolicy(SchedulerPolicy):
    """Test SchedulerPolicy that raises RuntimeError in before_llm_request when requested."""

    async def on_task_start(self, ctx: TaskContext) -> None:
        return None

    async def before_llm_request(
        self,
        ctx: TaskContext,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        if headers.get("x-trigger-policy-error") == "1":
            raise RuntimeError("Simulated scheduler policy failure")
        return payload, headers

    async def after_llm_response(self, ctx: TaskContext, record: GatewayRequestRecord) -> None:
        return None

    async def on_task_end(self, ctx: TaskContext, status: str) -> None:
        return None


class MockVLLMBackend:
    """Deterministic local Mock vLLM engine emitting authentic HTTP, Worker, and Prometheus traces."""

    def __init__(
        self,
        run_dir: Path | None = None,
        *,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> None:
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.model_id = model_id
        self._lock = threading.Lock()
        self.order_seq = 0
        self.worker_step_seq = 0
        self.prompt_tokens_total = 0
        self.generation_tokens_total = 0
        self.request_success_total = 0
        self.captured_requests: list[dict[str, Any]] = []
        self.app = self._build_app()
        self.server: UvicornThreadServer | None = None

    @property
    def base_url(self) -> str:
        assert self.server is not None, "MockVLLMBackend has not been started"
        return self.server.base_url

    def render_prometheus_text(self) -> str:
        with self._lock:
            pt = self.prompt_tokens_total
            gt = self.generation_tokens_total
            rs = self.request_success_total
        lines = [
            f'vllm:num_requests_running{{model_name="{self.model_id}"}} 0.0',
            f'vllm:num_requests_waiting{{model_name="{self.model_id}"}} 0.0',
            f'vllm:kv_cache_usage_perc{{model_name="{self.model_id}"}} 0.01',
            f'vllm:prefix_cache_hits_total{{model_name="{self.model_id}"}} 0.0',
            f'vllm:prefix_cache_queries_total{{model_name="{self.model_id}"}} {float(pt)}',
            f'vllm:num_preemptions_total{{model_name="{self.model_id}"}} 0.0',
            f'vllm:prompt_tokens_total{{model_name="{self.model_id}"}} {float(pt)}',
            f'vllm:prompt_tokens_by_source_total{{model_name="{self.model_id}",source="local_compute"}} {float(pt)}',
            f'vllm:generation_tokens_total{{model_name="{self.model_id}"}} {float(gt)}',
            f'vllm:request_success_total{{model_name="{self.model_id}"}} {float(rs)}',
        ]
        return "\n".join(lines) + "\n"

    def write_prom_snapshot(self, filename: str) -> None:
        if self.run_dir is None:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / filename).write_text(self.render_prometheus_text(), encoding="utf-8")

    def start(self, port: int | None = None) -> "MockVLLMBackend":
        if self.run_dir is not None:
            self.write_prom_snapshot(FILE_METRICS_INITIAL_PROM)
        self.server = UvicornThreadServer(self.app, port=port).start("/health")
        return self

    def stop(self) -> None:
        if self.run_dir is not None:
            self.write_prom_snapshot(FILE_METRICS_FINAL_PROM)
        if self.server is not None:
            self.server.stop()

    def _append_traces(
        self,
        *,
        http_rec: dict[str, Any],
        worker_step_before_ns: int | None,
        worker_step_at_ns: int | None,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        with self._lock:
            if http_rec.get("http_status") == 200 and http_rec.get("request_id"):
                self.prompt_tokens_total += prompt_tokens
                self.generation_tokens_total += completion_tokens
                self.request_success_total += 1

            if self.run_dir is None:
                return
            self.run_dir.mkdir(parents=True, exist_ok=True)

            if (
                http_rec.get("http_status") == 200
                and http_rec.get("request_id")
                and worker_step_before_ns is not None
                and worker_step_at_ns is not None
            ):
                self.worker_step_seq += 1
                internal_id = f"{http_rec['request_id']}-a1b2c3d4"
                total_sched = prompt_tokens + completion_tokens
                worker_rec = {
                    "step": self.worker_step_seq,
                    "before_ns": worker_step_before_ns,
                    "at_ns": worker_step_at_ns,
                    "tokens_by_request": {internal_id: total_sched},
                    "prefill_by_request": {internal_id: prompt_tokens},
                    "new_requests": {
                        internal_id: {"prompt_length": prompt_tokens, "computed_before": 0}
                    },
                    "resumed_request_ids": [],
                    "preempted_request_ids": [],
                }
                with (self.run_dir / FILE_VLLM_WORKER_JSONL).open("a", encoding="utf-8") as wf:
                    wf.write(json.dumps(worker_rec, separators=(",", ":")) + "\n")

            with (self.run_dir / FILE_VLLM_HTTP_JSONL).open("a", encoding="utf-8") as hf:
                hf.write(json.dumps(http_rec, separators=(",", ":")) + "\n")

    def _record_capture(self, request: Request, raw_body: bytes) -> None:
        parsed_body: Any = None
        if raw_body:
            try:
                parsed_body = json.loads(raw_body.decode("utf-8"))
            except Exception:
                parsed_body = raw_body.decode("utf-8", errors="replace")
        with self._lock:
            self.captured_requests.append(
                {
                    "method": request.method,
                    "path": request.url.path,
                    "query": request.url.query,
                    "headers": dict(request.headers),
                    "body": parsed_body,
                    "at_ns": time.monotonic_ns(),
                }
            )

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="Mock Layer-3 vLLM Engine")

        @app.get("/health")
        async def health(request: Request) -> dict[str, Any]:
            self._record_capture(request, b"")
            return {"status": "ok"}

        @app.get("/metrics")
        async def metrics() -> PlainTextResponse:
            return PlainTextResponse(self.render_prometheus_text())

        @app.get("/v1/models")
        async def models(request: Request) -> dict[str, Any]:
            self._record_capture(request, b"")
            return {
                "object": "list",
                "data": [
                    {
                        "id": self.model_id,
                        "object": "model",
                        "root": self.model_id,
                        "max_model_len": 32768,
                    }
                ],
            }

        @app.post("/tokenize")
        async def tokenize(request: Request) -> dict[str, Any]:
            raw = await request.body()
            self._record_capture(request, raw)
            data = json.loads(raw.decode("utf-8")) if raw else {}
            msgs = data.get("messages") or []
            text_len = sum(len(str(m.get("content", ""))) for m in msgs)
            count = max(8, text_len // 4 + 10)
            return {
                "count": count,
                "max_model_len": 32768,
                "tokens": list(range(min(count, 16))),
                "query_echo": request.url.query,
            }

        @app.post("/v1/chat/completions")
        async def chat_completions(request: Request) -> Any:
            server_arrival_ns = time.monotonic_ns()
            raw = await request.body()
            self._record_capture(request, raw)
            server_dispatch_ns = time.monotonic_ns()
            payload = json.loads(raw.decode("utf-8"))
            is_stream = payload.get("stream") is True

            with self._lock:
                self.order_seq += 1
                order = self.order_seq

            fault_mode = request.headers.get("x-mock-fault", "")
            messages = payload.get("messages") or []
            joined_prompt = " ".join(str(m.get("content", "")) for m in messages)

            if fault_mode == "http500" or "[MOCK_HTTP_500]" in joined_prompt:
                server_end_ns = time.monotonic_ns()
                self._append_traces(
                    http_rec={
                        "order": order,
                        "server_arrival_ns": server_arrival_ns,
                        "server_dispatch_ns": server_dispatch_ns,
                        "server_end_ns": server_end_ns,
                        "gated": False,
                        "gate_timeout": False,
                        "http_status": 500,
                        "streamed": is_stream,
                        "request_id": None,
                        "usage": None,
                        "metrics": None,
                        "first_stream_output_ns": None,
                    },
                    worker_step_before_ns=None,
                    worker_step_at_ns=None,
                    prompt_tokens=0,
                    completion_tokens=0,
                )
                return JSONResponse(
                    status_code=500,
                    content={"error": {"message": "Simulated vLLM internal engine error", "code": 500}},
                )

            req_id = f"chatcmpl-mock-{order:04d}-{uuid.uuid4().hex[:8]}"
            prompt_tokens = max(12, len(joined_prompt) // 4 + 8)
            completion_tokens = 9
            metrics_obj = {
                "queue_time_ms": 1.25,
                "time_to_first_token_ms": 3.5,
                "mean_itl_ms": 1.1,
            }
            usage_obj = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }

            # For BFCL irrelevance_136: intentionally emit a bogus tool call so official grader fails it!
            force_bad_tool = "Vice President of United States" in joined_prompt
            reply_text = f"Mock deterministic answer for request {order}."

            if is_stream:
                async def _stream_gen() -> AsyncIterator[bytes]:
                    w_before = time.monotonic_ns()
                    await asyncio.sleep(0.002)
                    first_out_ns = time.monotonic_ns()

                    if fault_mode == "midstream_drop":
                        chunk1 = json.dumps(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "model": self.model_id,
                                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Part1"}, "finish_reason": None}],
                            }
                        )
                        yield f"data: {chunk1}\n\n".encode("utf-8")
                        await asyncio.sleep(0.005)
                        raise RuntimeError("Simulated upstream mid-stream crash")

                    if fault_mode == "slow_stream":
                        for piece in ("Slow-0 ", "Slow-1 ", "Slow-2 ", "Slow-3 "):
                            c_json = json.dumps(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "model": self.model_id,
                                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                                }
                            )
                            yield f"data: {c_json}\n\n".encode("utf-8")
                            await asyncio.sleep(0.08)

                    # Construct standard SSE events and slice them at awkward cross-line boundaries
                    ev1 = json.dumps(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "model": self.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": "Hello "},
                                    "finish_reason": None,
                                }
                            ],
                        },
                        ensure_ascii=False,
                    )
                    ev2 = json.dumps(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "model": self.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": "world!"},
                                    "finish_reason": "stop",
                                    "metrics": metrics_obj,
                                }
                            ],
                        },
                        ensure_ascii=False,
                    )
                    ev3 = json.dumps(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "model": self.model_id,
                            "choices": [],
                            "usage": usage_obj,
                            "metrics": metrics_obj,
                        },
                        ensure_ascii=False,
                    )
                    # Deliberately omit trailing \n after [DONE] when fragmented mode is requested
                    full_sse = (
                        f"data: {ev1}\r\n\r\n"
                        f"data: {ev2}\n\n"
                        f"data: {ev3}\n\n"
                        f"data: [DONE]"
                        + ("" if fault_mode == "no_trailing_nl" else "\n\n")
                    ).encode("utf-8")

                    # Split into jagged odd-sized byte slices across lines and JSON keys.
                    # Stamp server_end_ns (and record the trace) immediately before yielding
                    # the slice that finishes `data: [DONE]` or the final byte — matching
                    # serving_probe.py — so the gateway cannot observe [DONE] and stamp
                    # gateway_end_ns before this generator resumes from the post-yield sleep.
                    done_pos = full_sse.find(b"data: [DONE]")
                    done_end = (done_pos + len(b"data: [DONE]")) if done_pos >= 0 else len(full_sse)
                    step_sizes = (3, 17, 29, 11, 43, 19)
                    pos = 0
                    s_idx = 0
                    trace_recorded = False
                    while pos < len(full_sse):
                        sz = step_sizes[s_idx % len(step_sizes)]
                        next_pos = pos + sz
                        if not trace_recorded and next_pos >= done_end:
                            w_after = time.monotonic_ns()
                            server_end_ns = w_after
                            self._append_traces(
                                http_rec={
                                    "order": order,
                                    "server_arrival_ns": server_arrival_ns,
                                    "server_dispatch_ns": server_dispatch_ns,
                                    "server_end_ns": server_end_ns,
                                    "gated": False,
                                    "gate_timeout": False,
                                    "http_status": 200,
                                    "streamed": True,
                                    "request_id": req_id,
                                    "usage": usage_obj,
                                    "metrics": metrics_obj,
                                    "first_stream_output_ns": first_out_ns,
                                },
                                worker_step_before_ns=w_before,
                                worker_step_at_ns=w_after,
                                prompt_tokens=prompt_tokens,
                                completion_tokens=completion_tokens,
                            )
                            trace_recorded = True
                        yield full_sse[pos:next_pos]
                        pos = next_pos
                        s_idx += 1
                        if pos < len(full_sse):
                            await asyncio.sleep(0.0005)

                return StreamingResponse(_stream_gen(), media_type="text/event-stream")

            # Non-streaming response
            w_before = time.monotonic_ns()
            await asyncio.sleep(0.002)
            w_after = time.monotonic_ns()

            if force_bad_tool:
                msg_obj: dict[str, Any] = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_bad_irrel_1",
                            "type": "function",
                            "function": {
                                "name": "us_president_in_year",
                                "arguments": json.dumps({"year": 2024}),
                            },
                        }
                    ],
                }
                finish_reason = "tool_calls"
            else:
                msg_obj = {
                    "role": "assistant",
                    "content": reply_text,
                }
                finish_reason = "stop"

            resp_body = {
                "id": req_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": msg_obj,
                        "finish_reason": finish_reason,
                        "metrics": metrics_obj,
                    }
                ],
                "usage": usage_obj,
                "metrics": metrics_obj,
            }
            server_end_ns = time.monotonic_ns()
            self._append_traces(
                http_rec={
                    "order": order,
                    "server_arrival_ns": server_arrival_ns,
                    "server_dispatch_ns": server_dispatch_ns,
                    "server_end_ns": server_end_ns,
                    "gated": False,
                    "gate_timeout": False,
                    "http_status": 200,
                    "streamed": False,
                    "request_id": req_id,
                    "usage": usage_obj,
                    "metrics": metrics_obj,
                    "first_stream_output_ns": None,
                },
                worker_step_before_ns=w_before,
                worker_step_at_ns=w_after,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
            return JSONResponse(status_code=200, content=resp_body)

        return app
