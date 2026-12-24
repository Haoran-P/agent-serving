"""ASGI timing for vLLM chat requests. Persist identifiers and counters only."""
import asyncio
import json
import os
import time
from pathlib import Path


class ChatTiming:
    def __init__(self, app):
        self.app = app
        self.path = Path(os.environ["AGENT_HTTP_TRACE"])
        self.participants = int(os.environ.get("AGENT_INITIAL_REQUESTS", "0"))
        self.timeout = float(os.environ.get("AGENT_INITIAL_GATE_TIMEOUT_S", "60"))
        self.ready = asyncio.Event() if self.participants else None
        self.arrivals = 0
        self.gate_timeout = False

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
        record = dict(order=order, server_arrival_ns=start,
                      gated=gated, gate_timeout=gated and self.gate_timeout,
                      request_id=None, usage=None, metrics=None, first_stream_output_ns=None)
        body = bytearray()
        streamed = False
        def inspect(fragment):
            try:
                value = json.loads(fragment)
            except (ValueError, UnicodeDecodeError):
                return
            if not isinstance(value, dict):
                return
            for key, target in (("id","request_id"), ("usage","usage"), ("metrics","metrics")):
                if value.get(key) is not None:
                    record[target] = value[key]
            if streamed and record["first_stream_output_ns"] is None:
                for choice in value.get("choices", []):
                    delta = choice.get("delta") or {}
                    if any(delta.get(key) for key in ("content","reasoning","reasoning_content","tool_calls")):
                        record["first_stream_output_ns"] = now()
                        break

        async def observe(message):
            nonlocal streamed
            if message["type"] == "http.response.start":
                record["http_status"] = message["status"]
                streamed = any(k.lower() == b"content-type" and b"text/event-stream" in v
                               for k, v in message.get("headers", ()))
                record["streamed"] = streamed
            elif message["type"] == "http.response.body":
                body.extend(message.get("body", b""))
                if streamed:
                    while (i := body.find(b"\n")) >= 0:
                        line = bytes(body[:i]).strip()
                        del body[:i+1]
                        if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                            inspect(line[5:])
                elif not message.get("more_body"):
                    inspect(body)
                    body.clear()
            await send(message)

        try:
            record["server_dispatch_ns"] = now()
            await self.app(scope, receive, observe)
        finally:
            record["server_end_ns"] = now()
            with self.path.open("a", encoding="utf-8") as stream:
                print(json.dumps(record, separators=(",", ":")), file=stream)
