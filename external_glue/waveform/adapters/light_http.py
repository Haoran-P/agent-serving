"""Capture real sync HTTPX OpenAI calls without changing body, retry or streaming policy."""

import json
from time import monotonic_ns


def hooks_for(rows, role="agent", *, capture_tool_proposals=False):
    import httpx

    def start(request):
        if request.url.path.rstrip("/").endswith("/chat/completions"):
            request.extensions["metrics_started_ns"] = monotonic_ns()

    def observe(response):
        begin = response.request.extensions.get("metrics_started_ns")
        if begin is None:
            return
        row = {"start_ns": begin, "role": role, "http_status": response.status_code}
        rows.append(row)

        def extract(obj, at):
            if obj.get("id"):
                row["request_id"] = obj["id"]
            usage = obj.get("usage")
            if usage:
                row.update(
                    input_tokens=usage["prompt_tokens"],
                    output_tokens=usage["completion_tokens"],
                )
            choices = obj.get("choices") or []
            choice = choices[0] if choices else {}
            # BFCL's native FC handler consumes the first choice of a nonstream response.
            # A missing/failed response gets no observation. A real response with
            # natural-language content and no structured calls gets an empty list.
            if capture_tool_proposals and isinstance(choice.get("message"), dict):
                row["structured_tool_proposals"] = [
                    {
                        "id": item.get("id"),
                        "name": (item.get("function") or {}).get("name"),
                    }
                    for item in (choice["message"].get("tool_calls") or [])
                ]
            metrics = obj.get("metrics") or choice.get("metrics")
            if metrics:
                row["server_metrics"] = metrics
            delta = choice.get("delta") or {}
            if any(
                delta.get(k)
                for k in ("content", "reasoning", "reasoning_content", "tool_calls")
            ):
                row.setdefault("first_token_ns", at)

        # At this event hook the response body has not been consumed.
        underlying = response.stream
        streaming = "event-stream" in response.headers.get("content-type", "")

        class ObservedStream(httpx.SyncByteStream):
            def __iter__(self):
                buf = b""
                try:
                    for block in underlying:
                        buf += block
                        if streaming:
                            while b"\n" in buf:
                                line, buf = buf.split(b"\n", 1)
                                if (
                                    line.startswith(b"data:")
                                    and line[5:].strip() != b"[DONE]"
                                ):
                                    extract(json.loads(line[5:]), monotonic_ns())
                        yield block
                    if not streaming and response.is_success:
                        extract(json.loads(buf), monotonic_ns())
                finally:
                    row["end_ns"] = monotonic_ns()

            def close(self):
                underlying.close()

        response.stream = ObservedStream()

    return {"request": [start], "response": [observe]}
