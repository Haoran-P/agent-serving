"""Persist timing events without changing official BFCL orchestration or scoring."""

import argparse
import json
import threading
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from inspect import signature
from pathlib import Path


class EventLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.active_case = ContextVar("bfcl_active_case", default=None)

    def write(self, event):
        line = json.dumps(event, separators=(",", ":")) + "\n"
        with self.lock, self.path.open("a", encoding="utf-8") as file:
            file.write(line)

    @contextmanager
    def span(self, kind, phase, **fields):
        fields = {
            "run_id": self.run_id,
            "span_id": uuid.uuid4().hex,
            "kind": kind,
            "phase": phase,
            **fields,
        }
        start = time.monotonic_ns()
        self.write({**fields, "event": "start", "utc": utc_now(), "monotonic_ns": start})
        end_fields = {"status": "ok"}
        try:
            yield end_fields
        except BaseException as error:
            end_fields.update(status="error", error_type=type(error).__name__)
            raise
        finally:
            end = time.monotonic_ns()
            self.write({
                **fields,
                **end_fields,
                "event": "end",
                "utc": utc_now(),
                "monotonic_ns": end,
                "elapsed_ms": (end - start) / 1e6,
            })


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def fields_from_response(response):
    usage = getattr(response, "usage", None)
    metrics = getattr(response, "metrics", None)
    choices = getattr(response, "choices", None)
    return {
        "response_id": getattr(response, "id", None),
        "server_request_id": getattr(response, "_request_id", None),
        "returned_model": getattr(response, "model", None),
        "usage": usage.model_dump() if usage is not None else None,
        "server_metrics": (
            metrics.model_dump() if hasattr(metrics, "model_dump") else metrics
        ),
        "finish_reason": choices[0].finish_reason if choices else None,
    }


def install(run_root, handler_class):
    from bfcl_eval.eval_checker import eval_runner
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_checker
    from bfcl_eval.model_handler import base_handler
    from bfcl_eval.utils import extract_test_category_from_id

    log = EventLog(Path(run_root) / "telemetry.jsonl")
    raw_inference = handler_class.inference
    raw_request = handler_class.generate_with_backoff

    @wraps(raw_inference)
    def inference(self, test_entry, *args, **kwargs):
        case_id = test_entry["id"]
        fields = {
            "case_id": case_id,
            "category": extract_test_category_from_id(case_id),
            "model": self.model_name,
        }
        scope = log.active_case.set({**fields, "request_index": 0})
        try:
            with log.span("case", "generation", **fields) as end:
                result, metadata = raw_inference(self, test_entry, *args, **kwargs)
                end["request_count"] = log.active_case.get()["request_index"]
                return result, metadata
        finally:
            log.active_case.reset(scope)

    @wraps(raw_request)
    def request(self, **kwargs):
        case = log.active_case.get()
        if case is not None:
            case["request_index"] += 1
        request_id = f"bfcl-{uuid.uuid4().hex}"
        kwargs["extra_headers"] = {**(kwargs.get("extra_headers") or {}), "X-Request-Id": request_id}
        with log.span(
            "request", "generation", **(case or {}), request_id=request_id,
            message_count=len(kwargs.get("messages") or ()), tool_count=len(kwargs.get("tools") or ()),
        ) as end:
            response, latency = raw_request(self, **kwargs)
            end.update(fields_from_response(response), handler_latency_s=latency)
            return response, latency

    raw_tools = base_handler.execute_multi_turn_func_call
    tool_signature = signature(raw_tools)

    @wraps(raw_tools)
    def execute_tools(*args, **kwargs):
        bound = tool_signature.bind(*args, **kwargs).arguments
        case_id = bound["test_entry_id"]
        calls = bound["func_call_list"]
        phase = "scoring" if bound.get("is_evaL_run") else "generation"
        case = log.active_case.get() or {}
        with log.span(
            "tool_batch" if calls else "tool_setup", phase,
            case_id=case_id, category=extract_test_category_from_id(case_id),
            request_index=case.get("request_index"), call_count=len(calls),
            tool_classes=bound["involved_classes"],
        ) as end:
            responses, instances = raw_tools(*args, **kwargs)
            end["result_count"] = len(responses)
            end["tool_error_count"] = sum(
                response.startswith("Error during execution:") for response in responses
            )
            return responses, instances

    def score_span(function, kind, single_case):
        score_signature = signature(function)

        @wraps(function)
        def score(*args, **kwargs):
            bound = score_signature.bind(*args, **kwargs).arguments
            fields = {"category": bound["test_category"], "model": bound["model_name"]}
            if single_case:
                fields["case_id"] = bound["prompt_entry"]["id"]
            else:
                fields["result_count"] = len(bound["model_result"])
            with log.span(kind, "scoring", **fields) as end:
                result = function(*args, **kwargs)
                if single_case:
                    end["valid"] = result["valid"]
                return result

        return score

    handler_class.inference = inference
    handler_class.generate_with_backoff = request
    base_handler.execute_multi_turn_func_call = execute_tools
    multi_turn_checker.execute_multi_turn_func_call = execute_tools
    eval_runner.evaluate_task = score_span(eval_runner.evaluate_task, "score_category", False)
    for name in ("agentic", "multi_turn", "relevance", "ast"):
        attribute = f"_evaluate_single_{name}_entry"
        setattr(eval_runner, attribute, score_span(getattr(eval_runner, attribute), "score_case", True))


def audit(path, require_tool=False, require_scoring=False, allow_open=False):
    pending = {}
    counts = Counter()
    returned_models = Counter()
    generated_cases = set()
    scored_cases = set()
    request_cases = set()
    errors = []
    for index, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        event = json.loads(line)
        kind = event["kind"]
        span_id = event["span_id"]
        category = event["category"]
        case_id = event.get("case_id")
        if datetime.fromisoformat(event["utc"]).utcoffset() is None:
            errors.append(f"Line {index} has no UTC offset")
        if event["event"] == "start":
            if span_id in pending:
                errors.append(f"Line {index} repeats a span start")
            pending[span_id] = event
            continue
        start = pending.pop(span_id, None)
        if start is None or event["event"] != "end":
            errors.append(f"Line {index} has no matching start")
            continue
        match_fields = ("run_id", "kind", "phase", "category", "case_id", "request_id")
        expected_ms = (event["monotonic_ns"] - start["monotonic_ns"]) / 1e6
        if (
            expected_ms < 0 or event["elapsed_ms"] != expected_ms
            or any(event.get(k) != start.get(k) for k in match_fields)
        ):
            errors.append(f"Line {index} has inconsistent span metadata or elapsed time")
        counts[kind] += 1
        if event["status"] == "error":
            counts[f"{kind}_error"] += 1
        if kind == "case":
            generated_cases.add((category, case_id))
        elif kind == "score_case":
            scored_cases.add((category, case_id))
            counts["score_case_valid"] += event.get("valid") is True
        elif kind == "tool_batch":
            counts[f"tool_batches_{event['phase']}"] += 1
        elif kind == "request":
            request_cases.add((category, case_id))
            counts["requests_with_usage"] += event.get("usage") is not None
            counts["requests_with_response_id"] += bool(event.get("response_id"))
            metrics = event.get("server_metrics") or {}
            counts["requests_with_server_ttft"] += metrics.get("time_to_first_token_ms") is not None
            counts["requests_with_server_queue_time"] += metrics.get("queue_time_ms") is not None
            if event.get("returned_model"):
                returned_models[event["returned_model"]] += 1

    if not allow_open and pending:
        errors.append(f"{len(pending)} spans remain open")
    if not counts["case"] or not counts["request"]:
        errors.append("Generation case and request spans are required")
    if counts["requests_with_usage"] != counts["request"] - counts["request_error"]:
        errors.append("Token usage is missing from successful model requests")
    if not allow_open and not request_cases <= generated_cases:
        errors.append("At least one model request has no completed generation case")
    if require_tool and not counts["tool_batches_generation"]:
        errors.append("At least one generation tool batch is required")
    if require_scoring and (not counts["score_category"] or not counts["score_case"]):
        errors.append("Scoring category and case spans are required")
    if require_scoring and not scored_cases <= generated_cases:
        errors.append("At least one scored case has no completed generation span")
    return {
        "event_log": str(path), "paired_spans": dict(counts),
        "generated_unique_cases": len(generated_cases), "scored_unique_cases": len(scored_cases),
        "open_spans": len(pending), "returned_models": dict(returned_models),
        "valid": not errors, "errors": errors,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit BFCL timing spans and coverage")
    parser.add_argument("event_log", type=Path)
    parser.add_argument("--require-tool", action="store_true")
    parser.add_argument("--require-scoring", action="store_true")
    parser.add_argument("--allow-open", action="store_true")
    args = parser.parse_args()
    report = audit(args.event_log, args.require_tool, args.require_scoring, args.allow_open)
    print(json.dumps(report, indent=2))
    raise SystemExit(not report["valid"])
