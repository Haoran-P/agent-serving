"""Run a prepared TAC worker with monotonic probes around its native agent, LLM, tool and grade calls."""
import argparse
from contextlib import ExitStack, contextmanager
from functools import wraps
import importlib
import json
from pathlib import Path
import sys
from time import monotonic_ns
from unittest.mock import patch


@contextmanager
def instrument(worker, emit):
    """Instrument one synchronous TAC worker in its normal one-task process."""
    extended = hasattr(worker, "run_model")
    agent_field = "run_model" if extended else "model_run"
    grade_field = "official_grade" if extended else "score"
    tool_class = worker.Tools if extended else worker.DataTools
    turn = 0
    tool_observed = False

    def install(stack, target, field, category, describe, capture=None):
        original = getattr(target, field)

        @wraps(original)
        def measured(*args, **kwargs):
            label, fields = describe(args, kwargs)
            start = monotonic_ns()
            try:
                response = original(*args, **kwargs)
            except Exception as error:
                fields["error"] = type(error).__name__
                raise
            else:
                if capture is not None:
                    capture(response, fields)
                return response
            finally:
                emit(dict(type="span", category=category, label=label, start=start,
                          end=monotonic_ns(), metadata=fields))

        stack.enter_context(patch.object(target, field, measured))

    def next_turn(args, kwargs):
        nonlocal turn
        turn += 1
        return f"Qwen · 第 {turn} 轮", {"turn": turn, "role": "agent"}

    def capture_model(response, fields):
        usage = response.get("usage") or {}
        fields.update(request_id=response.get("id"), prompt_tokens=usage.get("prompt_tokens"),
                      completion_tokens=usage.get("completion_tokens"),
                      server_metrics=response.get("server_metrics") or {})

    def invoke(args, kwargs):
        nonlocal tool_observed
        tool_observed = True
        name = args[1] if len(args) > 1 else kwargs["name"]
        return name, {"turn": turn, "tool": name}

    def capture_tool(response, fields):
        if isinstance(response, dict) and response.get("error"):
            fields["result_status"] = "error"

    def grade(args, kwargs):
        return ("官方评分" if turn else "初态评分", {"stage": "final" if turn else "baseline"})

    old_record = worker.record

    @wraps(old_record)
    def record(*args, **kwargs):
        nonlocal tool_observed
        event = args[1] if len(args) > 1 else kwargs.get("event")
        if event == "tool_call":
            # Native arguments can fail JSON parsing before the tool dispatcher is entered.
            if not tool_observed:
                t = monotonic_ns()
                name = kwargs.get("name", "tool_call")
                emit(dict(type="marker", category="tool", label=name, start=t, end=t,
                          metadata=dict(turn=turn, tool=name, result_status="error",
                                        timing_observed=False, dispatched=False)))
            tool_observed = False
        return old_record(*args, **kwargs)

    with ExitStack() as stack:
        install(stack, worker, agent_field, "agent", lambda *_: ("agent execution", {}))
        install(stack, worker, "model_call", "model", next_turn, capture_model)
        install(stack, tool_class, "invoke", "tool", invoke, capture_tool)
        install(stack, worker, grade_field, "grade", grade)
        stack.enter_context(patch.object(worker, "record", record))
        yield


def run(worker, task, out):
    if any((out/name).exists() for name in ("task.json", "event-spans.jsonl", "report.json", "trajectory.jsonl")):
        raise FileExistsError(f"TAC result directory has an existing attempt: {out}")
    out.mkdir(parents=True, exist_ok=True)
    events = []
    start = monotonic_ns()
    with (out/"event-spans.jsonl").open("x") as stream:
        def emit(event):
            events.append(event)
            print(json.dumps(event, ensure_ascii=False), file=stream, flush=True)
        with instrument(worker, emit):
            rc = worker.main(task, out)
    end = monotonic_ns()
    report = json.loads((out/"report.json").read_text())
    score = (report.get("official_score") or {}).get("final_score")
    graded = report["status"] == "scored" and score and score.get("total", 0) > 0
    meta = dict(benchmark="tac", task_id=task, role="agent", model=worker.MODEL,
                turn_limit=worker.TURN_LIMIT, timeout_s=worker.TASK_TIMEOUT,
                status="graded" if graded else ("ungraded" if report["status"] == "skipped_limit" else "error"),
                raw_score=score, score=score["result"]/score["total"] if graded else None,
                passed=score["result"] == score["total"] if graded else None,
                service=report.get("declared_services"), finish_reason=report.get("finish_reason"),
                reason=report.get("reason"), stage=report.get("stage"))
    trace = dict(id="tac/"+task, label="TAC · "+task, start=start, end=end, metadata=meta, events=events)
    temporary = out/"task.partial.json"
    temporary.write_text(json.dumps(trace, ensure_ascii=False, indent=2)+"\n")
    temporary.replace(out/"task.json")
    return rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["tac"])
    parser.add_argument("task")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--worker-dir", type=Path, required=True)
    parser.add_argument("--worker", choices=["local_worker", "run_extended_task"], required=True)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    worker_dir = args.worker_dir.resolve()
    sys.path[:0] = [str(worker_dir)] + json.loads((worker_dir/"worker-python-paths.json").read_text())
    if args.port is not None:
        import runtime
        runtime.MODEL_PORT = args.port
    worker = importlib.import_module(args.worker)
    return run(worker, args.task, args.outdir.resolve())


if __name__ == "__main__":
    sys.exit(main())
