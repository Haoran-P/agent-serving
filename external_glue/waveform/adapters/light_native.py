"""Optional non-invasive probes for BFCL's generation process and VIA/HotpotQA."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from time import monotonic_ns

from light_http import hooks_for

SMOKE = Path("/root/phr/outputs/m0-smoke")
BFCL = SMOKE / "bfcl/full-v4-qwen36"
VIA = SMOKE / "via-hotpotqa-smoke"


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


def install_bfcl_tool_probe(base_handler, tools):
    """Time the official simulator's per-call loop after successful model-output decoding."""
    from functools import wraps
    from inspect import signature
    import ast

    original = base_handler.execute_multi_turn_func_call
    call_signature = signature(original)

    @wraps(original)
    def dispatch(func_call_list, *args, **kwargs):
        if not func_call_list or call_signature.bind(
            func_call_list, *args, **kwargs
        ).arguments.get("is_evaL_run"):
            return original(func_call_list, *args, **kwargs)
        spans = []

        class MeasuredCalls(list):
            def __iter__(self):
                for statement in super().__iter__():
                    try:
                        node = ast.parse(statement, mode="eval").body.func
                        name = ast.unparse(node)
                    except (ValueError, SyntaxError, AttributeError):
                        name = "unparsed BFCL call"
                    span = dict(
                        name=name, role="agent", blocking=True, start_ns=monotonic_ns()
                    )
                    spans.append(span)
                    try:
                        yield statement
                    finally:
                        span["end_ns"] = monotonic_ns()

        try:
            results, instances = original(
                MeasuredCalls(func_call_list), *args, **kwargs
            )
        except Exception:
            for span in spans:
                span["status"] = "error"
            raise
        else:
            if len(spans) != len(results):
                raise RuntimeError("BFCL tool result/dispatch mismatch")
            for span, result in zip(spans, results):
                span["status"] = (
                    "error"
                    if str(result).startswith("Error during execution:")
                    else "ok"
                )
            return results, instances
        finally:
            tools.extend(spans)

    base_handler.execute_multi_turn_func_call = dispatch


def bfcl(options):
    from functools import wraps
    import httpx

    sys.path.insert(0, str(BFCL.parent / "official"))
    from bfcl_eval.model_handler import base_handler
    from bfcl_eval.utils import contain_multi_turn_interaction

    calls, tools = [], []
    hooks = hooks_for(calls, capture_tool_proposals=True)
    old_init = httpx.Client.__init__

    @wraps(old_init)
    def init(client, *args, **kwargs):
        configured = kwargs.get("event_hooks") or {}
        kwargs["event_hooks"] = {
            k: [*configured.get(k, []), fn[0]] for k, fn in hooks.items()
        }
        old_init(client, *args, **kwargs)

    httpx.Client.__init__ = init
    install_bfcl_tool_probe(base_handler, tools)
    sys.path.insert(0, str(BFCL))
    adapter = import_file("bfcl_measured_adapter", BFCL / "adapter.py")
    sys.argv = [
        "adapter.py",
        "generate",
        "--run-root",
        str(options.out),
        "--id-file",
        str(options.out / "input-id.json"),
        "--endpoint",
        options.endpoint,
        "--threads",
        "1",
    ]
    try:
        adapter.main()
    finally:
        write(
            options.out / "adapter-http-tools.json",
            dict(
                requests=calls,
                tools=tools,
                tool_execution_mode=(
                    "interactive_official_simulator"
                    if contain_multi_turn_interaction(options.task)
                    else "single_turn_prediction_only"
                ),
            ),
        )


def hotpot(options):
    import httpx
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    original = import_file("hotpot_protocol", VIA / "hotpotqa_react.py")
    original.configure_wikipedia()
    dataset = json.loads(
        (original.VIA_ROOT / "dataset/hotpot_dev_fullwiki_v1.json").read_text()
    )
    task = next(t for t in dataset if t["_id"] == options.task)
    calls, tools = [], []

    class Timing(BaseCallbackHandler):
        def __init__(self):
            self.active = {}

        def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
            span = dict(
                name=serialized["name"],
                role="agent",
                blocking=True,
                start_ns=monotonic_ns(),
            )
            self.active[run_id] = span
            tools.append(span)

        def on_tool_end(self, output, *, run_id, **kwargs):
            self.active.pop(run_id).update(
                end_ns=monotonic_ns(),
                status="error" if getattr(output, "status", None) == "error" else "ok",
            )

        def on_tool_error(self, error, *, run_id, **kwargs):
            self.active.pop(run_id).update(
                end_ns=monotonic_ns(), status="error", error=type(error).__name__
            )

    with httpx.Client(
        event_hooks=hooks_for(calls), timeout=90, trust_env=False
    ) as client:
        model = ChatOpenAI(
            model="Qwen3.6-35B-A3B",
            base_url=options.endpoint,
            api_key="local-not-required",
            http_client=client,
            stream_usage=True,
            stop="\nObservation:",
            temperature=0.0,
            max_tokens=768,
            timeout=90,
            max_retries=0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        explorer = original.DocstoreExplorer()
        equipment = [
            original.WikipediaTool(wikipedia=explorer),
            original.LookupTool(docstore=explorer),
            original.FinishTool(),
        ]
        native_events = []
        graph = original.create_react_agent(
            original.TimedQwen(model, native_events), equipment
        )
        inputs = {
            "messages": [
                SystemMessage(content=original.get_system_prompt(fewshots=5)),
                HumanMessage(content=task["question"]),
            ]
        }
        start = monotonic_ns()
        result = {
            "task_id": task["_id"],
            "question": task["question"],
            "type": task["type"],
            "retriever": "VIA WikipediaAPIWrapper live en.wikipedia.org",
            "agent_start_ns": start,
        }
        try:
            msg = graph.invoke(
                inputs, config={"recursion_limit": 30, "callbacks": [Timing()]}
            )["messages"][-1]
            result["agent_end_ns"] = monotonic_ns()
            if not (getattr(msg, "artifact", None) or {}).get("done"):
                raise RuntimeError("VIA agent did not complete its finish action")
            answer = msg.content.split("Answer: ")[-1]
            grade_start = monotonic_ns()
            correct, _ = original.evaluate_hotpotqa(answer, task["answer"])
            result.update(
                status="graded",
                native_score=float(correct),
                prediction=answer,
                reference=task["answer"],
                grade_start_ns=grade_start,
                grade_end_ns=monotonic_ns(),
            )
        except Exception as exc:
            result.setdefault("agent_end_ns", monotonic_ns())
            result.update(
                status="error", native_score=None, error=f"{type(exc).__name__}: {exc}"
            )
        finally:
            write(options.out / "native.json", result)
            write(
                options.out / "adapter-http-tools.json",
                dict(requests=calls, tools=tools),
            )
            write(options.out / "native-model-events.json", native_events)
    if result["status"] != "graded":
        raise RuntimeError(result["error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("bfcl", "hotpotqa"))
    parser.add_argument("out", type=Path)
    parser.add_argument("task")
    parser.add_argument("endpoint")
    a = parser.parse_args()
    (bfcl if a.family == "bfcl" else hotpot)(a)
