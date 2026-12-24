"""Export monotonic agent traces from the native SAB, SWE and TAC runners."""
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def span(label, category, start, end):
    if end < start:
        raise ValueError(f"Reversed {category} span for {label}")
    return dict(label=label, category=category, start_ns=start, end_ns=end)


def request(role, turn, rid, start, end, usage, metrics):
    return dict(role=role, turn=turn, request_id=rid, start_ns=start, end_ns=end,
                input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                server_metrics=metrics or {})


def tool(name, turn, start, end, status, **kwargs):
    return dict(role="agent", name=name, turn=turn, start_ns=start, end_ns=end,
                status=status, blocking=True, **kwargs)


def swe(root, task):
    case = root/"swe"/task
    history = rows(case/"events.jsonl")
    result = read(case/"result.json")
    per_task_exit = case / "native-exit.json"
    outer = (read(per_task_exit) if per_task_exit.is_file()
             else next(row for row in read(root/"swe-exits.json") if row["task_id"] == task))
    edges = {e["phase"]: e["monotonic_ns"] for e in history if e["kind"] == "task"}
    agent_start, agent_end = edges["start"], edges["agent_end"]
    pending, first, requests, tools = {}, {}, [], []
    events = [span("原生环境准备", "setup", edges["setup_start"], edges["setup_done"])]
    for e in history:
        kind, phase, t = e["kind"], e["phase"], e["monotonic_ns"]
        if kind == "task":
            continue
        key = (kind, e.get("call", e.get("event_id", e.get("label"))))
        if phase == "start":
            pending[key] = e
        elif kind == "model" and phase == "first_token":
            first[key] = (e.get("token_stamp") or {}).get("monotonic_ns", t)
        elif phase == "end":
            begin = pending.pop(key)["monotonic_ns"]
            if kind == "model":
                req = request("agent", e["call"], e.get("request_id"), begin, t,
                              e.get("usage") or {}, e.get("server_metrics"))
                req["status"] = e.get("outcome")
                if key in first:
                    req["first_token_ns"] = first[key]
                requests.append(req)
            elif kind == "tool" and agent_start <= begin <= t <= agent_end:
                status = "ok" if e.get("outcome") == "completed" and e.get("returncode") == 0 else "error"
                tools.append(tool("bash", len(requests), begin, t, status,
                                  event_id=e["event_id"], returncode=e.get("returncode")))
            elif kind in ("grader", "tokenize"):
                events.append(span(e.get("label", "输入分词"), "grade" if kind == "grader" else kind, begin, t))
    if len(requests) != result["model_calls"]:
        raise ValueError("SWE request count differs from the native trace")
    return dict(start_ns=outer["start_ns"], end_ns=outer["end_ns"],
                agent_start_ns=agent_start, agent_end_ns=agent_end,
                requests=requests, tools=tools, events=events, status=result["status"],
                native_score=int(result["resolved"]) if result["status"] == "graded" else None, max_score=1,
                raw_paths=[str(case/"events.jsonl"), str(case/"result.json"), str(case/"model.jsonl")],
                tool_scope="Agent bash calls between task.start and task.agent_end.")


def agent_spans(history, default_tool):
    requests, tools, events = [], [], []
    for e in history:
        kind, m = e["category"], e.get("metadata", {})
        start, end = e["start"], e["end"]
        turn = m.get("turn", m.get("attempt"))
        if kind == "model":
            item = request(m.get("role", "agent"), turn, m.get("request_id"), start, end, m, m.get("server_metrics"))
            item["status"] = m.get("status", "error" if m.get("error") else "completed")
            requests.append(item)
        elif kind == "tool":
            status = "error" if m.get("returncode") not in (0, None) or m.get("result_status") == "error" or m.get("error") else "ok"
            entry = tool(m.get("tool", default_tool), turn, start, end, status, returncode=m.get("returncode"))
            if not m.get("timing_observed", True):
                entry.update(timing_observed=False, blocking=False, dispatched=False)
            tools.append(entry)
        elif kind != "agent":
            events.append(span(e["label"], kind, start, end))
    return requests, tools, events


def sab(root, task):
    case = root/"sab-one"
    native = case/"jobs"/task/"task.json"
    end_events = case/"sab"/task/"tasks"/task/"events.jsonl"
    trace = read(native)
    meta = trace["metadata"]
    outer = read(case/"exits.json")[task]
    agent_end = next(e["monotonic_ns"] for e in rows(end_events) if e["event"] == "self_debug_end")
    requests, tools, events = agent_spans(trace["events"], "execute_candidate_python")
    return dict(start_ns=outer["start_ns"], end_ns=outer["end_ns"],
                agent_start_ns=trace["start"], agent_end_ns=agent_end,
                status=meta["status"], native_score=meta["score"], max_score=1,
                selected_attempt=meta.get("selected_attempt"), requests=requests, tools=tools, events=events,
                excluded_agent_intervals=[e for e in events if e["category"] == "grade"],
                raw_paths=[str(native), str(end_events), str(case/"full-results.json")],
                tool_scope="Execution of generated Python candidates. The deterministic candidate grader is tracked separately.")


def tac_case(case, task, outer=None):
    """Normalize any captured ownCloud/extended-worker case, irrespective of task or service."""
    case = Path(case)
    trace = read(case/"task.json")
    report = read(case/"report.json")
    if trace["metadata"]["task_id"] != str(task):
        raise ValueError("TAC task ID differs from the native result")
    start, end = trace["start"], trace["end"]
    if outer:
        start, end = outer["start_ns"], outer["end_ns"]
    req, tools, events = agent_spans(trace["events"], None)
    trajectory = case/"trajectory.jsonl"
    responses = {e["turn"]: e["response"] for e in rows(trajectory) if e["event"] == "model_end"} if trajectory.exists() else {}
    for q in req:
        raw = responses.get(q["turn"])
        if raw is None and q["status"] == "error":
            continue
        if raw is None or raw["id"] != q["request_id"]:
            raise ValueError("TAC request ID differs between model wrapper and trajectory")
        q["server_metrics"] = raw.get("server_metrics") or {}
    agents = [e for e in trace["events"] if e["category"] == "agent"]
    if len(agents) != 1 and (req or tools or report["status"] == "scored"):
        raise ValueError("Missing native TAC model_run boundary probe")
    agent = agents[0] if agents else {"start": None, "end": None}
    meta = trace["metadata"]
    if report.get("tool_calls", 0) != len(tools):
        raise ValueError("TAC tool count differs from the native report")
    return dict(start_ns=start, end_ns=end, agent_start_ns=agent["start"], agent_end_ns=agent["end"],
                status=meta["status"], native_score=meta["score"], max_score=1, raw_score=meta.get("raw_score"),
                requests=req, tools=tools, events=events,
                raw_paths=[str(case/name) for name in ("report.json", "event-spans.jsonl", "trajectory.jsonl")],
                tool_scope="All native agent invoke calls. Official scoring and workspace preparation have separate spans.")


def tac(root, task):
    outer = root/"tac-result.json"
    return tac_case(root/"tac"/"job", task, read(outer) if outer.exists() else None)


def record(root, family, task):
    normalizer = {"swe": swe, "sab": sab, "tac": tac}[family]
    result = normalizer(Path(root), str(task))
    result.update(benchmark=family, task_id=str(task), clock="CLOCK_MONOTONIC", time_unit="ns")
    return result
