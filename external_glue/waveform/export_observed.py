"""Export the November 19 SWE, BFCL and tau logs into the waveform data format.

Only this adapter knows the original benchmark log layouts. All input logs must
use monotonic_ns from the same host and boot. The output has no absolute axis
values, client prompts, generated text or tool arguments.
"""

import argparse
import json
from pathlib import Path


DEFAULT_SOURCE = Path("/root/phr/outputs/m0-smoke")
DEFAULT_OUT = Path(__file__).with_name("observed-tasks.json")
CATEGORIES = {
    "model": "模型请求",
    "tool": "工具执行",
    "grade": "判分",
    "tokenize": "输入分词",
    "first_output": "客户端首个有效输出",
    "last_output": "客户端末个有效输出",
    "transport": "响应传输节点",
    "task_event": "任务节点",
    "setup": "环境准备",
    "queue": "任务排队",
    "turn": "对话轮次",
}


def jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def pick(record, *fields):
    return {key: record[key] for key in fields if record.get(key) is not None}


def instant(category, label, stamp, track, metadata=None):
    return {"type": "marker", "category": category, "label": label,
            "at": stamp["monotonic_ns"], "track": track, "metadata": metadata or {}}


def interval(category, label, start, end, track, metadata=None):
    return {"type": "span", "category": category, "label": label,
            "start": start["monotonic_ns"], "end": end["monotonic_ns"] if end else None,
            "track": track, "metadata": metadata or {}}


def begin(pending, key, event, events):
    if key in pending:
        raise ValueError(f"Ambiguous overlapping starts for {key}")
    pending[key] = event
    events.append(event)


def finish(pending, key, stamp, metadata):
    if key not in pending:
        raise ValueError(f"End without a matching start for {key}")
    span = pending.pop(key)
    span["end"] = stamp["monotonic_ns"]
    span["metadata"].update(metadata)


def swe_task(path):
    records = jsonl(path)
    task_ids = {r["task_id"] for r in records}
    if len(task_ids) != 1:
        raise ValueError("Expected one SWE task per event file")
    task_id = task_ids.pop()
    phases = {r["phase"]: r for r in records if r["kind"] == "task"}
    labels = {"setup_start": "环境准备开始", "setup_done": "环境就绪", "arrival": "任务到达",
              "start": "Agent 开始作答", "agent_end": "Agent 交付", "end": "任务结束"}
    events = [
        instant("task_event", labels.get(phase, phase), record, "任务节点",
                pick(record, "outcome", "resolved", "model_calls"))
        for phase, record in phases.items()
    ]
    events.append(interval("setup", "环境准备", phases["setup_start"], phases.get("setup_done"), "任务阶段"))
    if "arrival" in phases:
        events.append(interval("queue", "任务到达至 Agent 启动", phases["arrival"], phases.get("start"), "任务阶段"))
    pending = {}
    for row in records:
        kind, phase = row["kind"], row["phase"]
        if kind == "task":
            continue
        if kind == "grader":
            field, category, track, prefix = "label", "grade", "判分", "判分"
        elif kind == "tool":
            field, category, track, prefix = "event_id", "tool", "工具", "工具"
        elif kind == "tokenize":
            field, category, track, prefix = "call", "tokenize", "输入处理", "输入分词"
        elif kind == "model":
            field, category, track, prefix = "call", "model", "模型", "模型请求"
        else:
            raise ValueError(f"Unknown SWE event kind {kind}")
        key = (kind, row[field])
        label = f"{prefix} {row[field]}"
        metadata = pick(row, field, "request_id", "prompt_tokens", "max_tokens",
                        "outcome", "returncode", "resolved", "finish_reason", "output_bytes")
        metadata.update(pick(row.get("usage") or {}, "completion_tokens", "prompt_tokens", "total_tokens"))
        if phase == "start":
            begin(pending, key, interval(category, label, row, None, track, metadata), events)
        elif phase == "first_token":
            events.append(instant("first_output", f"调用 {row['call']} · 收到首 token",
                                  row["token_stamp"], "输出节点", metadata))
        elif phase == "end":
            finish(pending, key, row, metadata)
            if row.get("last_token"):
                events.append(instant("last_output", f"调用 {row['call']} · 收到末 token",
                                      row["last_token"], "输出节点", pick(row, "call", "request_id")))
        else:
            raise ValueError(f"Unknown SWE event phase {phase}")
    first = phases["setup_start"]
    return {"id": f"swe/{task_id}", "label": f"SWE · {task_id}", "start": first["monotonic_ns"],
            "end": phases.get("end", {}).get("monotonic_ns"), "events": events, "metadata": {
                "benchmark": "SWE", "task_id": task_id, "source": path.name,
                "scope": "环境准备开始至最终测评结束；输出节点取 token_stamp 和 last_token。",
                **pick(phases.get("end", {}), "outcome", "resolved")}}, first


def bfcl_task(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    task_id = summary["task_id"]
    events = []
    for field, label in [("started_at", "任务启动"), ("execution_started_at", "作答开始"),
                         ("execution_ended_at", "作答结束"), ("judge_started_at", "评分开始"),
                         ("judge_ended_at", "评分结束"), ("ended_at", "任务结束")]:
        if summary.get(field):
            events.append(instant("task_event", label, summary[field], "任务节点"))
    if summary.get("judge_started_at"):
        events.append(interval("grade", "官方判分", summary["judge_started_at"], summary.get("judge_ended_at"), "判分"))
    pending = {}
    for row in jsonl(directory / "turns.jsonl"):
        turn = row["turn"]
        if row["event"] == "start":
            span = interval("turn", f"对话轮次 {turn + 1}", row["at"], None, "轮次", {"turn_index": turn})
            begin(pending, turn, span, events)
        elif row["event"] == "end":
            finish(pending, turn, row["at"], {})
        else:
            raise ValueError(f"Unknown BFCL turn event {row['event']}")
    for number, row in enumerate(jsonl(directory / "requests.jsonl"), 1):
        identity = pick(row, "request_id", "response_id", "turn", "step")
        metadata = {**identity, **pick(row, "http_status", "finish_reason", "stream_done", "server_metrics")}
        metadata.update(pick(row.get("usage") or {}, "completion_tokens", "prompt_tokens", "total_tokens"))
        label = f"模型请求 {number} · 第 {row['turn'] + 1} 轮 / 第 {row['step'] + 1} 步"
        events.append(interval("model", label, row["started_at"], row.get("ended_at"), "模型", metadata))
        for field, category, node in [("headers_at", "transport", "收到响应头"),
                                      ("first_chunk_at", "transport", "收到首个流分块"),
                                      ("first_payload_at", "first_output", "收到首个有效输出")]:
            if row.get(field):
                events.append(instant(category, f"调用 {number} · {node}", row[field], "输出节点", identity))
    for row in jsonl(directory / "tools.jsonl"):
        metadata = pick(row, "tool_call_id", "parent_request_id", "status", "turn", "step")
        events.append(interval("tool", row["tool"], row["started_at"], row.get("ended_at"), "工具", metadata))
    first = summary["started_at"]
    return {"id": f"bfcl/{task_id}", "label": f"BFCL · {task_id}", "start": first["monotonic_ns"],
            "end": (summary.get("ended_at") or {}).get("monotonic_ns"), "events": events, "metadata": {
                "benchmark": "BFCL", "task_id": task_id, "source": directory.name,
                "scope": "此次运行整体起止。响应头、首个流分块和首个有效输出分别来自客户端时间戳。",
                **pick(summary, "model", "status", "bfcl_release")}}, first


def tau_task(path):
    rows = jsonl(path)
    first = next(row for row in rows if row["event"] == "task_run_start")
    argv = first["argv"]
    domain = argv[argv.index("--domain") + 1]
    task_id = argv[argv.index("--task-ids") + 1]
    events, pending = [], {}
    model_count, tool_count, end = 0, 0, None
    for row in rows:
        kind = row["event"]
        if kind == "task_run_start":
            events.append(instant("task_event", "任务进程启动", row, "任务节点"))
        elif kind == "task_run_end":
            end = row["monotonic_ns"]
            events.append(instant("task_event", "任务进程结束", row, "任务节点", pick(row, "exit_code")))
        elif kind == "model_request_start":
            model_count += 1
            req = str(row["request_seq"])  # Original clock-based ID can exceed JS's exact integer range.
            role = row["role"]
            role_label = {"agent": "Agent", "simulator_or_judge": "模拟用户 / 评审"}.get(role, role)
            label = f"模型请求 {model_count} · {role_label}"
            metadata = {"request_seq": req, **pick(row, "model", "role", "stream")}
            span = interval("model", label, row, None, "模型", metadata)
            begin(pending, ("model", req), span, events)
        elif kind == "model_request_end":
            metadata = pick(row, "http_status", "response_id")
            metadata.update(pick(row.get("usage") or {}, "completion_tokens", "prompt_tokens", "total_tokens"))
            if row.get("metrics"):
                metadata["server_metrics"] = row["metrics"]
            finish(pending, ("model", str(row["request_seq"])), row, metadata)
        elif kind == "tool_start":
            tool_count += 1
            metadata = {"invocation": tool_count, **pick(row, "tool_id", "requestor")}
            span = interval("tool", row["tool"], row, None, "工具", metadata)
            begin(pending, ("tool", row["tool_id"]), span, events)
        elif kind == "tool_end":
            # The final two invocations in this dataset reuse one tool_id.
            finish(pending, ("tool", row["tool_id"]), row, pick(row, "tool_error"))
        else:
            raise ValueError(f"Unknown tau event {kind}")
    return {"id": f"tau/{domain}/{task_id}", "label": f"τ 文本 · {domain} / {task_id}",
            "start": first["monotonic_ns"], "end": end, "events": events, "metadata": {
                "benchmark": "τ 文本", "domain": domain, "task_id": task_id, "source": path.name,
                "scope": "任务进程起止。非流式请求保留代理发送与收完时刻，以及原始服务端耗时。"}}, first


def make_dataset(swe, bfcl, tau):
    observations = [swe_task(swe), bfcl_task(bfcl), tau_task(tau)]
    anchor = min((first for _, first in observations), key=lambda row: row["monotonic_ns"])
    zero = anchor["monotonic_ns"]
    tasks = []
    for task, _ in observations:
        for entry in [task, *task["events"]]:
            for field in ("at", "start", "end"):
                value = entry.get(field)
                if value is not None:
                    entry[field] = value - zero
                    if entry[field] < 0:
                        raise ValueError(f"Event precedes the global task origin: {entry}")
        task["events"].sort(key=lambda e: e.get("at", e.get("start")))
        tasks.append(task)
    return {
        "schema_version": 1, "title": "Qwen 单卡实测 · SWE、BFCL 与 τ 文本",
        "description": "11 月 19 日三道任务的真实客户端和评测框架记录。时间轴以最早任务启动为零。"
                       "服务端返回的排队与生成耗时保存在各次请求的属性中。本次日志没有逐请求 GPU 阶段的设备时间戳。",
        "time_unit": "ns", "category_labels": CATEGORIES, "metadata": {
            "clock": "同一主机与系统启动周期的 monotonic_ns",
            "origin_monotonic_ns": str(zero), "origin_utc": anchor["utc"],
            "server_metrics": "以 _ms 结尾的字段单位是毫秒。tokens_per_second 的单位是 token/s。"
                              "这些原样报告的统计量没有绝对阶段起止。"},
        "tasks": tasks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swe", type=Path, default=DEFAULT_SOURCE / "swe/events.jsonl",
                        help="SWE event JSONL file")
    parser.add_argument("--bfcl", type=Path, default=DEFAULT_SOURCE / "bfcl/runs/official-multiturn-182-telemetry-recheck",
                        help="BFCL run directory with summary, requests, tools and turns")
    parser.add_argument("--tau", type=Path, default=DEFAULT_SOURCE / "tau/events-a1.jsonl",
                        help="tau task/proxy event JSONL file")
    parser.add_argument("--output", "-o", type=Path, default=DEFAULT_OUT,
                        help="destination waveform data JSON file")
    args = parser.parse_args()
    data = make_dataset(args.swe, args.bfcl, args.tau)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(data['tasks'])} tasks, {sum(len(t['events']) for t in data['tasks'])} events: {args.output}")


if __name__ == "__main__":
    main()
