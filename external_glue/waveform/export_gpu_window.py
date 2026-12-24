"""Extract two measured vLLM batch ranges and an optional correlated kernel.

Input is a PyTorch Chrome trace (.json or .json.gz). The first mixed
prefill/decode batch and the first later decode-only batch must have matching
host and GPU range annotations. Rows in the exported trace represent a host
thread or a GPU stream. A range covers a whole batch on that track.
"""

import argparse
import gzip
import json
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path


DEFAULT_INPUT = Path("/root/phr/thunderagent-env/runs/bottleneck-diagnosis/traces/"
                     "dp0_pp0_tp0_dcp0_ep0_rank0.1790593007952709145.pt.trace.json.gz")
DEFAULT_OUTPUT = Path(__file__).with_name("gpu-window.trace.json")
BATCH_NAME = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")


def read_trace(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        return json.load(stream, parse_float=Decimal)


def contains(outer, inner):
    return outer["ts"] <= inner["ts"] and inner["ts"] + inner["dur"] <= outer["ts"] + outer["dur"]


def choose_batches(records):
    grouped = defaultdict(list)
    hosts = []
    for event in records:
        match = BATCH_NAME.fullmatch(event.get("name", ""))
        if not match:
            continue
        external_id = event.get("args", {}).get("External id")
        if external_id is None:
            continue
        key = (external_id, event["name"])
        if event.get("cat") == "gpu_user_annotation":
            grouped[key].append(event)
        elif event.get("cat") == "user_annotation":
            hosts.append((event, key, tuple(map(int, match.groups()))))
    batches = []
    for host, key, counts in sorted(hosts, key=lambda item: item[0]["ts"]):
        device_ranges = grouped.get(key)
        if not device_ranges:
            continue
        prefill, _, decode, _ = counts
        is_wanted = prefill > 0 and decode > 0 if not batches else prefill == 0 and decode > 0
        if is_wanted:
            batches.append((host, sorted(device_ranges, key=lambda e: e["ts"]), counts))
            if len(batches) == 2:
                return batches
    raise ValueError("No mixed batch followed by a decode-only batch with matching host/device annotations")


def correlated_launch(records, host, device_ranges):
    launches = defaultdict(list)
    for event in records:
        if (event.get("cat") in ("cuda_driver", "cuda_runtime") and
                "Launch" in event.get("name", "") and
                (event["pid"], event["tid"]) == (host["pid"], host["tid"]) and contains(host, event)):
            correlation = event.get("args", {}).get("correlation")
            if correlation is not None:
                launches[correlation].append(event)
    candidates = [e for e in records if e.get("cat") == "kernel" and
                  any((d["pid"], d["tid"]) == (e["pid"], e["tid"]) and contains(d, e) for d in device_ranges)]
    for kernel in sorted(candidates, key=lambda e: e["ts"]):
        matches = launches.get(kernel.get("args", {}).get("correlation"), [])
        if len(matches) == 1 and matches[0]["ts"] <= kernel["ts"]:
            return matches[0], kernel
    return None


def json_time(value):
    """Keep exact decimal microseconds from the source after origin subtraction."""
    number = float(value)
    if Decimal(str(number)) != value:
        raise ValueError(f"Timestamp cannot be exported losslessly as a JSON number: {value}")
    return number


def extract(source, filename):
    records = [e for e in source["traceEvents"] if e.get("ph") == "X" and e.get("dur", 0) > 0]
    batches = choose_batches(records)
    first_host, first_ranges, _ = batches[0]
    pair = correlated_launch(records, first_host, first_ranges)
    origin = min(e["ts"] for host, devices, _ in batches for e in [host, *devices])
    rows, output = {}, []

    def display_track(event, on_gpu):
        # One display process per logical row makes separate GPU streams visible
        # in both Chrome Trace importers and viewers using process-level lanes.
        key = (on_gpu, event["pid"], event["tid"])
        if key not in rows:
            pid = len(rows) + 1
            label = f"GPU {event['pid']} · stream {event['tid']}" if on_gpu else f"CPU · worker {event['tid']}"
            rows[key] = pid
            for kind in ("process_name", "thread_name"):
                output.append({"ph": "M", "pid": pid, "tid": event["tid"], "name": kind,
                               "args": {"name": label}})
        return {"pid": rows[key], "tid": event["tid"]}

    def write_span(event, track, category, name, args):
        start = event["ts"] - origin
        detail = {**args, "原始事件": event["name"], "原始进程": event["pid"], "原始线程或轨道": event["tid"]}
        output.append({"ph": "X", **track, "cat": category, "name": name,
                       "ts": json_time(start), "dur": json_time(event["dur"]), "args": detail})

    for host, device_ranges, counts in batches:
        prefill, prompt_tokens, decode, decode_tokens = counts
        stage = "混合 prefill / decode 批次" if prefill else "纯 decode 批次"
        detail = {"External id": host["args"]["External id"], "prefill 序列数": prefill,
                  "prefill token 数": prompt_tokens, "decode 序列数": decode, "decode token 数": decode_tokens}
        write_span(host, display_track(host, False), "CPU 批次标注", stage, detail)
        for device in device_ranges:
            track = display_track(device, True)
            write_span(device, track, "GPU 批次标注", stage, detail)
            for edge, when in [("开始", device["ts"]), ("结束", device["ts"] + device["dur"])]:
                output.append({"ph": "i", "s": "t", **track, "cat": "GPU 标注边界",
                               "name": f"{stage}标注{edge}", "ts": json_time(when - origin),
                               "args": {"External id": detail["External id"], "stream": device["tid"],
                                        "来源": "gpu_user_annotation 实测区间边界"}})
    if pair:
        launch, kernel = pair
        correlation = kernel["args"]["correlation"]
        write_span(launch, display_track(launch, False), "CPU 发起 CUDA 调用",
                   f"提交 {launch['name']}", {"correlation": correlation})
        write_span(kernel, display_track(kernel, True), "GPU kernel 执行",
                   f"执行 {kernel['name']}", {"correlation": correlation, "stream": kernel["tid"]})

    return {"traceEvents": output, "displayTimeUnit": "ms", "metadata": {
        "source_file": filename, "trace_id": source.get("trace_id"), "origin_trace_us": str(origin),
        "timestamp_unit": "microseconds", "scope": "原始 CPU/GPU 批次标注，GPU 每个 stream 独立显示。"
        "混合标注可同时包括 prefill 和 decode。关联键适用于本次追踪。"
        "此日志未保存每个序列的请求 ID。"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="PyTorch trace (.json or .json.gz)")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT, help="Chrome Trace Event JSON file")
    args = parser.parse_args()
    result = extract(read_trace(args.input), args.input.name)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
