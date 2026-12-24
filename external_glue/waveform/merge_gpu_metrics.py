"""Join a monotonic GPU sampler JSONL to a task trace from the same host and GPU."""
import argparse
import json
from pathlib import Path

from render_waveform import normalize_trace, read_metrics, strict_json, timestamp, write_output


def join(task_trace, records, device):
    if task_trace.get("time_unit") != "ns":
        raise ValueError("This sampler adapter expects relative task times in ns")
    origin = timestamp(task_trace.get("metadata", {}).get("origin_monotonic_ns"), "origin_monotonic_ns")
    first = (timestamp(task_trace["observation_start"], "observation_start") if "observation_start" in task_trace
             else min(timestamp(t["start"], "task.start") for t in task_trace["tasks"]))
    ends = [timestamp(t["end"], "task.end") for t in task_trace["tasks"] if t["end"] is not None]
    for task in task_trace["tasks"]:
        for event in task["events"]:
            ends.extend(timestamp(event[k], k) for k in ("start", "end", "at") if event.get(k) is not None)
    last = max(ends + [timestamp(t["start"], "task.start") for t in task_trace["tasks"]])
    header = next(records, {})
    if header.get("type") != "header":
        raise ValueError("GPU JSONL must start with a header")
    for key in ("hostname", "boot_id", "gpu_uuid"):
        if not device.get(key) or device[key] != header.get(key):
            raise ValueError(f"Run and sampler disagree on {key}")
        recorded = task_trace.get("metadata", {}).get(key)
        if recorded is not None and recorded != device[key]:
            raise ValueError(f"Task trace and run manifest disagree on {key}")
    fields = ("id", "label", "unit", "description", "source", "interval_ns")
    series = []
    for definition in header["metrics"]:
        metric = {key: definition[key] for key in fields if key in definition}
        metric.setdefault("interval_ns", header["interval_ns"])
        series.append(dict(metric, samples=[]))
    read_metrics(series)
    previous = None
    coverage = {"before": 0, "inside": 0, "after": 0}
    for row in records:
        if row.get("type") != "sample":
            continue
        at = timestamp(row["monotonic_ns"], "sample.monotonic_ns") - origin
        if previous is not None and at <= previous:
            raise ValueError("GPU sampler clock did not increase")
        previous = at
        if at < first:
            coverage["before"] += 1
        elif at > last:
            coverage["after"] += 1
        else:
            coverage["inside"] += 1
            values = row["values"]
            for metric in series:
                metric["samples"].append({"at": at, "value": values.get(metric["id"])})
    if not coverage["inside"] or not any(
        sample["value"] is not None for metric in series for sample in metric["samples"]
    ):
        raise ValueError("No measured GPU values in the task observation window")
    output = dict(task_trace)
    output["metrics"] = list(output.get("metrics", [])) + series
    output["metadata"] = dict(task_trace.get("metadata", {}), gpu_capture={
        **{key: header[key] for key in ("hostname", "boot_id", "gpu_uuid", "gpu_name",
                                        "driver_version", "interval_ns", "clock", "source_window")
           if key in header},
        "sample_counts": coverage,
    })
    normalize_trace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--device", type=Path, required=True,
                        help="JSON run manifest containing hostname, boot_id and gpu_uuid")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {p.resolve() for p in (args.tasks, args.samples, args.device)}:
        parser.error("output must differ from all inputs")
    try:
        with args.samples.open(encoding="utf-8") as stream:
            output = join(strict_json(args.tasks.read_text(encoding="utf-8")),
                          (strict_json(line) for line in stream if line.strip()),
                          strict_json(args.device.read_text(encoding="utf-8")))
        write_output(args.output, json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f"{args.output}: {output['metadata']['gpu_capture']['sample_counts']}")


if __name__ == "__main__":
    main()
