#!/usr/bin/env python3
"""Render a task timeline from an independent JSON or CSV trace (Python 3.8+)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile


UNIT_NS = {"ns": 1, "us": 1_000, "ms": 1_000_000, "s": 1_000_000_000}
MAX_SAFE_INTEGER = (1 << 53) - 1
PLACEHOLDER = "__WAVEFORM_DATA__"
CSV_COLUMNS = {"type", "task_id", "label", "category", "start", "end", "at", "track", "metadata"}


def strict_json(source: str):
    def reject_constant(token):
        raise ValueError(f"invalid JSON number: {token}")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(source, parse_constant=reject_constant, object_pairs_hook=unique_object)


def read_csv(path: Path, unit: str) -> dict:
    """Assemble task rows and event rows by ID. Event rows may come first."""
    tasks = {}
    event_rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        headers = rows.fieldnames or []
        if len(set(headers)) != len(headers) or not {"type", "task_id", "label"} <= set(headers):
            raise ValueError("CSV header needs unique columns including type,task_id,label")
        unknown = set(headers) - CSV_COLUMNS
        if unknown:
            raise ValueError(f"unknown CSV columns: {', '.join(sorted(unknown))}")

        for row in rows:
            location = f"CSV line {rows.line_num}"
            if None in row:
                raise ValueError(f"{location}: too many columns")
            row = {key: (value or "").strip() for key, value in row.items()}
            kind, task_id = row["type"], row["task_id"]
            if not task_id:
                raise ValueError(f"{location}: missing task_id")
            if kind not in {"task", "span", "marker"}:
                raise ValueError(f"{location}: type must be task, span or marker")

            forbidden = {"marker": ("start", "end"), "span": ("at",), "task": ("at", "category", "track")}
            for key in forbidden[kind]:
                if row.get(key):
                    raise ValueError(f"{location}: '{key}' does not apply to '{kind}'")
            item = {"label": row["label"]}
            if row.get("metadata"):
                try:
                    item["metadata"] = strict_json(row["metadata"])
                except ValueError as exc:
                    raise ValueError(f"{location} metadata: {exc}") from exc
            if kind == "marker":
                item["at"] = row.get("at", "")
            else:
                item["start"] = row.get("start", "")
                item["end"] = row.get("end") or None
            if kind == "task":
                if task_id in tasks:
                    raise ValueError(f"{location}: duplicate task_id {task_id!r}")
                tasks[task_id] = dict(item, id=task_id, events=[])
            else:
                item.update(type=kind, category=row.get("category", ""))
                if row.get("track"):
                    item["track"] = row["track"]
                event_rows.setdefault(task_id, []).append(item)
    for task_id, events in event_rows.items():
        if task_id not in tasks:
            raise ValueError(f"CSV events refer to missing task {task_id!r}")
        tasks[task_id]["events"] = events
    return {"schema_version": 1, "title": path.stem, "time_unit": unit, "tasks": list(tasks.values())}


def check_object(value, location, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be an object")
    missing = set(required) - value.keys()
    if missing:
        raise ValueError(f"{location}: missing {', '.join(sorted(missing))}")
    unknown = value.keys() - (set(required) | set(optional))
    if unknown:
        raise ValueError(f"{location}: unknown fields {', '.join(sorted(unknown))}; use metadata for custom fields")
    if "metadata" in value and not isinstance(value["metadata"], dict):
        raise ValueError(f"{location}.metadata must be an object")


def string_field(obj, key, location):
    value = obj[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}.{key} must be a nonempty string")
    return value


def timestamp(value, location):
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value):
        return int(value)
    raise ValueError(f"{location} must be an integer timestamp or decimal integer string")


def read_metrics(raw):
    if not isinstance(raw, list):
        raise ValueError("metrics must be an array")
    metrics = []
    seen_ids = set()
    for index, series in enumerate(raw):
        where = f"metrics[{index}]"
        check_object(series, where, ("id", "label", "unit", "samples"),
                     ("interval_ns", "source", "description"))
        for key in ("id", "label", "unit", "source", "description"):
            if key in series:
                string_field(series, key, where)
        if series["id"] in seen_ids:
            raise ValueError(f"{where}: duplicate metric ID")
        seen_ids.add(series["id"])
        if "interval_ns" in series and not (
            type(series["interval_ns"]) is int and 0 < series["interval_ns"] <= MAX_SAFE_INTEGER
        ):
            raise ValueError(f"{where}.interval_ns must be a positive exact nanosecond interval")
        if not isinstance(series["samples"], list):
            raise ValueError(f"{where}.samples must be an array")
        samples = []
        for j, sample in enumerate(series["samples"]):
            point = f"{where}.samples[{j}]"
            check_object(sample, point, ("at", "value"))
            at = timestamp(sample["at"], f"{point}.at")
            if samples and at <= samples[-1]["at"]:
                raise ValueError(f"{point}.at must increase strictly")
            value = sample["value"]
            if value is not None and (type(value) not in (int, float) or
                                      (type(value) is int and abs(value) > MAX_SAFE_INTEGER) or
                                      not math.isfinite(value)):
                raise ValueError(f"{point}.value must be a finite number or null")
            samples.append({"at": at, "value": value})
        metrics.append(dict(series, samples=samples))
    return metrics


def normalize_trace(raw) -> dict:
    """Validate incoming data, subtract the shared origin with integer precision, return relative ns."""
    check_object(raw, "trace", ("schema_version", "title", "time_unit", "tasks"),
                 ("description", "category_labels", "metadata", "metrics", "observation_start"))
    if type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    string_field(raw, "title", "trace")
    unit = string_field(raw, "time_unit", "trace")
    if unit not in UNIT_NS:
        raise ValueError("time_unit must be ns, us, ms or s")
    if "description" in raw and not isinstance(raw["description"], str):
        raise ValueError("description must be a string")
    labels = raw.get("category_labels", {})
    if not isinstance(labels, dict) or not all(k.strip() and isinstance(v, str) and v.strip()
                                              for k, v in labels.items()):
        raise ValueError("category_labels must map nonempty names to nonempty strings")
    if not isinstance(raw["tasks"], list) or not raw["tasks"]:
        raise ValueError("tasks must be a nonempty array")

    observation_start = timestamp(raw["observation_start"], "observation_start") if "observation_start" in raw else None
    result = dict(raw, time_unit="ns", tasks=[])
    seen_ids = set()
    for index, task in enumerate(raw["tasks"]):
        location = f"tasks[{index}]"
        check_object(task, location, ("id", "label", "start", "end", "events"), ("metadata",))
        task_id = string_field(task, "id", location)
        if task_id in seen_ids:
            raise ValueError(f"{location}: duplicate task ID {task_id!r}")
        seen_ids.add(task_id)
        string_field(task, "label", location)
        start = timestamp(task["start"], f"{location}.start")
        end = None if task["end"] is None else timestamp(task["end"], f"{location}.end")
        if end is not None and end < start:
            raise ValueError(f"{location}.end precedes start")
        if not isinstance(task["events"], list):
            raise ValueError(f"{location}.events must be an array")
        target = dict(task, start=start, end=end, events=[])
        for number, event in enumerate(task["events"]):
            where = f"{location}.events[{number}]"
            kind = event.get("type") if isinstance(event, dict) else None
            if kind not in ("marker", "span"):
                raise ValueError(f"{where}.type must be marker or span")
            times = ("at",) if kind == "marker" else ("start", "end")
            check_object(event, where, ("type", "label", "category", *times), ("track", "metadata"))
            for key in ("label", "category", "track"):
                if key in event:
                    string_field(event, key, where)
            converted = dict(event)
            for key in times:
                if key == "end" and event[key] is None:
                    continue
                value = timestamp(event[key], f"{where}.{key}")
                lower = observation_start if kind == "marker" and observation_start is not None else start
                if value < lower or (end is not None and value > end):
                    raise ValueError(f"{where}.{key} is outside its task bounds")
                converted[key] = value
            if kind == "span" and converted["end"] is not None and converted["end"] < converted["start"]:
                raise ValueError(f"{where}.end precedes start")
            target["events"].append(converted)
        result["tasks"].append(target)

    origin = min(task["start"] for task in result["tasks"])
    metrics = read_metrics(raw.get("metrics", []))
    for series in metrics:
        if series["samples"]:
            origin = min(origin, series["samples"][0]["at"])
    if observation_start is not None:
        if observation_start > origin:
            raise ValueError("task or metric precedes observation_start")
        origin = observation_start
        result["observation_start"] = 0
    factor = UNIT_NS[unit]
    def relative(value):
        ns = (value - origin) * factor
        if ns > MAX_SAFE_INTEGER:
            raise ValueError("relative duration exceeds the browser's exact nanosecond range (about 104 days)")
        return ns
    for task in result["tasks"]:
        for item in [task, *task["events"]]:
            for key in ("start", "end", "at"):
                if item.get(key) is None:
                    continue
                item[key] = relative(item[key])
    if "metrics" in raw:
        for series in metrics:
            for sample in series["samples"]:
                sample["at"] = relative(sample["at"])
        result["metrics"] = metrics
    return result


def render_html(trace: dict, template: str) -> str:
    if template.count(PLACEHOLDER) != 1:
        raise ValueError(f"template must contain exactly one {PLACEHOLDER} placeholder")
    payload = json.dumps(trace, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # A JSON script element is still parsed as HTML raw text until its closing tag.
    escapes = {"<": r"\u003c", ">": r"\u003e", "&": r"\u0026", "\u2028": r"\u2028", "\u2029": r"\u2029"}
    payload = payload.translate(str.maketrans(escapes))
    return template.replace(PLACEHOLDER, payload)


def write_output(output: Path, contents: str):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=output.parent,
                                     prefix=".waveform-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(contents)
            stream.close()
            os.replace(temporary, output)
        finally:
            if temporary.exists():
                temporary.unlink()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="version 1 trace JSON, Chrome trace .json[.gz], or task-event CSV")
    parser.add_argument("-o", "--output", type=Path, help="self-contained HTML (default: INPUT with .html extension)")
    parser.add_argument("--unit", choices=tuple(UNIT_NS), help="CSV timestamps' unit (default: ns)")
    parser.add_argument("--title", help="override the trace title")
    args = parser.parse_args(argv)
    template_path = Path(__file__).resolve().with_name("viewer.html")
    output = args.output or args.input.with_suffix(".html")
    try:
        if output.resolve() in {args.input.resolve(), template_path}:
            raise ValueError("output must differ from the input and viewer.html template")
        extension = args.input.suffix.lower()
        if extension == ".csv":
            raw = read_csv(args.input, args.unit or "ns")
        elif extension == ".json" or args.input.name.lower().endswith(".json.gz"):
            if args.unit:
                raise ValueError("--unit applies to CSV input; set time_unit in the JSON")
            is_chrome = extension == ".gz"
            if not is_chrome:
                raw = strict_json(args.input.read_text(encoding="utf-8-sig"))
                is_chrome = isinstance(raw, list) or (isinstance(raw, dict) and "traceEvents" in raw)
                if is_chrome:
                    del raw
            if is_chrome:
                from chrome_trace import load_chrome_trace
                raw = load_chrome_trace(args.input)
        else:
            raise ValueError("input filename must end with .json, .json.gz or .csv")
        if args.title is not None and isinstance(raw, dict):
            raw["title"] = args.title
        trace = normalize_trace(raw)
        if trace.get("metadata", {}).get("service_metrics_version") == 1:
            from service_view import template
            viewer = template()
        else:
            viewer = template_path.read_text(encoding="utf-8")
        contents = render_html(trace, viewer)
        write_output(output, contents)
    except (OSError, ValueError, csv.Error, RecursionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{output} ({len(trace['tasks'])} tasks, {sum(len(t['events']) for t in trace['tasks'])} events)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
