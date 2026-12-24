"""Read process lanes from the event-based Chrome Trace JSON format."""

import gzip
import json
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from pathlib import Path


def _ns(value, field):
    # Chrome's ts/dur are always microseconds, regardless of displayTimeUnit.
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise ValueError(f"{field} must be a numeric Chrome Trace timestamp")
    decimal = Decimal(value)
    if not decimal.is_finite():
        raise ValueError(f"{field} must be finite")
    with localcontext() as context:
        context.prec = max(context.prec, len(decimal.as_tuple().digits) + 3)
        return int((decimal * 1000).to_integral_value(rounding=ROUND_HALF_EVEN))


def _args(event):
    """Retain optional event details without unbounded absolute clock readouts."""
    args = event.get("args", {})
    if not isinstance(args, dict):
        raise ValueError("Chrome Trace args must be an object")
    # Decimal is needed for timing precision. JSON-compatible metadata is sufficient.
    return json.loads(json.dumps(
        {k: v for k, v in args.items() if k not in ("utc", "end_utc")},
        default=str,
    ))


def load_chrome_trace(path):
    """Convert complete/begin/end/instant events to the renderer's public schema."""
    path = Path(path)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        raw = json.load(stream, parse_float=Decimal)
    rows = raw.get("traceEvents") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        raise ValueError("Chrome Trace JSON must contain an array of events")
    processes, threads = {}, {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each Chrome Trace event must be an object")
        if row.get("ph") == "M":
            args = _args(row)
            name = args.get("name")
            if row.get("name") == "process_name" and name:
                processes[row.get("pid")] = str(name)
            elif row.get("name") == "thread_name" and name:
                threads[(row.get("pid"), row.get("tid"))] = str(name)

    by_process = defaultdict(list)
    pending = defaultdict(list)
    skipped = Counter()
    for index, row in enumerate(rows):
        phase = row.get("ph")
        if phase == "M":
            continue
        if phase not in ("X", "B", "E", "i", "I", "R"):
            skipped[str(phase)] += 1
            continue
        pid, tid = row.get("pid", 0), row.get("tid", 0)
        if not all(isinstance(v, (int, str)) and not isinstance(v, bool) for v in (pid, tid)):
            raise ValueError(f"Chrome event {index}: pid and tid must be integers or strings")
        key = (pid, tid)
        when = _ns(row.get("ts"), f"event {index} ts")
        if phase == "E":
            if not pending[key]:
                raise ValueError(f"Chrome event {index}: end without matching begin on {key}")
            span = pending[key].pop()
            if when < span["start"]:
                raise ValueError(f"Chrome event {index}: end precedes begin on {key}")
            span["end"] = when
            span["metadata"].update(_args(row))
            continue
        event = {
            "category": str(row.get("cat") or "event"),
            "label": str(row.get("name") or "event"),
            "track": threads.get(key, f"tid {tid}"),
            "metadata": _args(row),
        }
        if phase == "X":
            duration = _ns(row.get("dur"), f"event {index} dur")
            if duration < 0:
                raise ValueError(f"Chrome event {index}: negative duration")
            event.update(type="span", start=when, end=when + duration)
        elif phase == "B":
            event.update(type="span", start=when, end=None)
            pending[key].append(event)
        else:
            event.update(type="marker", at=when)
        by_process[pid].append(event)

    tasks = []
    for pid, events in by_process.items():
        starts = [e["at"] if e["type"] == "marker" else e["start"] for e in events]
        ends = [e["at"] if e["type"] == "marker" else e["end"] for e in events]
        tasks.append({
            "id": f"{type(pid).__name__}:{pid}",
            "label": processes.get(pid, f"pid {pid}"),
            "start": min(starts),
            "end": None if None in ends else max(ends),
            "events": events,
        })
    if not tasks:
        raise ValueError("Chrome Trace contains no supported timing events (X, B/E, i/I/R)")
    details = raw.get("metadata", {}) if isinstance(raw, dict) else {}
    scope = details.get("scope") if isinstance(details, dict) else None
    description = "每行对应一个进程标识，外框取自该行可定位的事件。"
    if isinstance(scope, str) and scope.strip():
        description += " " + scope.strip()
    return {
        "schema_version": 1, "title": path.name, "time_unit": "ns",
        "description": description,
        "metadata": {"ignored_chrome_event_phases": dict(skipped)},
        "tasks": tasks,
    }
