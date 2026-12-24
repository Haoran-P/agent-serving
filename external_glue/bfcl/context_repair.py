"""Recover official BFCL context-limit failures while preserving both source runs."""

import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory


MODEL = "Qwen3.6-35B-A3B"
REGISTRY = MODEL + "-FC"
ERROR_PREFIX = "Error during inference: Error code: 400 - "
CONTEXT_LIMIT = re.compile(r"\bmaximum (?:context|model) length\b", re.I)
EXPECTED_NON_WEB_AND_PREREQ = 5017


def jsonl(path, growing=False):
    with path.open() as stream:
        for line in stream:
            if growing and not line.endswith("\n"):
                break
            if line.strip():
                yield json.loads(line)


def write_json(path, data):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    pending.replace(path)


def fingerprint(row):
    encoded = json.dumps(row, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def context_400(row):
    value = row.get("result")
    if not isinstance(value, str) or not value.startswith(ERROR_PREFIX):
        return None
    try:
        error = ast.literal_eval(value.removeprefix(ERROR_PREFIX))["error"]
    except (ValueError, SyntaxError, KeyError, TypeError):
        return None
    message = error.get("message") if isinstance(error, dict) else None
    if (
        isinstance(message, str)
        and CONTEXT_LIMIT.search(message)
        and error.get("code") == 400
        and error.get("param") in {"input_tokens", "max_tokens", "max_completion_tokens"}
    ):
        return message
    return None


def result_inventory(root, growing=False):
    model_results = root / "result" / REGISTRY
    if not model_results.is_dir():
        raise ValueError(f"No results for {REGISTRY} under {root}")
    inventory = {}
    for path in sorted(model_results.rglob("BFCL_v4_*_result.json")):
        category = path.name.removeprefix("BFCL_v4_").removesuffix("_result.json")
        for row in jsonl(path, growing=growing):
            case = row["id"]
            if case in inventory:
                raise ValueError(f"Duplicate result ID {case}")
            inventory[case] = (path.relative_to(root), category, row)
    return inventory


def extract_failures(inventory):
    repairable = {}
    memory = []
    for case, (path, category, row) in inventory.items():
        if message := context_400(row):
            if category.startswith("memory_"):
                memory.append(case)
            else:
                repairable[case] = {
                    "category": category,
                    "path": str(path),
                    "original_sha256": fingerprint(row),
                    "error": message,
                }
    return repairable, memory


def prepare(main_root, repair_root):
    source = result_inventory(main_root, growing=True)
    cases, memory = extract_failures(source)
    repair_root.mkdir(parents=True, exist_ok=True)
    ids = defaultdict(list)
    for case, evidence in cases.items():
        ids[evidence["category"]].append(case)
    write_json(repair_root / "ids.json", dict(ids))
    write_json(repair_root / "manifest.json", {
        "model": MODEL,
        "main_root": str(main_root),
        "source_rows_seen": len(source),
        "cases": cases,
        "stateful_memory_not_selected": memory,
    })
    print(json.dumps({"selected": len(cases), "memory_context_errors": memory}))


def read_generation_events(root, selected=None):
    return [
        event for event in jsonl(root / "telemetry.jsonl")
        if event["phase"] == "generation"
        and (selected is None or event.get("case_id") in selected)
    ]


def flat(tokens):
    return [token for row in tokens for token in (row if isinstance(row, list) else [row])]


def accepted_replay(row, events):
    ends = [event for event in events if event["event"] == "end"]
    cases = [event for event in ends if event["kind"] == "case"]
    if not cases:
        return []
    attempt = max(cases, key=lambda event: event["monotonic_ns"])
    if attempt["status"] != "ok" or attempt["model"] != MODEL:
        return []
    scope = [event for event in events if event["run_id"] == attempt["run_id"]]
    requests = sorted(
        (event for event in ends
         if event["kind"] == "request" and event["run_id"] == attempt["run_id"]),
        key=lambda event: event["request_index"],
    )
    if (
        not requests
        or len(requests) != attempt.get("request_count")
        or any(event["status"] != "ok" or event.get("returned_model") != MODEL
               or not event.get("response_id") or event.get("usage") is None
               for event in requests)
    ):
        return []
    starts = {event["span_id"]: event for event in scope if event["event"] == "start"}
    if any(event["span_id"] not in starts or
           event["monotonic_ns"] < starts[event["span_id"]]["monotonic_ns"]
           for event in [attempt, *requests]):
        return []
    for raw_field, usage_key in (
        ("input_token_count", "prompt_tokens"), ("output_token_count", "completion_tokens")
    ):
        if flat(row.get(raw_field, [])) != [event["usage"][usage_key] for event in requests]:
            return []
    return scope


def write_rows(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def merge(main_root, repair_root, output_root):
    if any(output_root.is_relative_to(root / "result") for root in (main_root, repair_root)):
        raise ValueError("Do not place combined results inside a source result tree.")
    if output_root.exists():
        raise FileExistsError(output_root)
    main = result_inventory(main_root)
    if len(main) != EXPECTED_NON_WEB_AND_PREREQ:
        raise ValueError(f"Wait for the full non-Web run. Found {len(main)} of "
                         f"{EXPECTED_NON_WEB_AND_PREREQ} source rows.")
    cases, memory = extract_failures(main)
    manifest = json.loads((repair_root / "manifest.json").read_text())
    if manifest["main_root"] != str(main_root) or manifest["cases"] != cases:
        raise ValueError("Re-plan against the completed source before merging.")
    replay = result_inventory(repair_root)
    if replay.keys() - cases.keys():
        raise ValueError(f"Repair has unplanned IDs: {sorted(replay.keys() - cases.keys())}")
    replay_traces = defaultdict(list)
    for event in read_generation_events(repair_root, cases):
        replay_traces[event["case_id"]].append(event)
    replacements = {}
    accepted_events = []
    for case, (path, _, row) in replay.items():
        if str(path) != cases[case]["path"]:
            raise ValueError(f"Wrong result category for {case}")
        result = row.get("result")
        if not isinstance(result, (str, list)) or (
            isinstance(result, str) and result.startswith("Error during inference:")
        ):
            continue
        if trace := accepted_replay(row, replay_traces[case]):
            replacements[case] = row
            accepted_events.extend(trace)
    if not replacements:
        raise ValueError("No replay result has a successful matching request trace.")

    changes = defaultdict(dict)
    for case, row in replacements.items():
        changes[cases[case]["path"]][case] = row
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".context-merge-", dir=output_root.parent) as tmp:
        staging = Path(tmp) / "combined"
        shutil.copytree(main_root / "result", staging / "result")
        for path, rows in changes.items():
            target = staging / path
            write_rows(target, [
                rows.get(row["id"], row) for row in jsonl(target)
            ])
        combined = result_inventory(staging)
        if combined.keys() != main.keys():
            raise ValueError("Combined result IDs differ from the source.")
        with (staging / "telemetry.jsonl").open("w") as stream:
            for event in jsonl(main_root / "telemetry.jsonl"):
                if event["phase"] == "generation" and event.get("case_id") not in replacements:
                    stream.write(json.dumps(event) + "\n")
            for event in accepted_events:
                stream.write(json.dumps(event) + "\n")
        write_json(staging / "context-repair-report.json", {
            "model": MODEL,
            "main_root": str(main_root),
            "repair_root": str(repair_root),
            "all_result_rows": len(combined),
            "shared_source_ids": len(main) - len(replacements),
            "replacements": {
                case: {**cases[case], "replay_sha256": fingerprint(row)}
                for case, row in replacements.items()
            },
            "unrepaired_ids": sorted(cases.keys() - replacements.keys()),
            "stateful_memory_not_selected": memory,
        })
        staging.rename(output_root)
    print(json.dumps({
        "output_root": str(output_root),
        "replaced": len(replacements),
        "unrepaired": len(cases) - len(replacements),
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "merge"])
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--repair-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    source = args.run_root.resolve()
    repair = args.repair_root.resolve()
    if source == repair:
        parser.error("Source and replay must use separate run roots.")
    if args.command == "plan":
        prepare(source, repair)
    elif args.output_root is None:
        parser.error("--output-root is required for merge.")
    else:
        merge(source, repair, args.output_root.resolve())


if __name__ == "__main__":
    main()
