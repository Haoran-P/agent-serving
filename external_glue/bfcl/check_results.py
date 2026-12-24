"""Reconcile pinned official BFCL results with dataset IDs and score files."""

import argparse
import json
import os
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parent
MODEL_ID = "Qwen3.6-35B-A3B-FC"


def records(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def result_files(root, directory, suffix):
    prefix = "BFCL_v4_"
    ending = f"_{suffix}.json"
    return {
        p.name.removeprefix(prefix).removesuffix(ending): p
        for p in (root / directory / MODEL_ID).rglob(f"{prefix}*{ending}")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN)
    parser.add_argument("--include-web", action="store_true")
    parser.add_argument("--generated-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(RUN.parent / "official"))
    root = args.run_root.resolve()
    os.environ["BFCL_PROJECT_ROOT"] = str(root)
    from bfcl_eval.constants.category_mapping import (
        ALL_SCORING_CATEGORIES,
        MEMORY_CATEGORY,
        WEB_SEARCH_CATEGORY,
    )
    from bfcl_eval.utils import load_dataset_entry

    categories = [
        category for category in ALL_SCORING_CATEGORIES
        if args.include_web or category not in WEB_SEARCH_CATEGORY
    ]
    response_files = result_files(root, "result", "result")
    scores = result_files(root, "score", "score")
    generated = []
    prerequisites = []
    issues = []

    def verify_result(category, ids):
        rows = list(records(response_files[category])) if category in response_files else []
        found = {row["id"] for row in rows}
        errors = [
            row["id"] for row in rows
            if row.get("traceback")
            or str(row.get("result", "")).startswith("Error during inference:")
        ]
        return {
            "category": category,
            "expected": len(ids),
            "recorded": len(rows),
            "missing_ids": sorted(ids - found),
            "unexpected_ids": sorted(found - ids),
            "duplicate_records": len(rows) - len(found),
            "generation_error_ids": errors,
        }

    for category in categories:
        without_prerequisites = {
            row["id"] for row in load_dataset_entry(
                category, include_prereq=False, include_language_specific_hint=False
            )
        }
        row = verify_result(category, without_prerequisites)
        generated.append(row)
        if category in MEMORY_CATEGORY:
            pre_ids = {
                row["id"] for row in load_dataset_entry(category, include_language_specific_hint=False)
            } - without_prerequisites
            prerequisites.append(verify_result(f"{category}_prereq", pre_ids))
        if args.generated_only:
            continue
        if category not in scores:
            issues.append(f"Missing score file for {category}")
            continue
        report = records(scores[category])
        header = next(report)
        failed_ids = [item["id"] for item in report if item.get("valid") is False]
        row.update(
            scored=header["total_count"], passed=header["correct_count"],
            pass_rate=header["accuracy"], failures_recorded=len(failed_ids),
        )
        if row["scored"] != len(without_prerequisites):
            issues.append(f"Unexpected score count for {category}")
        if len(set(failed_ids)) != row["scored"] - row["passed"]:
            issues.append(f"Unexpected failed ID count for {category}")

    scored = sum(row.get("scored", 0) for row in generated)
    passed = sum(row.get("passed", 0) for row in generated)
    complete = all(
        not row["missing_ids"]
        and not row["unexpected_ids"]
        and not row["duplicate_records"]
        and not row["generation_error_ids"]
        for row in generated + prerequisites
    )
    summary = {
        "model": MODEL_ID,
        "expected_scoring_cases": sum(row["expected"] for row in generated),
        "recorded_scoring_cases": sum(row["recorded"] for row in generated),
        "expected_prerequisites": sum(row["expected"] for row in prerequisites),
        "recorded_prerequisites": sum(row["recorded"] for row in prerequisites),
        "scored_cases": scored,
        "passed_cases": passed,
        "pass_rate": passed / scored if scored else None,
        "unrun_categories": [c for c in ALL_SCORING_CATEGORIES if c not in categories],
        "prerequisites": prerequisites,
        "categories": generated,
        "issues": issues,
        "complete_for_requested_categories": complete and not issues,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    raise SystemExit(0 if summary["complete_for_requested_categories"] else 1)


if __name__ == "__main__":
    main()
