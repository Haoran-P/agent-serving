"""Prepare independently runnable BFCL V4 cases for the shared natural-arrival launcher."""

import argparse
import sys
from pathlib import Path

from light_benchmarks import preflight, write


DEFAULT_TASKS = (
    "multi_turn_base_108",
    "multi_turn_miss_param_149",
    "irrelevance_135",
    "simple_python_306",
    "multiple_2",
    "parallel_127",
    "parallel_multiple_88",
    "multi_turn_miss_func_147",
)


def prepare(root, task_ids, endpoint):
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Each BFCL case must have a unique official ID")
    root.mkdir(parents=True, exist_ok=True)
    adapter = Path(__file__).with_name("light_benchmarks.py").resolve()
    roster = {tid: preflight("bfcl", tid) for tid in task_ids}
    tasks = []
    for tid in task_ids:
        relative = Path("cases") / tid
        args = [sys.executable, str(adapter), "run", "bfcl", "--run-root",
                str(root / relative), "--task-id", tid, "--endpoint", endpoint + "/v1"]
        tasks.append(dict(key=tid, benchmark="bfcl", task_id=tid, args=args,
                          result=str(relative / "bfcl-result.json")))
    write(root / "bfcl-preflight.json", roster)
    write(root / "manifest.json", dict(title=f"Qwen · {len(tasks)} 道 BFCL 自然并发",
                                       model="Qwen3.6-35B-A3B", endpoint=endpoint,
                                       initial_gate=0, tasks=tasks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18120")
    opts = parser.parse_args()
    prepare(opts.run_dir.resolve(), opts.tasks, opts.endpoint.rstrip("/"))
