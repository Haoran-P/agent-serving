"""Run independent TAC jobs against their configured native service snapshots."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from heavy_probes import tac_case


HERE = Path(__file__).resolve()
CASES = {
    "ds-find-meeting-spreadsheet": ("primary", "owncloud", "local_worker"),
    "pm-create-channel-message": ("primary", "rocket", "run_extended_task"),
    "admin-remove-pages-pdf": ("extra", "owncloud", "local_worker"),
    "pm-create-channel-message-medium": ("extra", "rocket", "run_extended_task"),
}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)

def task_fixtures(root):
    config = root / "tac/fixtures.json"
    if config.is_file():
        return read(config)
    return {task: dict(group=group, service=service, worker=worker)
            for task, (group, service, worker) in CASES.items()}


def manifest(root):
    tasks = []
    for task in task_fixtures(root):
        tasks.append(dict(key=task, task_id=task, benchmark="tac",
                          args=[sys.executable, str(HERE), "run", str(root), "--task", task],
                          result=str(Path("tac/jobs") / task / "metrics-result.json")))
    if (root / "run-start.json").exists():
        raise FileExistsError("Cannot replace the manifest of a started run")
    write(root / "manifest.json", dict(title=f"Qwen · {len(tasks)} 道 TAC 自然并发", model="Qwen3.6-35B-A3B",
                                       endpoint="http://127.0.0.1:18120", initial_gate=0, tasks=tasks))


def run_one(root, task):
    spec = task_fixtures(root)[task]
    group, worker = spec["group"], spec["worker"]
    services = spec.get("services") if "services" in spec else [spec["service"]]
    fixture = root / "tac" / group
    baseline = read(root / "tac/preflight.json")[task]
    for service in services:
        if not read(fixture / "services" / service / "ready.json")["ready"]:
            raise ValueError(f"{task} is missing its prepared {service} service")
    out = root / "tac/jobs" / task
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    for key in ("TAC_OC_USER", "TAC_OC_PASSWORD"):
        env.setdefault(key, "theagentcompany")
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    args = [sys.executable, "-B", str(HERE.with_name("tac_worker_probe.py")), "tac", task,
            "--outdir", str(out), "--worker-dir", str(fixture / "workers"), "--worker", worker, "--port", "18120"]
    rc = subprocess.run(args, env=env, cwd=out, stdin=subprocess.DEVNULL).returncode
    report = read(out / "report.json")
    norm = tac_case(out, task)
    norm.update(benchmark="tac", task_id=task, service=",".join(services), fixture=group, native_exit_code=rc,
                initial_score=baseline, score_details=norm["raw_score"], native_finish_reason=report.get("finish_reason"),
                native_status=report["status"], native_stage=report.get("stage"), native_reason=report.get("reason"))
    if norm["agent_start_ns"] is None and not norm["requests"] and not norm["tools"]:
        norm.update(agent_attempted=False, agent_start_ns=norm["end_ns"], agent_end_ns=norm["end_ns"])
    if rc == 0:
        raw = report["official_score"]["final_score"]
        if norm["status"] != "graded" or norm["raw_score"] != raw:
            raise ValueError(f"Inconsistent official final grade for {task}")
        if not (0 <= raw["result"] <= raw["total"] and raw["total"] > 0):
            raise ValueError(f"Invalid official score in {task}")
    elif not (rc == 1 and norm["native_score"] is None and report["status"] != "scored"):
        raise RuntimeError(f"{task}: native worker exited {rc} with {report.get('reason')}")
    completed = [r for r in norm["requests"] if r.get("status") != "error"]
    if len(completed) != report.get("model_calls", 0) or len(norm["tools"]) != report.get("tool_calls", 0):
        raise ValueError(f"Inconsistent native trajectory for {task}")
    write(out / "metrics-result.json", norm)


def audit(root):
    result = []
    seen = set()
    for task in task_fixtures(root):
        out = root / "tac/jobs" / task
        native = read(out / "metrics-result.json")
        report = read(out / "report.json")
        trace_path = out / "trajectory.jsonl"
        trace = [json.loads(line) for line in trace_path.read_text().splitlines()] if trace_path.is_file() else []
        replies = [event["response"] for event in trace if event["event"] == "model_end"]
        completed = [r for r in native["requests"] if r.get("status") != "error"]
        for request, response in zip(completed, replies, strict=True):
            rid = response["id"]
            if rid != request["request_id"] or rid in seen:
                raise ValueError(f"Duplicate or unmatched response ID for {task}")
            seen.add(rid)
            if (request["input_tokens"], request["output_tokens"]) != (response["usage"]["prompt_tokens"], response["usage"]["completion_tokens"]):
                raise ValueError(f"Inconsistent native token count for {rid}")
        artifacts = {str(f.relative_to(out)): hashlib.sha256(f.read_bytes()).hexdigest()
                     for f in sorted(out.rglob("*")) if f.is_file()}
        result.append(dict(task_id=task, initial_score=native["initial_score"], final_score=native["raw_score"],
                           status=native["status"], native_status=report["status"], reason=report.get("reason"),
                           finish_reason=report.get("finish_reason"), model_calls=len(replies),
                           failed_model_calls=len(native["requests"])-len(replies), tools=report.get("tool_calls", 0),
                           tool_errors=report.get("tool_errors", 0), service=native["service"], artifacts=artifacts))
    write(root / "tac/native-audit.json", result)
    print([(r["task_id"], r["final_score"], r["model_calls"]) for r in result])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("manifest", "run", "audit"))
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--task")
    opts = parser.parse_args()
    directory = opts.run_dir.resolve()
    if opts.action == "run":
        if opts.task not in task_fixtures(directory):
            parser.error("run requires a prepared task in this run's fixture list")
        run_one(directory, opts.task)
    elif opts.action == "manifest":
        manifest(directory)
    else:
        audit(directory)
