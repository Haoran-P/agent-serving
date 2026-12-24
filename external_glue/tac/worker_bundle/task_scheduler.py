"""Traverse the full pinned TAC inventory with per-task fault isolation."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import os
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = ROOT.parent / "official-source/workspaces/tasks"
REVISION = "98b68ef82a47690c316f42fddb05baafaab56851"
TIMEOUT = 900
PARALLEL_READERS = 5
TASK_LOG = ROOT/"sweep-events.jsonl"
FIELDS = [
    "task_id", "declared_services", "status", "stage", "reason", "worker_exit_code", "seconds",
    "agent_attempted", "model_calls", "score", "max_score", "missing_services", "report_path",
]
SERVICE_FREE = {"ds-sql-exercise", "sde-install-go", "sde-install-openjdk"}
MODEL = "Qwen3.6-35B-A3B"

def now():
    return datetime.now(timezone.utc).isoformat()

def atomic_json(path, data):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    staged.replace(path)

def read_inventory():
    names = set()
    tasks = []
    for task in sorted(SOURCE_ROOT.iterdir()):
        if not (task/"task.md").is_file():
            continue
        dependencies = (task/"dependencies.yml").read_text().splitlines()
        services = sorted({line[1:].strip() for line in dependencies if line.startswith("- ")})
        if not set(services).issubset({"owncloud", "gitlab", "rocketchat", "plane"}):
            raise ValueError(f"Unsupported dependency declaration in {task.name}: {services}")
        names.add(task.name)
        tasks.append({"task_id":task.name, "declared_services":"+".join(services),
                      "status":"queued", "agent_attempted":False})
    with (ROOT.parent/"full-coverage/task-status.csv").open() as original:
        expected = {row["task_id"] for row in csv.DictReader(original)}
    assert len(tasks) == 175 and names == expected
    assert {row["task_id"] for row in tasks if not row["declared_services"]} == SERVICE_FREE
    return tasks

def start_worker(task, script):
    task_dir = ROOT/"tasks"/task
    task_dir.mkdir(parents=True, exist_ok=True)
    if (task_dir/"report.json").exists() or (task_dir/"worker.log").exists():
        raise RuntimeError("Task worker already ran in this directory.")
    began = monotonic()
    result = {"task_id":task, "status":"skipped_error", "stage":"worker_launch",
              "agent_attempted":False, "report_path":f"tasks/{task}/report.json"}
    try:
        with (task_dir/"worker.log").open("w") as output:
            process = subprocess.Popen([sys.executable, "-B", str(ROOT/script), task, str(task_dir)],
                                       stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                code = process.wait(timeout=TIMEOUT)
            except subprocess.TimeoutExpired:
                result.update(status="skipped_timeout", stage="worker_watchdog", reason=f"Exceeded {TIMEOUT}s wall time.")
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    code = process.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    code = process.wait(timeout=6)
            result["worker_exit_code"] = code
        path = task_dir/"report.json"
        if path.exists() and result["status"] != "skipped_timeout":
            report = json.loads(path.read_text())
            outcome = report.get("official_score")
            result.update(stage=report.get("stage", "official_grade"),
                          agent_attempted=bool(report.get("agent_attempted") or report.get("model_calls")),
                          model_calls=report.get("model_calls") or (report.get("agent") or {}).get("model_calls"))
            if code == 0 and isinstance(outcome, dict) and "final_score" in outcome:
                points = outcome["final_score"]
                result.update(status="scored", score=points["result"], max_score=points["total"])
            else:
                raw = report.get("status")
                result.update(status=raw if raw and raw.startswith("skipped_") else "skipped_error",
                              reason=report.get("reason") or report.get("error") or f"Worker exit {code}, missing official score.")
        elif not path.exists() and result["status"] != "skipped_timeout":
            result.update(stage="worker", reason=f"Worker exit {code}, no structured report. See worker.log.")
    except Exception as error:
        result.update(status="skipped_error", reason=f"{type(error).__name__}: {error}")
    result["seconds"] = round(monotonic() - began, 3)
    if not (task_dir/"report.json").exists():
        atomic_json(task_dir/"report.json", result)
    return result

def markdown_cell(value):
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")

def persist(rows):
    staged = ROOT/"task-status.tmp"
    with staged.open("w",newline="",encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    staged.replace(ROOT/"task-status.csv")
    counts = dict(Counter(row["status"] for row in rows))
    scored = [row for row in rows if row["status"] == "scored"]
    points = {"points":sum(row["score"] for row in scored), "max_points":sum(row["max_score"] for row in scored)}
    totals = {"model":MODEL, "official_revision":REVISION, "updated_at_utc":now(),
              "official_inventory_size":len(rows), "status_counts":counts,
              "jobs_dispatched":sum(row["status"] in {"scored","skipped_timeout","skipped_error","skipped_limit"}
                                     or bool(row.get("report_path")) for row in rows),
              "agent_attempted":sum(bool(row.get("agent_attempted")) for row in rows),
              "scored_tasks":len(scored),"full_score_tasks":sum(row["score"]==row["max_score"] for row in scored),
              **points, "per_task_watchdog_seconds":TIMEOUT,
              "completed_inventory_traversal":not bool(counts.get("queued"))}
    atomic_json(ROOT/"summary.json", totals)
    return totals

def write_table(rows):
    fields = ["task_id","declared_services","status","score","max_score","worker_exit_code","stage","reason"]
    labels = ["题目","服务依赖","状态","分数","满分","退出码","阶段","异常或跳过原因"]
    table = ["# TAC 全题单运行结果", "", "| " + " | ".join(labels) + " |",
             "| " + " | ".join("---" for _ in labels) + " |"]
    table.extend("| " + " | ".join(markdown_cell(row.get(key)) for key in fields) + " |" for row in rows)
    (ROOT/"task-results.md").write_text("\n".join(table)+"\n")

def record(data):
    with TASK_LOG.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"timestamp":now(), **data}, ensure_ascii=False)+"\n")
    print(json.dumps(data, ensure_ascii=False), flush=True)

