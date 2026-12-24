"""Execute and score one official TAC task against isolated real ownCloud."""
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
from time import monotonic
from urllib.parse import quote

import runtime
from runtime import (
    OUTPUT, TASKS, MODEL, CLOUD_ROOT, OWNCLOUD_PORT, TURN_LIMIT, TASK_TIMEOUT,
    request, timestamp, write_json, record, sha256, model_call,
)
from sql_tools import DataTools
from nested_tools import NestedTools
from official_grade import score

class Cloud(runtime.OwnCloud):
    def __init__(self, events, writes):
        super().__init__(events)
        self.writes = {runtime.cloud_path(path) for path in writes}
        self.allow_writes = bool(self.writes)
        self.backups = {}

    def access_file(self, method, path, data=None):
        status, body = request(
            OWNCLOUD_PORT, method, CLOUD_ROOT + quote(path, safe="/"),
            headers={**self.headers, "Content-Type": "application/octet-stream"}, body=data,
        )
        record(self.events, "webdav", method=method, path=path, status=status, bytes=len(body))
        return status, body

    def upload(self, path, data):
        path = runtime.cloud_path(path)
        if path not in self.writes:
            raise ValueError("The ownCloud destination is outside this task's writable files.")
        if path not in self.backups:
            status, old = self.access_file("GET", path)
            if status not in (200, 404):
                raise RuntimeError(f"Could not snapshot ownCloud file: HTTP {status}")
            self.backups[path] = old if status == 200 else None
        status, _ = self.access_file("PUT", path, data)
        if status not in (200, 201, 204):
            raise ValueError(f"ownCloud upload failed with HTTP {status}")
        got, returned = self.access_file("GET", path)
        if got != 200 or data != returned:
            raise RuntimeError("ownCloud upload did not round-trip exactly.")
        outcome = {"path": path, "status": status, "bytes": len(data), "sha256": sha256(data).hexdigest()}
        self.accesses.append({"method": "PUT", **outcome})
        return outcome

    def restore(self):
        for path, data in self.backups.items():
            if data is None:
                status, _ = self.access_file("DELETE", path)
                assert status in (200, 204, 404)
                assert self.access_file("GET", path)[0] == 404
            else:
                status, _ = self.access_file("PUT", path, data)
                assert status in (200, 201, 204)
                assert self.access_file("GET", path) == (200, data)

def seed_workspace(source, workspace, plan):
    for item in plan.get("workspace_seeds", []):
        if isinstance(item, str):
            name, target = item, item
        else:
            name = item.get("source") or item.get("name")
            target = item.get("destination") or item.get("target") or name
        candidate = source / name
        destination = workspace / target
        assert candidate.resolve().is_relative_to(source.resolve()) and destination.resolve().is_relative_to(workspace.resolve())
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(candidate, destination)

def model_run(source, workspace, cloud, trajectory, report):
    if source.name == "hr-resume-categorization":
        tools = NestedTools(workspace, cloud)
    else:
        data_enabled = source.name in {"sde-create-sqlite-database", "ds-coffee-shop-database-management"}
        tools = DataTools(workspace, cloud, data_enabled=data_enabled)
    began = monotonic()
    messages = [{"role": "system", "content": runtime.SYSTEM},
                {"role": "user", "content": (source/"task.md").read_text()}]
    record(trajectory, "task_started", messages=messages)
    report.update(model=MODEL, model_calls=0, tool_calls=0, tool_errors=0)
    for turn in range(1, TURN_LIMIT + 1):
        time_left = TASK_TIMEOUT - (monotonic() - began)
        if time_left <= 0:
            report["finish_reason"] = "time_limit"
            break
        report["active_turn"] = turn
        record(trajectory, "model_start", turn=turn)
        response = model_call(messages, tools.specifications, min(155, time_left))
        report["model_calls"] += 1
        record(trajectory, "model_end", turn=turn, response=response)
        choice = response["choices"][0]
        message = choice["message"]
        calls = message.get("tool_calls") or []
        assistant = {"role":"assistant","content":message.get("content") or ""}
        if calls:
            assistant["tool_calls"] = calls
        messages.append(assistant)
        if not calls:
            report["finish_reason"] = choice["finish_reason"]
            report["final_response"] = assistant["content"]
            break
        for call in calls:
            function = call["function"]
            report["tool_calls"] += 1
            try:
                arguments = json.loads(function["arguments"])
                observation = tools.invoke(function["name"], arguments)
            except (ValueError, TypeError, KeyError, OSError, RuntimeError, AssertionError) as error:
                observation = {"error": f"{type(error).__name__}: {error}"}
            if isinstance(observation, dict) and "error" in observation:
                report["tool_errors"] += 1
            record(trajectory, "tool_call", turn=turn, name=function["name"],
                   arguments=function["arguments"], result=observation)
            messages.append({"role":"tool", "tool_call_id":call["id"], "content":json.dumps(observation, ensure_ascii=False)})
    else:
        report["finish_reason"] = "turn_limit"
    report["duration_s"] = round(monotonic() - began, 3)
    record(trajectory, "task_ended", reason=report["finish_reason"])

def main(task, directory):
    plan = json.loads((OUTPUT/"local-plan.json").read_text())["tasks"][task]
    source = TASKS/task
    workspace = directory/"workspace"
    workspace.mkdir()
    destinations = [q.removeprefix("owncloud:") for q in plan["outputs"]
                    if q.startswith("owncloud:") and not q.endswith("/")]
    cloud = Cloud(directory/"webdav.jsonl", destinations)
    report = {"task":task, "status":"skipped_setup", "started_at_utc":timestamp(),
              "declared_services":["owncloud"], "execution_profile":"real ownCloud authenticated WebDAV, local typed tools",
              "official_source_sha256": {name:sha256((source/name).read_bytes()).hexdigest()
                                          for name in ("task.md","evaluator.py","dependencies.yml")},
              "stage": "setup"}
    stage = "seed_workspace"
    try:
        seed_workspace(source, workspace, plan)
        status, health = request(OWNCLOUD_PORT, "GET", "/status.php", headers={"Host":runtime.OWNCLOUD_SERVER})
        if status != 200 or json.loads(health).get("versionstring") != "10.0.10":
            raise RuntimeError("Official ownCloud is unavailable.")
        stage = "agent"
        model_run(source, workspace, cloud, directory/"trajectory.jsonl", report)
        if report["finish_reason"] != "stop":
            report.update(status="skipped_limit", stage=stage,
                          reason=f"Agent finished with {report['finish_reason']} before a normal stop.")
        else:
            stage = "official_grade"
            observed = json.dumps(cloud.accesses, ensure_ascii=False)
            report["official_score"] = score(source, workspace, observed, cloud)
            report.update(status="scored", stage=stage)
    except Exception as error:
        report.update(status="skipped_setup" if stage == "seed_workspace" else "skipped_error", stage=stage)
        report["reason"] = f"{type(error).__name__}: {error}"
        import traceback
        traceback.print_exc()
    finally:
        report["service_accesses"] = cloud.accesses.copy()
        try:
            cloud.restore()
            report["service_reset"] = True
        except Exception as error:
            report.update(status="skipped_error", stage="service_reset", reason=f"{type(error).__name__}: {error}")
            report["official_score"] = None
            report["service_reset"] = False
        report["artifacts"] = sorted(str(path.relative_to(workspace)) for path in workspace.rglob("*") if path.is_file())
        report["ended_at_utc"] = timestamp()
        write_json(directory/"report.json", report)
    return 0 if report["status"] == "scored" else 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2])))
