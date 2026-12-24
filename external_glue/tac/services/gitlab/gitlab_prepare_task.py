"""Run reviewed, pinned GitLab-only input setup against this sweep's local service."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType
from urllib.parse import quote, urlencode

import gitlab_session as session


REVISION = "98b68ef82a47690c316f42fddb05baafaab56851"
TASKS = Path("/tmp/tac-smoke.cLUdTb") / f"TheAgentCompany-{REVISION}" / "workspaces/tasks"
PLAN = Path(__file__).with_name("gitlab-candidates.json")
MILESTONES = "pm-update-project-milestones"


class LocalResponse:
    def __init__(self, status, payload):
        self.status_code = status
        self.payload = payload

    def json(self):
        return self.payload

    def __bool__(self):
        return self.status_code < 400


def run_task_setup(mode, task, already_reset):
    choices = json.loads(PLAN.read_text())["gitlab_only"]
    if task not in choices or (mode == "base" and task != MILESTONES):
        raise RuntimeError("The task lacks a reviewed GitLab-only setup in this service mode.")
    credentials = json.loads((session.OUTPUT / session.ENDPOINT[mode]).read_text())
    if not already_reset:
        session.reset(mode)
    token = credentials["token"]
    port = credentials["port"]

    def live(method, path, params=None):
        if params and "?" in path:
            sep = "&"
        else:
            sep = "?"
        query = sep + urlencode(params, doseq=True) if method == "GET" and params else ""
        status, values = session.json_request(
            port, method, "/api/v4" + path + query, token, params if method == "POST" else None,
        )
        if status not in {200, 201, 404}:
            raise RuntimeError(f"GitLab preflight {method} {path} returned HTTP {status}.")
        return LocalResponse(status, values)

    def make_gitlab_request(project_identifier=None, additional_path=None, method="GET", params=None):
        if method not in {"GET", "POST"}:
            raise RuntimeError("Unexpected GitLab-only initialization method.")
        path = f"/projects/{quote(str(project_identifier), safe='')}" if project_identifier else ""
        if additional_path:
            path += f"/{additional_path}"
        if method == "POST" and path not in {
            "/projects/root%2Frisingwave/issues", "/projects/root%2Frisingwave/milestones",
        }:
            raise RuntimeError("Unexpected GitLab-only initialization path.")
        return live(method, path, params)

    def get_gitlab_project_id(name):
        values = make_gitlab_request(None, "projects").json()
        return next((str(project["id"]) for project in values if project["name"] == name), None)

    if mode == "base":
        result = live("GET", "/projects/root%2Frisingwave")
        if result.status_code == 404:
            result = live("POST", "/projects", {
                "name": "risingwave", "path": "risingwave", "visibility": "private",
                "issues_access_level": "enabled",
            })
        if result.status_code not in {200, 201} or result.json().get("path_with_namespace") != "root/risingwave":
            raise RuntimeError("Missing RisingWave project for the matched-base fixture.")

    config = ModuleType("config")
    config.GITLAB_USER = "root"
    common = ModuleType("common")
    common.make_gitlab_request = make_gitlab_request
    common.get_gitlab_project_id = get_gitlab_project_id

    task_path = TASKS / task
    hooks = choices[task]["hooks"]
    executed = {}
    sys.modules.update(config=config, common=common)
    for filename in hooks:
        pinned = task_path / filename
        runpy.run_path(str(pinned), run_name="__main__")
        executed[filename] = sha256(pinned.read_bytes()).hexdigest()

    if task == MILESTONES:
        all_milestones = live("GET", "/projects/root%2Frisingwave/milestones", {"per_page": 100}).json()
        alpha = [item for item in all_milestones if item["title"] == "Alpha Release"]
        if len(alpha) != 1 or alpha[0]["state"] != "active":
            raise RuntimeError("Original task requires one active Alpha Release milestone.")
        if any(item["title"] == "Beta Release" for item in all_milestones):
            raise RuntimeError("Beta Release already existed in the task starting state.")
        for title in ("Implement stream processing engine", "Integrate with Kafka"):
            issue_rows = live("GET", "/projects/root%2Frisingwave/issues", {"search": title}).json()
            if len([row for row in issue_rows if row["title"] == title]) != 1:
                raise RuntimeError("Original RisingWave starting issue missing or ambiguous.")

    return {"task_id": task, "input_scope": credentials["service_scope"], "hooks": executed,
            "started_from_verified_reset": not already_reset}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("base", "full"))
    parser.add_argument("task")
    parser.add_argument("--already-reset", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_task_setup(args.mode, args.task, args.already_reset), indent=2))
