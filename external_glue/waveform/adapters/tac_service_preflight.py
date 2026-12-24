"""Record each TAC task's native score on a separate, freshly seeded workspace."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def one(root, task):
    fixture = read(root / "fixtures.json")[task]
    slot = root / fixture["group"]
    workers = slot / "workers"
    sys.path[:0] = [str(workers)] + read(workers / "worker-python-paths.json")
    import runtime

    registry = read(slot / "services/worker-registry.json")
    endpoints = {}
    probes = {}
    initial_lookup_error = None
    source = runtime.TASKS / task
    with TemporaryDirectory(dir=slot) as tmp:
        work = Path(tmp) / "workspace"
        work.mkdir()
        for svc in fixture["services"]:
            if svc == "owncloud":
                from local_worker import Cloud
                cloud = Cloud(Path(tmp) / "webdav.jsonl", [])
                assert runtime.OWNCLOUD_PORT == fixture["ports"][svc]
                status, _ = runtime.request(runtime.OWNCLOUD_PORT, "PROPFIND", runtime.CLOUD_ROOT + "/Documents",
                                            headers={**cloud.headers, "Depth": "0"})
                if status != 207:
                    raise RuntimeError(f"{task} ownCloud PROPFIND returned HTTP {status}")
                probes[svc] = status
                endpoints[svc] = {k:registry[svc][k] for k in ("port", "version", "fixture")}
            elif svc in ("rocketchat", "rocket"):
                ep = read(Path(registry["rocketchat"]["endpoint"]))
                assert ep["port"] == fixture["ports"][svc]
                status, _ = runtime.request(ep["port"], "GET", "/api/info")
                if status != 200:
                    raise RuntimeError(f"{task} Rocket.Chat info returned HTTP {status}")
                probes[svc] = status
                endpoints["rocketchat"] = ep
            else:
                raise ValueError(f"No service check configured for {svc}")

        if fixture["worker"] == "local_worker":
            from local_worker import score, seed_workspace
            plan = read(workers / "local-plan.json")["tasks"][task]
            seed_workspace(source, work, plan)
            report = score(source, work, "[]", cloud)
        else:
            from run_extended_task import EnvironmentBlocked, official_grade, stage_workspace
            plan = read(workers / "extended-plan.json")["tasks"][task]
            if plan.get("initializers"):
                raise ValueError(f"{task} requires an initializer before a baseline snapshot")
            stage_workspace(source, work, plan)
            try:
                report = official_grade(source, work, endpoints, "")
            except EnvironmentBlocked as error:
                # A clean snapshot may not yet contain the private room whose history is graded.
                if "rocketchat" not in endpoints or "HTTP 403" not in str(error):
                    raise
                initial_lookup_error = str(error)
                try:
                    report = official_grade(source, work, endpoints, "")
                except EnvironmentBlocked as retry_error:
                    if "HTTP 403" not in str(retry_error):
                        raise
                    # This empty-workspace observation is unavailable; the native worker still grades
                    # the actual conversation or artifact after the task.
                    report = {"final_score": {"result": None, "total": None, "reason": str(retry_error)}}
        result = report["final_score"]
        if result["total"] is not None and (result["total"] <= 0 or not 0 <= result["result"] <= result["total"]):
            raise ValueError(f"Invalid native baseline for {task}: {result}")
        write(slot / "empty-workspace-evaluation.json", {"task_id":task, "service_probes":probes,
                                                        "initial_lookup_error":initial_lookup_error,
                                                        "official_evaluation":report})
        return result


def all_tasks(root):
    fixtures = read(root / "fixtures.json")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    for key in ("TAC_OC_USER", "TAC_OC_PASSWORD"):
        env.setdefault(key, "theagentcompany")
    def run(task):
        entry = fixtures[task]
        slot = root / entry["group"]
        paths = [slot / "services" / ("rocket" if svc == "rocketchat" else svc) for svc in entry["services"]]
        deadline = time.monotonic() + 360
        while not all((d / "ready.json").is_file() for d in paths):
            if any((d / "error.json").exists() for d in paths) or time.monotonic() >= deadline:
                raise RuntimeError(f"Service readiness failed for {task}")
            time.sleep(.25)
        with (slot / "preflight.log").open("w") as log:
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), str(root), "--task", task],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        return task, read(slot / "empty-workspace-evaluation.json")["official_evaluation"]["final_score"]
    with ThreadPoolExecutor(max_workers=len(fixtures)) as pool:
        results = dict(pool.map(run, fixtures))
    write(root / "preflight.json", results)
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tac_dir", type=Path)
    parser.add_argument("--task")
    args = parser.parse_args()
    if args.task:
        print(one(args.tac_dir.resolve(), args.task))
    else:
        all_tasks(args.tac_dir.resolve())
