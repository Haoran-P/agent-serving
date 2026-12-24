"""Launch native tasks on a preset timeline and sample the single-engine serving run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
COUNTERS = {"num_requests_running", "num_requests_waiting", "kv_cache_usage_perc",
            "prefix_cache_hits_total", "prefix_cache_queries_total", "num_preemptions_total",
            "prompt_tokens_total", "generation_tokens_total", "request_success_total"}

def values_from_metrics(body):
    values = {}
    for line in body.splitlines():
        if not line.startswith("vllm:"):
            continue
        name = re.split("[{ ]", line[5:], maxsplit=1)[0]
        if name == "prompt_tokens_by_source_total":
            name = "prompt_tokens_" + re.search(r'source="([^"]+)"', line)[1] + "_total"
        elif name not in COUNTERS:
            continue
        values[name] = values.get(name, 0) + float(line.rsplit(" ", 1)[1])
    return values

def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)

def task_offset_ns(task):
    offset = task.get("offset_s", 0)
    if (type(offset) not in (int, float) or offset < 0
            or (isinstance(offset, float) and not math.isfinite(offset))):
        raise ValueError(f"Task {task['key']!r}: offset_s must be a finite nonnegative number")
    whole_seconds = int(offset)
    return whole_seconds * 1_000_000_000 + round((offset - whole_seconds) * 1_000_000_000)

def launch(run_dir, manifest):
    tasks = manifest["tasks"]
    if not tasks or len({t["key"] for t in tasks}) != len(tasks):
        raise ValueError("Task keys must be unique")
    schedule = sorted(((task_offset_ns(t), t) for t in tasks), key=lambda item: item[0])
    policy_path = run_dir / "serving-policy.json"
    if policy_path.is_file():
        policy = json.loads(policy_path.read_text())
        if policy["initial_gate"] != manifest.get("initial_gate", 0):
            raise ValueError("Server first-request policy differs from the task manifest")
    endpoint = manifest["endpoint"].rstrip("/")
    def get(path):
        with urlopen(endpoint + path, timeout=5) as response:
            return response.read().decode()
    loaded = json.loads(get("/v1/models"))["data"]
    if not any(model["id"] == manifest["model"] for model in loaded):
        raise RuntimeError("Expected model unavailable")
    if (run_dir / "run-start.json").exists():
        raise FileExistsError("This run already has recorded tasks")
    index, uuid, _ = (v.strip() for v in (run_dir / "gpu-initial.csv").read_text().strip().split(","))
    write_json(run_dir / "run-device.json", dict(model=manifest["model"], endpoint=endpoint+"/v1",
               gpu_index=int(index), gpu_uuid=uuid, hostname=socket.gethostname(),
               boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
    stop = threading.Event()
    first = threading.Event()
    failures = []
    def gauges():
        with (run_dir / "engine-samples.jsonl").open("x", buffering=1) as stream:
            def observe(snapshot=None):
                begin = time.monotonic_ns()
                body = get("/metrics")
                end = time.monotonic_ns()
                if snapshot:
                    (run_dir / snapshot).write_text(body)
                record = dict(at=(begin+end)//2, values=values_from_metrics(body))
                print(json.dumps(record), file=stream)
            try:
                observe("metrics-initial.prom")
                first.set()
                while not stop.wait(.5):
                    try:
                        observe()
                    except OSError as exc:
                        print(json.dumps(dict(at=time.monotonic_ns(), error=str(exc))), file=stream)
                observe("metrics-final.prom")
            except Exception as exc:
                failures.append(str(exc))
                first.set()
    def invoke(task, planned_ns, submitted_ns):
        with (run_dir / (task["key"] + "-case.log")).open("x") as log:
            start = time.monotonic_ns()
            try:
                rc = subprocess.run(task["args"], cwd=run_dir, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL).returncode
            except OSError as exc:
                print(str(exc),file=log)
                rc = 127
            end = time.monotonic_ns()
        record = dict(key=task["key"], offset_s=task.get("offset_s", 0), planned_ns=planned_ns,
                      submitted_ns=submitted_ns, start_ns=start, end_ns=end, exit_code=rc)
        write_json(run_dir / (task["key"] + "-exit.json"),record)
        return record
    thread = threading.Thread(target=gauges, daemon=True)
    raw = run_dir / "gpu-samples.jsonl"
    with (run_dir/"gpu-sampler.log").open("x") as log:
        sampler = subprocess.Popen([sys.executable, str(HERE/"sample_gpu.py"), "--gpu",uuid,
                    "--interval",".5","--pcie","--output",str(raw)],stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(100):
                if raw.is_file() and '"type":"sample"' in raw.read_text():
                    break
                if sampler.poll() is not None:
                    raise RuntimeError("GPU sampler failed")
                time.sleep(.1)
            else:
                raise TimeoutError("No GPU data")
            thread.start()
            if not first.wait(15) or failures:
                raise RuntimeError(f"Engine sampler did not start: {failures}")
            with ThreadPoolExecutor(len(tasks)) as pool:
                origin_ns = time.monotonic_ns()
                write_json(run_dir/"run-start.json", dict(monotonic_ns=origin_ns, wall_time_ns=time.time_ns()))
                futures = {}
                for offset_ns, task in schedule:
                    planned_ns = origin_ns + offset_ns
                    submitted_ns = time.monotonic_ns()
                    while submitted_ns < planned_ns:
                        # Limit an individual sleep so even long schedules fit the OS timeout.
                        sleep_ns = min(planned_ns - submitted_ns, 86_400_000_000_000)
                        time.sleep(sleep_ns / 1_000_000_000)
                        submitted_ns = time.monotonic_ns()
                    futures[task["key"]] = pool.submit(invoke, task, planned_ns, submitted_ns)
                exits = [futures[task["key"]].result() for task in tasks]
            write_json(run_dir/"task-windows.json",exits)
            write_json(run_dir/"run-end.json",dict(monotonic_ns=time.monotonic_ns(),wall_time_ns=time.time_ns(),
                       returncode=int(any(x["exit_code"] for x in exits))))
        finally:
            stop.set()
            if thread.is_alive():
                thread.join()
            if sampler.poll() is None:
                sampler.send_signal(signal.SIGTERM)
            sampler.wait(timeout=15)
    if failures or any(row["exit_code"] for row in exits):
        raise RuntimeError(f"Task or monitoring errors; inspect task-windows.json and logs: {failures}")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args=parser.parse_args()
    directory=args.run_dir.resolve()
    launch(directory,json.loads((directory/"manifest.json").read_text()))
