"""Run a prefix of the pinned SWE Lite workload as independent measured tasks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from heavy_probes import record


SOURCE = Path(__file__).resolve().parents[2] / "swe-sixteen-run"


def read(path):
    return json.loads(path.read_text())


def native_driver(root, count):
    path = SOURCE / "swe_sixteen.py"
    spec = importlib.util.spec_from_file_location("swe_native_driver", path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    if not 1 <= count <= len(native.TASKS):
        raise ValueError(f"Select 1 through {len(native.TASKS)} tasks")
    native.ROOT = root
    native.SWE = root / "swe"
    native.TASKS = native.TASKS[:count]
    return native


def prepare(root, native):
    """Unpack the pinned OCI images and verify their SWE base commits before launch."""
    rows = read(SOURCE / "swe-preflight.json")[:len(native.TASKS)]
    images = read(native.OCI / "index.json")["manifests"]
    if [r["task_id"] for r in rows] != list(native.TASKS):
        raise ValueError("Archived image order does not match the selected SWE tasks")
    native.SWE.mkdir(exist_ok=False)

    def unpack(row):
        tid = row["task_id"]
        source = SOURCE / "swe" / tid
        case = native.SWE / tid
        case.mkdir()
        for name in ("run.py", "chroot_exec.py"):
            shutil.copyfile(source / name, case / name)
        expected = next(d for d in images if d["annotations"]["org.opencontainers.image.ref.name"] == row["image"])
        if expected["digest"] != row["image_digest"]:
            raise ValueError(f"OCI image digest mismatch for {tid}")
        with (case / "unpack.log").open("x") as out:
            subprocess.run([str(native.BASE / "tools/umoci/usr/bin/umoci"), "unpack", "--rootless",
                            "--image", f"{native.OCI}:{row['image']}", str(case / tid)],
                           stdout=out, stderr=subprocess.STDOUT, check=True)
        descriptor = read(case / tid / "umoci.json")["from_descriptor_path"]["descriptor_walk"][0]
        if descriptor != expected:
            raise ValueError(f"Unpacked OCI descriptor differs for {tid}")
        fs = case / tid / "rootfs"
        (fs / "dev").mkdir(exist_ok=True)
        sink = fs / "dev/null"
        sink.touch()
        sink.chmod(0o666)
        subprocess.run(["chroot", str(fs), "/usr/bin/git", "-C", "/testbed", "cat-file", "-e",
                        row["base_commit"] + "^{commit}"], check=True)

    with ThreadPoolExecutor(len(rows)) as pool:
        list(pool.map(unpack, rows))
    native.write(root / "swe-preflight.json", rows)


def configure(root, native):
    """Emit a task manifest whose requests go directly to vLLM as each task becomes ready."""
    preflight_path = root / "swe-preflight.json"
    preflight = read(preflight_path)
    archive = read(SOURCE / "swe-preflight.json")
    if preflight != archive[:len(native.TASKS)]:
        raise ValueError("SWE input images, runtime or ordered task IDs differ from the pinned run")
    native_gate = "        if call == 1:\n            wait_for_first_request()\n"
    tasks = []
    for row in preflight:
        tid = row["task_id"]
        runner = native.SWE / tid / "run.py"
        original = runner.read_text()
        if hashlib.sha256(runner.read_bytes()).hexdigest() != row["runtime_sha256"]:
            raise ValueError(f"Archived SWE runner hash differs for {tid}")
        if original.count(native_gate) != 1 or original.count(native.GATE_HELPER) != 1:
            raise ValueError(f"Cannot identify the original first-request rendezvous in {tid}")
        code = original.replace(native_gate, "").replace(native.GATE_HELPER, "")
        compile(code, str(runner), "exec")
        runner.write_text(code)
        row["historical_runtime_sha256"] = row["runtime_sha256"]
        row["runtime_sha256"] = hashlib.sha256(runner.read_bytes()).hexdigest()
        row["first_request_gate"] = "disabled"
        result_path = str(Path("swe") / tid / "metrics-result.json")
        args = [sys.executable, str(Path(__file__).resolve()), "run", str(root), "--task", tid]
        tasks.append(dict(key=tid, task_id=tid, benchmark="swe", args=args, result=result_path))
    native.write(preflight_path, preflight)
    native.write(root / "manifest.json", dict(title=f"Qwen · {len(tasks)} 道 SWE 自然并发",
                 model="Qwen3.6-35B-A3B", endpoint=native.URL, initial_gate=0, tasks=tasks))


def run_one(root, native, tid):
    rows = read(root / "swe-preflight.json")
    if tid not in {r["task_id"] for r in rows}:
        raise ValueError(f"Task {tid} was not prepared")
    case = native.SWE / tid
    if (case / "events.jsonl").exists():
        raise FileExistsError(case / "events.jsonl")
    with (case / "runner.log").open("x") as log:
        start = time.monotonic_ns()
        rc = subprocess.run([str(native.PYTHON), "-u", str(case / "run.py")], cwd=case,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode
    native.write(case / "native-exit.json", dict(task_id=tid, start_ns=start,
                 end_ns=time.monotonic_ns(), exit_code=rc))
    if rc:
        return rc
    result = read(case / "result.json")
    report_path = case / "evaluation.json"
    if report_path.exists() and read(report_path) != result["report"]:
        raise ValueError(f"Native score report mismatch: {tid}")
    if result["status"] != "graded" or result["report"]["resolved"] != result["resolved"]:
        raise ValueError(f"Unverified SWE result: {tid}")
    native.write(case / "metrics-result.json", record(root, "swe", tid))
    return 0


def cleanup(root, native):
    ids = [r["task_id"] for r in read(root / "swe-preflight.json")]
    native.TASKS = tuple(ids)
    native.write(root / "swe-exits.json", [read(native.SWE / tid / "native-exit.json") for tid in ids])
    native.verify()
    native.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "configure", "run", "cleanup"))
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--task")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    native = native_driver(root, args.count)
    if args.action == "run":
        if not args.task:
            parser.error("run requires --task")
        return run_one(root, native, args.task)
    if args.action == "cleanup":
        cleanup(root, native)
    else:
        if args.action == "prepare":
            root.mkdir(parents=True, exist_ok=True)
            prepare(root, native)
        configure(root, native)
    return 0


if __name__ == "__main__":
    sys.exit(main())
