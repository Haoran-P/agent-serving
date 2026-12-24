"""Run and grade one selected SAB program in the shared, offline task environment."""
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time
from tempfile import mkdtemp

import catalog
import runtime
from public_output_feedback import MAX_FILE_BYTES


WALL_SECONDS = 110
RETRYABLE = {"harness_error", "judge_infrastructure_error", "evaluation_timeout"}
GRADER_ID = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

# Official code executes only inside the judge's filesystem view. Missing submitted
# files can be scored as failures; missing grader inputs must surface as infrastructure.
JUDGE_SOURCE = """from importlib import import_module
from pathlib import Path
import sys

try:
    verdict = import_module({module!r}).eval()
except FileNotFoundError as error:
    missing = Path(error.filename or '').resolve()
    if not missing.is_relative_to(Path('pred_results').resolve()):
        raise
    verdict = (0, repr(error))
except (ValueError, IndexError, KeyError, TypeError) as error:
    verdict = (0, repr(error))
print(repr(verdict))
"""


def emit(attempt_dir, event, **fields):
    tick = time.monotonic_ns()
    record = dict(event=event, utc=datetime.now(timezone.utc).isoformat(), monotonic_ns=tick, **fields)
    with (attempt_dir / "events.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    return tick


def _is_root_mode():
    return os.geteuid() == 0 and os.environ.get('BENCH_FORCE_PROOT') != '1'


def sandbox_dir(path, gid, *, scratch=False):
    path.mkdir()
    if _is_root_mode():
        os.chown(path, 0, gid)
    path.chmod(0o1770 if scratch else 0o750)


def writable_dir(path, uid):
    path.mkdir()
    if _is_root_mode():
        os.chown(path, uid, uid)
    path.chmod(0o700)


def tail(path, limit=4000):
    with path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size-limit))
        return stream.read(limit).decode("utf-8", errors="replace")


def run(run_dir, folder, phase, sandbox, uid, filename):
    start = emit(folder, phase + "_start")
    launcher_py = (run_dir / "chroot_python.py") if _is_root_mode() else (Path(__file__).resolve().parent / "rootless_sab_python.py")
    args = [sys.executable, str(launcher_py), str(run_dir / "rootfs"),
            "/" + sandbox.name, str(uid), filename]
    try:
        with (folder / (phase + ".stdout")).open("wb") as out, (folder / (phase + ".stderr")).open("wb") as err:
            child = subprocess.run(args,stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=WALL_SECONDS)
        status = {"returncode": child.returncode, "timed_out": False}
    except subprocess.TimeoutExpired:
        status = {"returncode": None, "timed_out": True}
    end = emit(folder, phase + "_end", **status)
    return {**status, "duration_s": (end-start) / 1e9}


def output_path(candidate, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.is_relative_to("pred_results"):
        raise ValueError(f"Invalid output contract: {name}")
    current = candidate
    for part in relative.parts[:-1]:
        current = current / part
        if current.is_symlink() or not current.is_dir():
            return None
    path = candidate / relative
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return path if stat.S_ISREG(info.st_mode) and info.st_size <= MAX_FILE_BYTES else None


def official_grade(run_dir, folder, judge, uid, row, outputs, result):
    for member in dict.fromkeys(row["input_members"] + row["judge_members"]):
        catalog.stage_asset(member, judge / member)
    for name, source in outputs.items():
        if source is not None:
            dest = judge / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
    module = Path(row["eval_script_name"]).stem
    (judge / "call_judge.py").write_text(JUDGE_SOURCE.format(module="benchmark.eval_programs." + module))
    execution = run(run_dir, folder, "prediction_judge", judge, uid, "call_judge.py")
    result["judge"] = execution
    if execution["returncode"] != 0:
        result.update(status="judge_infrastructure_error", judge_stderr=tail(folder / "prediction_judge.stderr"))
        return
    native = ast.literal_eval(tail(folder / "prediction_judge.stdout", 16000).splitlines()[-1])
    if native is False:
        native = (0, "Official judge returned False")
    if not isinstance(native, tuple) or len(native)!=2 or native[0] not in (0,1):
        raise ValueError("Unexpected official judge output")
    result.update(status="graded", native_success=int(native[0]), judge_detail=str(native[1])[:4000])


def execute(run_dir, folder, row, attempt, original, result):
    n = row["instance_id"]
    uid = 29100 + n * 32 + attempt * 2
    root = run_dir / "rootfs"
    candidate = root / f"candidate-{n}-{attempt}"
    judge = root / f"judge-{n}-{attempt}"
    prior = None
    for path in (candidate, judge):
        if path.exists():
            if prior is None:
                prior = Path(mkdtemp(prefix="previous-", dir=folder))
            path.rename(prior/path.name)
    sandbox_dir(candidate, uid, scratch=True)
    writable_dir(candidate / "pred_results", uid)
    writable_dir(candidate / "home", uid)
    shutil.copyfile(original, candidate / "prediction.py")
    writable_parents = set()
    public_datasets = candidate / "benchmark/datasets"
    for member in dict.fromkeys(row["input_members"]):
        if not member.startswith("benchmark/datasets/"):
            raise ValueError(f"Private asset in public input: {member}")
        target = catalog.stage_asset(member, candidate / member)
        # Some geospatial tools create sidecar files beside their inputs. Grant
        # access only to this submission's directories. Catalog files stay read-only.
        writable_parents.update(p for p in target.parents if p.is_relative_to(public_datasets))
    for directory in writable_parents:
        if _is_root_mode():
            os.chown(directory, 0, uid)
        directory.chmod(0o1770)
    # Public prompts use both "folder/file" and "benchmark/datasets/folder/file".
    # Only the inputs staged above can be reached using either spelling.
    if public_datasets.exists():
        for dataset in public_datasets.iterdir():
            (candidate / dataset.name).symlink_to(dataset.relative_to(candidate))
    emit(folder, "evaluation_assets_prepared", input_files=len(row["input_members"]))
    execution = run(run_dir, folder, "prediction_execution", candidate, uid, "prediction.py")
    outputs = {name: output_path(candidate,name) for name in row["expected_outputs"]}
    present = outputs[row["output_fname"]] is not None
    result.update(execution=execution, prediction_stderr=tail(folder / "prediction_execution.stderr"),
                  output_present=present, expected_outputs_present={k: v is not None for k,v in outputs.items()},
                  execution_success=int(execution["returncode"]==0 and present))
    if row["grading_mode"] != "local_deterministic":
        result.update(status="execution_only")
    elif not result["execution_success"]:
        result.update(status="prediction_execution_failure", native_success=0)
        emit(folder, "judge_skipped",reason="prediction_execution_failure")
    else:
        sandbox_dir(judge, uid+1)
        writable_dir(judge / "home", uid+1)
        official_grade(run_dir, folder, judge, uid+1, row, outputs, result)


def evaluate(run_dir, task_id, attempt):
    run_dir = Path(run_dir).resolve()
    if attempt not in range(11):
        raise ValueError("Attempt must be between 0 and 10")
    row = catalog.get_task(task_id)
    prepared = json.loads((run_dir / "selection.json").read_text())
    enrolled = next((r for r in prepared["tasks"] if int(r["instance_id"]) == row["instance_id"]), None)
    if enrolled != row:
        raise ValueError(f"Task {task_id} has no matching prepared record")
    folder = run_dir / "tasks" / str(task_id) / "attempts" / str(attempt)
    folder.mkdir(parents=True, exist_ok=True)
    with catalog.locked(folder / ".grade.lock"):
        original = folder / "prediction.py"
        source_hash = hashlib.sha256(original.read_bytes()).hexdigest() if original.is_file() else None
        identity = {"environment_id":runtime.fingerprint(), "catalog_id":catalog.assets_fingerprint(),
                    "grader_id":GRADER_ID, "prediction_sha256":source_hash}
        output = folder / "result.json"
        if output.is_file():
            old = json.loads(output.read_text())
            if any(old.get(k)!=v for k,v in identity.items()):
                raise ValueError(f"Attempt inputs changed at {folder}; use a fresh run")
            if old["status"] not in RETRYABLE:
                return old
        result = dict(instance_id=int(task_id), attempt=attempt, grading_mode=row["grading_mode"],
                      status="harness_error", execution_success=None, native_success=None, **identity)
        emit(folder,"grade_job_start")
        try:
            runtime.ensure_installed(run_dir)
            if source_hash is None:
                result.update(status="generation_no_prediction", execution_success=0,
                              native_success=0 if row["grading_mode"]=="local_deterministic" else None)
            else:
                execute(run_dir, folder, row, attempt, original, result)
        except Exception as exc:
            result.update(status="harness_error",native_success=None,error=f"{type(exc).__name__}: {exc}")
        emit(folder,"grade_job_end",status=result["status"])
        catalog.save_json(output,result)
        return result


if __name__ == "__main__":
    task_id, attempt = map(int, sys.argv[1:])
    print(json.dumps(evaluate(os.environ["SAB_RUN_DIR"],task_id,attempt),ensure_ascii=False))
