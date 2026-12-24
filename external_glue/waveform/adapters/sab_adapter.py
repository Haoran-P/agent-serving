"""Prepare, run or release two ordinary SAB workflows on one local vLLM."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import tempfile
import time

HERE = Path(__file__).resolve().parent
TEMPLATES = HERE / "sab-templates"
SAB = HERE.parents[3] / "sab"
sys.path.insert(0, str(SAB))
import catalog
import runtime
import runner

TASK_IDS = ("44", "45")
TEMPLATE_FILES = {
    "workflow.py": "heavy_run.py",
    "evaluate_attempt.py": "evaluate_attempt.py",
    "self_debug.py": "self_debug.py",
    "generate.py": "fresh_direct/generate.py",
}
ENDPOINT = os.environ.get("SAB_ENDPOINT", "http://127.0.0.1:18120/v1/chat/completions")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def template_hashes():
    return {name: hashlib.sha256((TEMPLATES / name).read_bytes()).hexdigest() for name in TEMPLATE_FILES}


def configure_request(case, task_id, model, input_dir, template_kwargs):
    catalog.prepare_inputs(input_dir, [int(task_id)], model)
    request = read(input_dir / "initial-requests" / task_id / "request.json")
    if template_kwargs:
        request["chat_template_kwargs"] = template_kwargs
    target = case / f"initial-request-{task_id}.json"
    write(target, request)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def prepare(run, model=None):
    task_rows = {tid: catalog.get_task(int(tid)) for tid in TASK_IDS}
    if not all(row["grading_mode"] == "local_deterministic" for row in task_rows.values()):
        raise ValueError("The native SAB waveform adapter expects a task with a deterministic grader")
    model = model or os.environ.get("SAB_MODEL") or "Qwen3.6-35B-A3B"
    run.parent.mkdir(parents=True, exist_ok=True)
    with catalog.locked(run.parent / f".{run.name}.prepare.lock"):
        if run.exists() or run.is_symlink():
            raise FileExistsError(f"SAB case directory already exists: {run}")
        tag = "fullpair-" + hashlib.sha256(str(run).encode()).hexdigest()[:12] + "-sab-"
        with tempfile.TemporaryDirectory(prefix=f".{run.name}-", dir=run.parent) as staging:
            prepared = Path(staging) / run.name
            prepared.mkdir()
            build(prepared, model, tag)
            prepared.rename(run)
    print("Prepared", run, tag, flush=True)


def build(run, model, tag):
    shutil.copy2(TEMPLATES / "workflow.py", run / "heavy_run.py")
    packages = read(runtime.STORE / "installed-packages.json")
    records = {}
    for tid in TASK_IDS:
        dst = run/"sab"/tid
        (dst/"fresh_direct").mkdir(parents=True)
        input_sha = configure_request(dst, tid, model, dst, runner.template_options({"id": model}))
        environment_id = runtime.install(dst)
        write(dst / "connection.json", {"endpoint": ENDPOINT, "prefix": tag, "scorer": str(SAB / "evaluate_attempt.py")})
        for name in ("evaluate_attempt.py", "self_debug.py"):
            shutil.copy2(TEMPLATES / name, dst / name)
        shutil.copy2(TEMPLATES / "generate.py", dst / "fresh_direct/generate.py")
        records[tid] = dict(root=str((dst/"rootfs").relative_to(run)), input_sha256=input_sha,
                            runtime=[packages["pandas"],packages["numpy"]], environment_id=environment_id)
    write(run/"preflight.json",dict(endpoint=ENDPOINT, request_id_prefix=tag, tasks=records,
                                    model=model, sab_adapter_version=2, catalog_id=catalog.assets_fingerprint(),
                                    code_fingerprints=runner.code_fingerprints(),
                                    template_hashes=template_hashes()))


def execute(run, model=None):
    check = read(run/"preflight.json")
    if set(check["tasks"]) != set(TASK_IDS):
        raise ValueError("Invalid roster")
    if (run / "jobs").exists():
        raise ValueError(f"This SAB case has already started: {run}")
    if (check.get("sab_adapter_version") != 2 or check.get("catalog_id") != catalog.assets_fingerprint()
            or check.get("code_fingerprints") != runner.code_fingerprints()
            or check.get("template_hashes") != template_hashes()):
        raise ValueError(f"Legacy SAB case: prepare in a new run directory before running {run}")
    model = model or os.environ.get("SAB_MODEL") or check["model"]
    service_args = argparse.Namespace(model=model, endpoint=check["endpoint"])
    # Protect the published request and job directory against concurrent launch attempts.
    with catalog.locked(run / ".launch.lock"):
        if (run / "jobs").exists():
            raise ValueError(f"This SAB case has already started: {run}")
        served = runner.endpoint_info(service_args)
        identity = {key: served[key] for key in ("id", "root", "parent", "revision", "commit_sha")
                    if served.get(key) is not None}
        service_args.template_kwargs = runner.template_options(served)
        for tid in TASK_IDS:
            case = run / "sab" / tid
            if runtime.ensure_installed(case) != check["tasks"][tid]["environment_id"]:
                raise ValueError(f"Prepared SAB case uses a different execution environment: {case}")
            for name, filename in TEMPLATE_FILES.items():
                actual_file = (run if name == "workflow.py" else case) / filename
                if hashlib.sha256(actual_file.read_bytes()).hexdigest() != check["template_hashes"][name]:
                    raise ValueError(f"Stale SAB execution template {actual_file}. Prepare a fresh case.")
            connection = {"endpoint": check["endpoint"], "prefix": check["request_id_prefix"], "scorer": str(SAB / "evaluate_attempt.py")}
            if read(case / "connection.json") != connection:
                raise ValueError(f"Prepared SAB service or scorer differs from its preflight: {case}")
            row = catalog.get_task(int(tid))
            if read(case / "selection.json")["tasks"] != [row]:
                raise ValueError(f"SAB task {tid} has a stale grading contract. Prepare a fresh case.")
            input_dir = case
            if model != read(case / "sab-inputs.json")["model"]:
                # Retain the original prepare-time input manifest alongside this model's own manifest.
                input_dir = case / "model-inputs" / hashlib.sha256(model.encode()).hexdigest()
            check["tasks"][tid]["input_sha256"] = configure_request(case, tid, model, input_dir, service_args.template_kwargs)
            service_args.run_dir = case
            runner.check_context(service_args, served, [int(tid)], input_dir)
            write(case / "served-model.json", identity)
        check["model"] = model
        check["served_identity"] = identity
        write(run / "preflight.json", check)
        jobs = run / "jobs"
        jobs.mkdir(exist_ok=False)
    gate = threading.Barrier(len(TASK_IDS))
    def solve(tid):
        dest = jobs/tid
        dest.mkdir()
        with (dest/"runner.log").open("x") as log:
            gate.wait(timeout=15)
            begin = time.monotonic_ns()
            rc = subprocess.run([sys.executable,str(run/"heavy_run.py"),"sab",tid,"--outdir",str(dest)],
                                cwd=run, stdout=log, stderr=subprocess.STDOUT).returncode
            end = time.monotonic_ns()
        return dict(start_ns=begin,end_ns=end,exit_code=rc)
    with ThreadPoolExecutor(max_workers=len(TASK_IDS)) as pool:
        states = dict(zip(TASK_IDS,pool.map(solve,TASK_IDS)))
    write(run/"exits.json",states)
    idset=set()
    for tid,item in states.items():
        data = read(jobs/tid/"task.json")
        if item["exit_code"]:
            raise RuntimeError(f"SAB task {tid} failed: {data['metadata'].get('error')}")
        events = [e for e in data["events"] if e["category"]=="model"]
        score = data["metadata"]["score"]
        grade = read(run/"sab"/tid/"tasks"/tid/"summary.json")
        assert item["exit_code"]==0 and grade["selected_grade"]["native_success"]==score and score in (0,1)
        assert sorted(e["metadata"]["attempt"] for e in events)==list(range(11))
        records = {}
        for event in events:
            md=event["metadata"]
            request_id = md["request_id"]
            assert request_id not in idset and md["prompt_tokens"]>0 and md["completion_tokens"]>0 and check["request_id_prefix"] in request_id
            idset.add(request_id)
            records[md['attempt']]=dict(request_id=request_id,input_tokens=md["prompt_tokens"],output_tokens=md["completion_tokens"],start_ns=event["start"],end_ns=event["end"])
        item.update(native_score=score, selected_attempt=grade["selected_attempt"],requests=records)
    write(run/"full-results.json",states)
    print("Verified",len(idset),"model calls; native scores",{t:s["native_score"] for t,s in states.items()},flush=True)


def cleanup(run):
    check=read(run/"preflight.json")
    if not (run/"exits.json").is_file():
        raise ValueError("Both workflow processes must exit before release")
    manifest = {}
    for tid in TASK_IDS:
        ds=run/"sab"/tid
        fs=ds/"rootfs"
        record=ds/"release.json"
        if record.is_file():
            assert not fs.exists()
            continue
        assert check["tasks"][tid]["root"]==str(fs.relative_to(run)) and fs.is_dir() and not fs.is_symlink()
        selection=next(t for t in read(ds/"selection.json")["tasks"] if str(t["instance_id"])==tid)
        retained={}
        for attempt in sorted((ds/"tasks"/tid/"attempts").iterdir()):
            if not attempt.name.isdigit():
                continue
            candidate=fs/f"candidate-{tid}-{attempt.name}"
            for product in selection["expected_outputs"]:
                src=candidate/product
                if src.is_file() and not src.is_symlink() and src.resolve().is_relative_to(candidate):
                    dst=attempt/"artifact"/Path(product).name
                    dst.parent.mkdir(exist_ok=True)
                    shutil.copyfile(src,dst)
                    retained[str(dst.relative_to(run))]=hashlib.sha256(dst.read_bytes()).hexdigest()
        shutil.rmtree(fs)
        write(record,dict(removed=str(fs.relative_to(run)),retained=retained))
    print("SAB roots released",run,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run","cleanup"))
    parser.add_argument("--model", help="Served model name for SAB (or set SAB_MODEL)")
    parser.add_argument("--directory",type=Path,required=True)
    args=parser.parse_args()
    directory=args.directory.resolve()
    if args.action == "cleanup":
        cleanup(directory)
    else:
        {"prepare":prepare, "run":execute}[args.action](directory, args.model)


if __name__ == "__main__":
    main()
