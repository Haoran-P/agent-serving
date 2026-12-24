"""Prepare and run instrumented native SWE, SAB, and TAC single-task jobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import shutil
import sys

BASE = Path(__file__).resolve().parents[2]
CROSS = BASE / "cross-family-cobatch-20261124"
FAMILIES = ("swe", "sab", "tac")
DEFAULT_TASK = {"swe": "astropy__astropy-12907", "sab": "45", "tac": "ds-find-meeting-spreadsheet"}

def read(path):
    return json.loads(path.read_text())

def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n")
    tmp.replace(path)

def load(name, src):
    spec = importlib.util.spec_from_file_location(name, src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def drivers(root, family, task):
    if family == "swe":
        driver = load("single_swe", CROSS/"swe_case.py")
        driver.ROOT = root
        driver.TASK = task
        driver.native.ROOT = root
        driver.native.SWE = root/"swe"
        driver.native.TASKS = (task,)
    elif family == "sab":
        driver = load("single_sab", Path(__file__).with_name("sab_adapter.py"))
        driver.TASK_IDS = (task,)
    else:
        driver = load("single_tac", CROSS/"sab_tac_case.py")
        driver.ROOT = root
        driver.BASE = BASE
        driver.TAC = task
    return driver

def prepare(root, family, task, model=None):
    driver = drivers(root,family,task)
    if family=="swe":
        driver.native.prepare()
    elif family=="sab":
        driver.prepare(root/"sab-one", model)
    else:
        # The pinned native tool/score service uses a private ownCloud snapshot.
        if task != "ds-find-meeting-spreadsheet":
            raise ValueError("This TAC fixture provides ds-find-meeting-spreadsheet.")
        primary=root/"tac"/"primary"
        primary.mkdir(parents=True)
        shutil.copy2(CROSS/"tac/primary/prepare_services.py", primary/"prepare_services.py")
        (root/"tac_run.py").write_text(
            "from pathlib import Path\nimport os, runpy, sys\n"
            "root = Path(__file__).resolve().parent\n"
            "os.environ.update(TAC_OC_USER='theagentcompany', TAC_OC_PASSWORD='theagentcompany', "
            "OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')\n"
            "sys.argv.extend(['--worker', 'local_worker', '--worker-dir', str(root/'tac/primary/workers'), '--port', '18120'])\n"
            f"runpy.run_path({str(Path(__file__).with_name('tac_worker_probe.py'))!r}, run_name='__main__')\n"
        )
        driver.prepare_tac()

def run(root,family,task,model=None):
    from heavy_probes import record
    driver=drivers(root,family,task)
    if family=="swe":
        driver.run()
    elif family=="sab":
        driver.execute(root/"sab-one", model)
    else:
        driver.run_tac()
    save(root/(family+"-result.json"),record(root,family,task))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","run","normalize","cleanup"])
    p.add_argument("family",nargs="?",choices=FAMILIES)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--task",help="Override the default fixture for one family.")
    p.add_argument("--model", help="Served SAB model name (or set SAB_MODEL)")
    args=p.parse_args()
    if args.model and (args.family not in (None, "sab") or args.action not in ("prepare", "run")):
        p.error("--model only applies to SAB prepare/run")
    if args.task and not args.family:
        p.error("--task requires a family")
    if args.action in {"normalize","run"} and not args.family:
        p.error("run or normalize requires a family")
    root=args.run_dir.resolve()
    def one(family):
        task=args.task or DEFAULT_TASK[family]
        if args.action=="prepare":
            return prepare(root,family,task,args.model)
        if args.action=="run":
            return run(root,family,task,args.model)
        if args.action=="normalize":
            from heavy_probes import record
            save(root/(family+"-result.json"),record(root,family,task))
        else:
            driver=drivers(root,family,task)
            if family=="swe":
                driver.native.cleanup()
            elif family=="sab":
                driver.cleanup(root/"sab-one")
            else:
                driver.cleanup_tac()
    if args.family:
        one(args.family)
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(one,FAMILIES))
    if args.action=="prepare" and not args.family:
        save(root/"heavy-preflight.json",DEFAULT_TASK)

if __name__=="__main__":
    main()
