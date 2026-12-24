"""Restore fresh, task-isolated TAC software-service snapshots."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep, monotonic
import json, os, shutil, signal, subprocess, sys, threading, urllib.request

ROOT = Path(__file__).resolve().parent
TAC = Path("/root/phr/outputs/m0-smoke/tac")
TURN30 = TAC / "qwen36-tac-turn30"
PORT = 18193
os.umask(0o077)
sys.path.insert(0, str(TAC/"qwen36-tac-env-repair"))
from runtime_alternate import NpcRuntime

stop = threading.Event()
for sig in [signal.SIGTERM, signal.SIGINT]:
    signal.signal(sig, lambda *_: stop.set())

def atomic(path, obj):
    out = path.with_suffix(".tmp")
    out.write_text(json.dumps(obj, indent=2) + "\n")
    out.replace(path)

def rocket():
    here = ROOT/"services/rocket"
    here.mkdir(parents=True, exist_ok=True)
    try:
        with NpcRuntime(here) as runtime:
            generation = runtime.reset()
            assert runtime.endpoint_path.is_file()
            atomic(here/"ready.json", {"ready":True,"reset_generation":str(generation)})
            stop.wait()
    except BaseException as error:
        atomic(here/"error.json", {"type":type(error).__name__, "message":str(error)[:500]})
        raise

def cloud():
    here = ROOT/"services/owncloud"
    here.mkdir(parents=True, exist_ok=True)
    try:
        original = TURN30/"services/owncloud"
        with TemporaryDirectory(prefix="tac-qwen-owncloud.mixed.") as temp:
            tmp = Path(temp)
            source = Path((TAC/"qwen36-tac-env-repair/temporary-path.txt").read_text().strip()) if (TAC/"qwen36-tac-env-repair/temporary-path.txt").exists() else Path("/tmp/tac-qwen-owncloud.envrepair.58etbw6f")
            if not (source/"bundle/rootfs/var/www/html/config/config.php").is_file():
                source = Path("/tmp/tac-qwen-owncloud.envrepair.58etbw6f")
            subprocess.run(["cp","-a","--reflink=auto",source/"bundle",tmp/"bundle"],check=True)
            rootfs=tmp/"bundle/rootfs"
            site=rootfs/"etc/apache2/sites-available/000-default.conf"
            import re
            site.write_text(re.sub(r"<VirtualHost (?:127\.0\.0\.1:\d+|\*:80)>","<VirtualHost 127.0.0.1:18193>",site.read_text()))
            # Only modify the private snapshot; discard generated PIDs/logs from the template.
            for rel in ["var/run/apache2/apache2.pid","var/log/apache2/access.tac-native.log","var/log/apache2/error.tac-native.log"]:
                (rootfs/rel).unlink(missing_ok=True)
            for name in ["image-provenance.json","feed-entropy.py"]:
                shutil.copyfile(original/name,here/name)
            script=(original/"start-owncloud.sh").read_text().replace("/tmp/tac-qwen-owncloud.turn30.","/tmp/tac-qwen-owncloud.mixed.")
            (here/"start-owncloud.sh").write_text(script.replace("18192","18193"))
            (here/"temporary-path.txt").write_text(f"{tmp}\n")
            with (here/"controller.log").open("w") as log:
                proc=subprocess.Popen(["bash",here/"start-owncloud.sh"],cwd=here,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    end=monotonic()+90
                    while not (here/"owncloud-controller.pid").exists() and proc.poll() is None and monotonic()<end: sleep(.4)
                    assert proc.poll() is None and (here/"status.json").exists(), "ownCloud Apache did not become ready"
                    import base64
                    req=urllib.request.Request("http://127.0.0.1:18193/remote.php/webdav/",method="PROPFIND",headers={"Host":"the-agent-company.com:8092","Depth":"0","Authorization":"Basic "+base64.b64encode(b"theagentcompany:theagentcompany").decode()})
                    with urllib.request.urlopen(req, timeout=10) as resp: assert resp.status==207
                    atomic(here/"ready.json", {"ready":True,"authenticated_webdav":207,"version":json.loads((here/"status.json").read_text())["versionstring"],"source_fixture":str(source)})
                    stop.wait()
                finally:
                    if proc.poll() is None: proc.terminate()
                    proc.wait(timeout=40)
    except BaseException as error:
        atomic(here/"error.json", {"type":type(error).__name__, "message":str(error)[:500]})
        raise

def main():
    (ROOT/"services").mkdir(exist_ok=True)
    (ROOT/"official-source").symlink_to(Path('/tmp/tac-smoke.cLUdTb/TheAgentCompany-98b68ef82a47690c316f42fddb05baafaab56851'),target_is_directory=True)
    workers=ROOT/"workers"
    workers.mkdir(exist_ok=True)
    previous=Path('/root/phr/outputs/agent_serving_slo/mixed-qwen-0p375s-20261124/tac/workers')
    for src in [*previous.glob("*.py"),previous/"local-plan.json",previous/"extended-plan.json",previous/"worker-python-paths.json"]:
        shutil.copyfile(src,workers/src.name)
    atomic(ROOT/"services/worker-registry.json",{"rocketchat":{"endpoint":str(ROOT/"services/rocket/rocket-runtime/endpoint.json")},"owncloud":{"port":18193,"version":"10.0.10","fixture":"official OCI"}})
    (ROOT/"controller.pid").write_text(str(os.getpid())+"\n")
    with ThreadPoolExecutor(2) as pool:
        running=[pool.submit(f) for f in (rocket,cloud)]
        while not stop.is_set():
            if all(f.done() for f in running):break
            stop.wait(.5)
    for f in running: f.result()

if __name__=="__main__": main()
