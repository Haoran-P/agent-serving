"""Stage an independent copy of the cached official Plane stack and restore its original seed."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time

os.umask(0o077)
RUN = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
OLD = RUN.parent / "qwen36-tac-deepseek70/services/plane"
CACHED = Path((OLD / "temporary-path.txt").read_text().strip())
PORTS = (15433, 16381, 18880, 18881, 18882)
for port in PORTS:
    with socket.socket() as check:
        check.bind(("127.0.0.1", port))

dest = Path(tempfile.mkdtemp(prefix="standalone-plane.tac-five.all.turn30."))
(OUT / "temporary-path.txt").write_text(str(dest) + "\n")
for name in ("launch_exact.py", "reset_plane.py", "stop_plane.py", "tac-original-core-image-provenance.json", "tac-original-seed-provenance.json"):
    shutil.copy2(OLD / name, OUT / name)
stop = OUT / "stop_plane.py"
stop.write_text(stop.read_text().replace("all.retry70.", "all.turn30.").replace("plane-retry70-cleanup", "plane-turn30-cleanup"))
shutil.copy2(CACHED / "tac-plane-original.env", dest / "tac-plane-original.env")
exact = dest / "exact"
exact.mkdir()
for asset in json.loads((OUT / "tac-original-seed-provenance.json").read_text())["assets"]:
    seed = CACHED / "exact" / asset["name"]
    if "sha256:" + hashlib.sha256(seed.read_bytes()).hexdigest() != asset["sha256"]:
        raise RuntimeError("Cached Plane seed did not match official digest")
    (exact / asset["name"]).symlink_to(seed.resolve())
for key in ("db","cache","backend","web","proxy"):
    group = "ui" if key in ("web","proxy") else "exact"
    source = CACHED / group / key / "rootfs"
    target = dest / group / key
    target.mkdir(parents=True)
    subprocess.run(["cp","-a","--reflink=auto",str(source),str(target / "rootfs")],check=True)
for component, rel in (("db", "var/lib/postgresql/data"),("cache", "data")):
    # Only the independent clone is renamed. The supervisor unpacks its verified archive.
    path = exact / component / "rootfs" / rel
    path.rename(exact / component / "prior-copy")

proxy_fs = dest / "ui/proxy/rootfs"
(proxy_fs / "tmp/tac-plane-loopback-nginx.conf").chmod(0o644)
for log in ("access.log","error.log"):
    path = proxy_fs / "var/log/nginx" / log
    path.unlink(missing_ok=True)
    path.touch(mode=0o600)
    os.chown(path,101,101)

ids = {}
def start(name, argv, env):
    with (OUT / (name + ".log")).open("wb") as out:
        child = subprocess.Popen(argv, env=env, start_new_session=True, stdin=subprocess.DEVNULL, stdout=out, stderr=out)
    stat = Path(f"/proc/{child.pid}/stat").read_text().rsplit(") ",1)[1].split()
    ids[name] = {"pid":child.pid, "session":int(stat[3]), "start_ticks":int(stat[19])}
    (OUT / "plane-process-identities.json").write_text(json.dumps(ids))
    return child
env = {"PATH":"/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin","LANG":"C.UTF-8","HOME":"/tmp"}
controller = start("controller",[sys.executable,str(OUT / "launch_exact.py")],env)
web = start("plane-web",["/usr/sbin/chroot","--userspec=65534:65534",str(dest / "ui/web/rootfs"),"/usr/local/bin/node","/app/web/server.js"],{**env,"PORT":"18882","HOSTNAME":"127.0.0.1","NODE_ENV":"production","NEXT_TELEMETRY_DISABLED":"1"})
proxy = start("plane-proxy",["/usr/sbin/chroot","--userspec=101:101",str(dest / "ui/proxy/rootfs"),"/usr/sbin/nginx","-c","/tmp/tac-plane-loopback-nginx.conf","-g","daemon off;"],env)
try:
    for _ in range(180):
        if any(p.poll() is not None for p in (controller,web,proxy)):
            raise RuntimeError("A Plane service exited. See the private service logs.")
        endpoint = dest / "plane-interface.json"
        if endpoint.exists():
            try:
                for port in PORTS:
                    with socket.create_connection(("127.0.0.1",port),timeout=1):
                        pass
            except OSError:
                time.sleep(1)
                continue
            state = json.loads(endpoint.read_text())
            state.update(browser_port=18880, native_app_session=True)
            pending = endpoint.with_suffix(".pending")
            pending.write_text(json.dumps(state))
            pending.replace(endpoint)
            registry = {"endpoint":str(endpoint),"reset":[sys.executable,str(OUT/"reset_plane.py"),str(dest)],"stop":[sys.executable,str(stop)]}
            (OUT/"registry.json").write_text(json.dumps(registry,indent=2))
            print(json.dumps(registry),flush=True)
            break
        time.sleep(1)
    else:
        raise RuntimeError("Readiness timed out")
except BaseException:
    subprocess.run([sys.executable,str(stop)],check=False)
    raise
