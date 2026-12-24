from pathlib import Path
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile

os.umask(0o077)
out = Path(__file__).resolve().parent
base = out.parents[2]
previous = base / "qwen36-tac-env-repair/services/gitlab"
original = Path("/tmp/tac-gitlab-sweep.OvdbGxbu")
old_work = Path((previous / "runtime-directory.txt").read_text().strip())
for port in (18086, 18087):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
if (out / "runtime-directory.txt").exists():
    raise RuntimeError("This service already has a private runtime.")
work = Path(tempfile.mkdtemp(prefix="tac-gitlab-sweep.turn30."))
(out / "runtime-directory.txt").write_text(str(work) + "\n")
for name in ("gitlab_session.py","gitlab_prepare_task.py","stop_guest.py","full-image-provenance.json"):
    shutil.copy2(previous / name, out / name)
shutil.copy2(base / "qwen36-tac-deepseek70/services/gitlab/gitlab-candidates.json",out / "gitlab-candidates.json")
stop = out / "stop_guest.py"
stop.write_text(stop.read_text().replace("tac-gitlab-sweep.envrepair.","tac-gitlab-sweep.turn30."))
session = out / "gitlab_session.py"
session.write_text(session.read_text().replace('SNAPSHOT = "tac-envrepair-clean"','SNAPSHOT = "tac-turn30-clean"'))
for name in ("full-image", "host-tools"):
    (work / name).symlink_to((original / name).resolve(),target_is_directory=True)
disk = work / "full.qcow2"
subprocess.run(["cp","--reflink=auto","--sparse=always",str(old_work / "full.qcow2"),str(disk)],check=True)
host = work / "host-tools"
env = {"PATH":"/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin","LANG":"C.UTF-8","LD_LIBRARY_PATH":str(host / "usr/lib/x86_64-linux-gnu") + ":" + str(host / "lib/x86_64-linux-gnu"),"QEMU_MODULE_DIR":str(host / "usr/lib/x86_64-linux-gnu/qemu")}
args = [str(host / "usr/bin/qemu-system-x86_64"), "-L",str(host / "usr/share/qemu"),"-bios",str(host / "usr/share/seabios/bios.bin"),"-machine","pc","-accel","tcg,thread=multi","-cpu","max","-smp","8","-m","14336","-nodefaults","-display","none","-serial","stdio","-monitor","none","-qmp","unix:"+str(work / "full-qmp.sock")+",server=on,wait=off","-no-reboot","-netdev","user,id=gitlabnet,restrict=on,hostfwd=tcp:127.0.0.1:18086-:80,hostfwd=tcp:127.0.0.1:18087-:18081","-device","virtio-net-pci,netdev=gitlabnet,romfile=","-drive","file="+str(disk)+",format=qcow2,if=virtio,cache=writeback","-kernel",str(original / "guest-root/boot/vmlinuz-virt"),"-initrd",str(original / "full-initramfs.gz"),"-append","console=ttyS0 rdinit=/init panic=-1 tsc=unstable clocksource=hpet nohz=off","-loadvm","tac-envrepair-clean"]
with (out / "full-guest-console.log").open("xb") as log:
    child = subprocess.Popen(args,env=env,start_new_session=True,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
(work / "full-controller.pid").write_text(str(child.pid)+"\n")
with (out / "preflight.log").open("xb") as log:
    subprocess.run([sys.executable,"-B",str(session),"full","ready","--wait-seconds","1050"],stdout=log,stderr=log,check=True)
with (out / "reset.log").open("xb") as log:
    subprocess.run([sys.executable,"-B",str(session),"full","reset"],stdout=log,stderr=log,check=True,timeout=160)
reg = {"endpoint":str(out / "gitlab-service.json"),"reset":[sys.executable,str(session),"full","reset"],"stop":[sys.executable,str(stop),"full"]}
pending = out / "turn30-registry.json.pending"
pending.write_text(json.dumps(reg,indent=2)+"\n")
pending.replace(out / "turn30-registry.json")
