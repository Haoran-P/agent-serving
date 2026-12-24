"""Stop the selected TAC sweep GitLab VM and retire its private endpoint."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
from time import monotonic, sleep

from gitlab_session import ENDPOINT, OUTPUT, PORTS, WORK, atomic_json


def owned_emulators(mode):
    return [int(entry.name) for entry in Path("/proc").glob("[0-9]*") if owned_emulator(int(entry.name),mode)]


def owned_emulator(pid, mode):
    target = b"file=" + os.fsencode(WORK / f"{mode}.qcow2")
    try:
        args=(Path("/proc")/str(pid)/"cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return (bool(args) and os.path.basename(args[0])==b"qemu-system-x86_64"
            and any(arg.split(b",",1)[0]==target for arg in args))


def owns_listener(pid, port):
    address=f"0100007F:{port:04X}"
    matches={f"socket:[{f[9]}]" for row in Path("/proc/net/tcp").read_text().splitlines()[1:]
             if (f:=row.split())[1]==address and f[3]=="0A"}
    for fd in (Path("/proc")/str(pid)/"fd").glob("*"):
        try:
            if str(fd.readlink()) in matches:
                return True
        except OSError:
            continue
    return False


def terminate_owned(pid,mode):
    try:
        handle=os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        if owned_emulator(pid,mode):
            signal.pidfd_send_signal(handle,signal.SIGTERM)
    except ProcessLookupError:
        pass
    finally:
        os.close(handle)


def port_open(port):
    with socket.socket() as client:
        client.settimeout(1)
        return client.connect_ex(("127.0.0.1", port)) == 0


def wait(mode, seconds):
    deadline = monotonic() + seconds
    remaining = owned_emulators(mode)
    while remaining and monotonic() < deadline:
        sleep(2)
        remaining = owned_emulators(mode)
    return remaining


def stop(mode):
    if WORK.parent != Path("/tmp") or not WORK.name.startswith("tac-gitlab-sweep.turn30.") or WORK.is_symlink():
        raise RuntimeError("Unexpected TAC sweep runtime path.")
    control_port = PORTS[mode] + 1
    private = WORK / f"{mode}-bootstrap-credentials.json"
    if any(owns_listener(pid,control_port) for pid in owned_emulators(mode)) and private.is_file():
        try:
            with socket.create_connection(("127.0.0.1", control_port), timeout=4) as client:
                token = json.loads(private.read_text())["stop-token"]
                client.sendall(token.encode() + b"\n")
                client.shutdown(socket.SHUT_WR)
        except OSError:
            pass
    remaining = wait(mode, 65)
    for pid in remaining:
        terminate_owned(pid,mode)
    if wait(mode, 25) or any(port_open(port) for port in (PORTS[mode], control_port)):
        raise RuntimeError("Test VM shutdown or loopback port closure could not be verified.")
    (OUTPUT / ENDPOINT[mode]).unlink(missing_ok=True)
    private.unlink(missing_ok=True)
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode, "closed_ports": [PORTS[mode], control_port], "endpoint_retired": True,
    }
    atomic_json(OUTPUT / f"{mode}-cleanup-verification.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=tuple(PORTS))
    stop(parser.parse_args().mode)
