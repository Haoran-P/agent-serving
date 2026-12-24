"""Stop this private Plane supervisor and its loopback UI listeners."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
from socket import create_connection
from time import monotonic, sleep

OUT = Path(__file__).resolve().parent
WORK = Path((OUT / "temporary-path.txt").read_text().strip())
PORTS = (15433, 16381, 18880, 18881, 18882)


def process_identity(pid):
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(") ", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    if fields[0] == "Z":
        return None
    return {"pid": pid, "session": int(fields[3]), "start_ticks": int(fields[19])}


def signal_owned(identity, signum):
    if not identity or process_identity(identity["pid"]) != identity:
        return
    try:
        with_pidfd = os.pidfd_open(identity["pid"])
    except ProcessLookupError:
        return
    try:
        if process_identity(identity["pid"]) == identity:
            signal.pidfd_send_signal(with_pidfd, signum)
    finally:
        os.close(with_pidfd)


def port_open(port):
    try:
        with create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def stop():
    if WORK.parent != Path("/tmp") or not WORK.name.startswith("standalone-plane.tac-five.all.turn30.") or WORK.is_symlink():
        raise RuntimeError("Unexpected private Plane runtime directory.")
    processes = json.loads((OUT / "plane-process-identities.json").read_text())
    before = {str(port): port_open(port) for port in PORTS}
    (WORK / "stop-plane").touch(mode=0o600, exist_ok=True)
    signal_owned(processes["plane-proxy"], signal.SIGQUIT)
    signal_owned(processes["plane-web"], signal.SIGTERM)
    signal_owned(processes["controller"], signal.SIGTERM)

    deadline = monotonic() + 30
    after = {str(port): port_open(port) for port in PORTS}
    while any(after.values()) and monotonic() < deadline:
        sleep(0.4)
        after = {str(port): port_open(port) for port in PORTS}
    if any(after.values()):
        raise RuntimeError(f"Plane listeners still open after scoped shutdown: {after}")
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "loopback_listening_before": before,
        "loopback_listening_after": after,
        "endpoint_retired": not (WORK / "plane-interface.json").exists(),
    }
    if not report["endpoint_retired"]:
        raise RuntimeError("Plane supervisor did not retire its private endpoint.")
    stage = OUT / "plane-turn30-cleanup.pending"
    stage.write_text(json.dumps(report, indent=2) + "\n")
    stage.replace(OUT / "plane-turn30-cleanup.json")
    print(json.dumps(report))


if __name__ == "__main__":
    stop()
