"""Release the vLLM process started in a finished measurement directory."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time


def release(root):
    root = root.resolve()
    report = root / "service-cleanup.json"
    if report.is_file():
        return json.loads(report.read_text())
    if not (root / "run-end.json").is_file() or not (root / "metrics-final.prom").is_file():
        raise ValueError("Wait for the runners and the final metrics snapshot before releasing the service")
    pid = int((root / "serve.pid").read_text())
    proc = Path("/proc") / str(pid)
    args = (proc / "cmdline").read_bytes().decode().split("\0")
    if (proc / "cwd").resolve() != root or "serve" not in args or "serving_probe.ChatTiming" not in args:
        raise ValueError(f"PID {pid} does not belong to this measurement directory")
    host, port = args[args.index("--host") + 1], int(args[args.index("--port") + 1])
    if host != "127.0.0.1":
        raise ValueError("Expected a local dedicated service")
    gpu = (root / "gpu-initial.csv").read_text().split(",")[1].strip()
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        with socket.socket() as client:
            client.settimeout(1)
            port_closed = client.connect_ex((host, port)) != 0
        if port_closed and not proc.exists():
            break
        time.sleep(.5)
    else:
        raise TimeoutError(f"vLLM PID {pid} or port {port} still present")
    mem = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=memory.used",
                                   "--format=csv,noheader,nounits"], text=True)
    result = dict(pid=pid, port=port, port_closed=port_closed, gpu_uuid=gpu,
                  gpu_memory_used_after_mib=int(mem.strip()), checked_wall_ns=time.time_ns())
    report.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    print(json.dumps(release(parser.parse_args().run_dir)))
