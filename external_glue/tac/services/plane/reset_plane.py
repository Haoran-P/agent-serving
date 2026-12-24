"""Request and confirm a reset of the private Plane runtime before the next task."""

import fcntl
import json
from pathlib import Path
import sys
import time
import uuid


workdir = Path(sys.argv[1]).resolve()
assert workdir.parent == Path("/tmp") and workdir.name.startswith("standalone-plane.tac-five.all.")
if not (workdir / "plane-interface.json").is_file():
    raise SystemExit("The authenticated Plane service is not ready.")
lock = workdir / "reset-plane.lock"
request = workdir / "reset-plane.request"
response = workdir / "reset-plane.response"
with lock.open("w") as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    if request.exists():
        raise SystemExit("Previous Plane reset is still pending.")
    ticket = uuid.uuid4().hex
    pending = request.with_suffix(".pending")
    pending.write_text(ticket)
    pending.chmod(0o600)
    pending.replace(request)
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        try:
            result = json.loads(response.read_text())
        except (FileNotFoundError, ValueError):
            time.sleep(0.35)
            continue
        if result.get("ticket") != ticket:
            time.sleep(0.35)
            continue
        if result["status"] != "ready":
            raise SystemExit(result["error"])
        print(json.dumps(result), flush=True)
        break
    else:
        raise SystemExit("Plane original snapshot reset timed out.")
