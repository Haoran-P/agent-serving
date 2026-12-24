"""Keep private TAC Plane requests below its original shared API-key limit."""

import fcntl
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit


POINTER = Path(__file__).resolve().parent.parent / "qwen36-all-plane" / "temporary-path.txt"
WINDOW_SECONDS = 60.0
REQUESTS_PER_WINDOW = 48


def pace_plane_v1(port, path, *, state_dir=None):
    """Reserve one timed request, sharing records across scorer and tool processes."""

    if not urlsplit(path).path.startswith("/api/v1/"):
        return
    state_dir = Path(state_dir) if state_dir is not None else Path(POINTER.read_text().strip())
    if not state_dir.is_dir() or state_dir.stat().st_mode & 0o077:
        raise RuntimeError("Plane request pacing requires the private runtime directory.")
    ledger = state_dir / f"plane-v1-{int(port)}.pacing.json"
    while True:
        fd = os.open(ledger, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "r+", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            data = handle.read()
            recent = json.loads(data) if data else []
            moment = time.monotonic()
            recent = [entry for entry in recent if moment - WINDOW_SECONDS < entry <= moment]
            if len(recent) < REQUESTS_PER_WINDOW:
                handle.seek(0)
                handle.truncate()
                json.dump([*recent, moment], handle)
                handle.flush()
                return
            delay = recent[0] + WINDOW_SECONDS - moment + 0.03
        time.sleep(max(0.03, delay))
