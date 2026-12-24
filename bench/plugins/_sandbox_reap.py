"""Per-workdir sandbox UID allocation and host-side `/proc` process reaping helpers."""
from __future__ import annotations

from collections.abc import Callable
import hashlib
import os
from pathlib import Path
import re
import signal

_SEQ_WORKDIR_RE = re.compile(r"^seq_(\d+)$")

SWE_UID_MIN = 24000
SWE_UID_SPAN = 5000  # [24000, 28999]

SAB_UID_BASE_MIN = 30000
SAB_UID_BLOCKS = 900
SAB_UID_STRIDE = 32  # [30000, 58768], each block covers [base, base + 31]


def _allocate_swe_uid(workdir: Path) -> int:
    """Deterministically assign an unprivileged SWE sandbox UID in `[24000, 28999]`."""
    raw_path = Path(workdir)
    resolved = raw_path.resolve()
    match = _SEQ_WORKDIR_RE.match(resolved.name) or _SEQ_WORKDIR_RE.match(raw_path.name)
    if match is not None:
        return SWE_UID_MIN + ((int(match.group(1)) - 1) % SWE_UID_SPAN)
    digest_int = int.from_bytes(
        hashlib.sha256(str(resolved).encode("utf-8")).digest(),
        "big",
    )
    return SWE_UID_MIN + (digest_int % SWE_UID_SPAN)


def _allocate_sab_uid_base(workdir: Path) -> int:
    """Deterministically assign a 32-UID block base in `[30000, 58768]` for a SAB workdir."""
    raw_path = Path(workdir)
    resolved = raw_path.resolve()
    match = _SEQ_WORKDIR_RE.match(resolved.name) or _SEQ_WORKDIR_RE.match(raw_path.name)
    if match is not None:
        return SAB_UID_BASE_MIN + ((int(match.group(1)) - 1) % SAB_UID_BLOCKS) * SAB_UID_STRIDE
    digest_int = int.from_bytes(
        hashlib.sha256(str(resolved).encode("utf-8")).digest(),
        "big",
    )
    return SAB_UID_BASE_MIN + (digest_int % SAB_UID_BLOCKS) * SAB_UID_STRIDE


def _kill_processes_by_uid(
    uids: set[int],
    *,
    proc_root: Path = Path("/proc"),
    kill_fn: Callable[[int, int], None] = os.kill,
) -> int:
    """Scan `/proc/<pid>/status` and SIGKILL numeric PIDs whose real/effective/saved UID is in `uids`."""
    if not uids:
        return 0
    protected = {0, os.getuid(), os.geteuid()}
    target_uids = {int(u) for u in uids if int(u) >= 1000 and int(u) not in protected}
    if not target_uids or not proc_root.is_dir():
        return 0

    self_pid = os.getpid()
    killed_pids: set[int] = set()

    # Up to two passes so newly cloned threads/children racing the first scan are also reaped.
    for _ in range(2):
        pass_found = False
        try:
            entries = list(os.scandir(proc_root))
        except OSError:
            break

        for entry in entries:
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid <= 1 or pid == self_pid:
                continue
            status_path = Path(entry.path) / "status"
            try:
                status_text = status_path.read_text(encoding="utf-8", errors="replace")
            except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
                continue

            matched = False
            for line in status_text.splitlines():
                if line.startswith("Uid:"):
                    parts = line.split()
                    try:
                        proc_uids = {int(x) for x in parts[1:4]}
                    except ValueError:
                        proc_uids = set()
                    if proc_uids & target_uids:
                        matched = True
                    break

            if matched:
                pass_found = True
                try:
                    kill_fn(pid, signal.SIGKILL)
                    killed_pids.add(pid)
                except (ProcessLookupError, PermissionError, OSError):
                    pass

        if not pass_found:
            break

    return len(killed_pids)


__all__ = [
    "SAB_UID_BASE_MIN",
    "SAB_UID_BLOCKS",
    "SAB_UID_STRIDE",
    "SWE_UID_MIN",
    "SWE_UID_SPAN",
    "_allocate_sab_uid_base",
    "_allocate_swe_uid",
    "_kill_processes_by_uid",
]
