"""Zero-runtime-CPU static lock guard enforced in Python L1 before launching any GPU engine.

Prevents accidental bypassing of `bin/benchctl run` (whole-node exclusive lock) or `EDIT.lock`,
and physically blocks execution on the excluded 8-GPU node `nscc4` (`deeplearni-4125031`).
"""
from __future__ import annotations

import os
from pathlib import Path
import socket
from typing import Any, Mapping

DEFAULT_COLD_ROOT = Path("/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving")
BENCHCTL_BIN = DEFAULT_COLD_ROOT / "bin" / "benchctl"

SVC_TO_ALIAS: dict[str, str] = {
    "deeplearni-11121657": "nscc",
    "deeplearni-114342": "nscc2",
    "deeplearni-12122927": "nscc3",
    "deeplearni-11121824": "nscc5",
    "deeplearni-14144424": "nscc6",
    "deeplearni-14125335": "nscc7",
    "deeplearni-141255089v5": "nscc8",
    "deeplearni-1415152": "nscc9",
}
EXCLUDED_SVC_HOSTS: set[str] = {
    "deeplearni-4125031",  # nscc4 (8-GPU node strictly outside project scope)
}


def _parse_meta_env(meta_file: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    if not meta_file.is_file():
        return result
    for raw_line in meta_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
            v = v[1:-1]
        result[k.strip()] = v
    return result


def _get_ancestor_pids(start_pid: int, *, max_depth: int = 40) -> set[int]:
    """Walk Linux `/proc/<pid>/stat` parent chain in <0.2ms with zero subprocess spawns."""
    ancestors: set[int] = set()
    cur = int(start_pid)
    for _ in range(max_depth):
        if cur <= 0 or cur in ancestors:
            break
        ancestors.add(cur)
        stat_path = Path(f"/proc/{cur}/stat")
        if not stat_path.is_file():
            break
        try:
            content = stat_path.read_text(encoding="utf-8", errors="replace")
            # Field 2 `(comm)` may contain spaces/parens; split after the final `)`.
            after_comm = content.rsplit(")", 1)[1].split()
            ppid = int(after_comm[1])
        except Exception:
            break
        if ppid <= 1 or ppid == cur:
            break
        cur = ppid
    return ancestors


def _load_extra_node_aliases(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Load optional extra registered cluster nodes (e.g., future 8xH100 pool) without ever allowing nscc4."""
    eff_env = os.environ if env is None else env
    extra: dict[str, str] = {}
    cold_root = Path(eff_env.get("BENCH_COLD_ROOT") or str(DEFAULT_COLD_ROOT))
    conf = cold_root / "locks" / "extra_nodes.conf"
    if conf.is_file():
        for raw in conf.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            svc_k, al_v = [x.strip() for x in line.split("=", 1)]
            if svc_k and al_v and svc_k not in EXCLUDED_SVC_HOSTS:
                extra[svc_k] = al_v
    raw_env = (eff_env.get("BENCH_EXTRA_NODE_ALIASES") or "").strip()
    if raw_env:
        for item in raw_env.split(","):
            item = item.strip()
            if "=" in item:
                svc_k, al_v = [x.strip() for x in item.split("=", 1)]
                if svc_k and al_v and svc_k not in EXCLUDED_SVC_HOSTS:
                    extra[svc_k] = al_v
    return extra


def resolve_nscc_node_alias(
    hostname: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Resolve current container hostname to active node alias, raise on nscc4, or None off-cluster."""
    host = (hostname or socket.gethostname() or "").strip()
    svc = host.rsplit("-", 1)[0] if "-" in host else host
    if svc in EXCLUDED_SVC_HOSTS or host.startswith("deeplearni-4125031"):
        raise RuntimeError(
            f"[LOCK-GUARD] Refusing to execute on excluded 8-GPU node {host!r} (nscc4). "
            "Project boundary is strictly active A800 nodes (plus registered H100 pool nodes)."
        )
    if svc in SVC_TO_ALIAS:
        return SVC_TO_ALIAS[svc]
    return _load_extra_node_aliases(env).get(svc)


def verify_cluster_execution_lock(
    *,
    locks_dir: Path | None = None,
    hostname: str | None = None,
    pid: int | None = None,
    ancestor_pids: set[int] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Verify whole-node `NODE_<node>.lock` ownership & `EDIT.lock` exclusion in <1ms before engine launch."""
    eff_env = os.environ if env is None else env
    alias = resolve_nscc_node_alias(hostname, env=eff_env)
    if alias is None:
        return {"enforced": False, "reason": "non_nscc_host"}

    cold_root = Path(eff_env.get("BENCH_COLD_ROOT") or str(DEFAULT_COLD_ROOT))
    eff_locks_dir = locks_dir if locks_dir is not None else (cold_root / "locks")
    bench_user = (eff_env.get("BENCH_USER") or "").strip()
    cur_pid = os.getpid() if pid is None else int(pid)

    # 1) Block execution if another user holds global EDIT.lock
    edit_lock_dir = eff_locks_dir / "EDIT.lock"
    if edit_lock_dir.is_dir():
        e_meta = _parse_meta_env(edit_lock_dir / "meta.env")
        e_user = e_meta.get("LOCK_USER", "unknown")
        e_reason = e_meta.get("LOCK_REASON", "")
        if not bench_user or bench_user != e_user:
            raise RuntimeError(
                f"[LOCK-GUARD] Global EDIT.lock is currently held by {e_user!r} (reason: {e_reason!r}). "
                "Refusing to launch GPU engine while L1 codebase is under maintenance."
            )

    # 2) Require active NODE_<alias>.lock whose LOCK_PID is an ancestor of this process
    node_lock_dir = eff_locks_dir / f"NODE_{alias}.lock"
    meta_file = node_lock_dir / "meta.env"
    if not meta_file.is_file():
        raise RuntimeError(
            f"[LOCK-GUARD] Node '{alias}' does NOT hold an active whole-node lock ({node_lock_dir}). "
            "Direct bare execution is prohibited to prevent multi-user GPU/CPU contention. "
            f"Launch via: {BENCHCTL_BIN} run --by <user> --desc '...' -- <cmd...>"
        )

    n_meta = _parse_meta_env(meta_file)
    eff_host = (hostname or socket.gethostname() or "").strip()
    lock_pod_host = n_meta.get("LOCK_POD_HOST", "").strip()
    if lock_pod_host and eff_host and lock_pod_host != eff_host:
        raise RuntimeError(
            f"[LOCK-GUARD] Stale NODE_{alias}.lock: LOCK_POD_HOST={lock_pod_host!r} "
            f"does not match current host {eff_host!r} (possible pod recreate)."
        )
    lock_user = n_meta.get("LOCK_USER", "").strip()
    lock_pid_raw = n_meta.get("LOCK_PID", "").strip()
    try:
        lock_pid = int(lock_pid_raw)
    except ValueError as exc:
        raise RuntimeError(
            f"[LOCK-GUARD] Malformed LOCK_PID={lock_pid_raw!r} in {meta_file}."
        ) from exc

    ancestors = _get_ancestor_pids(cur_pid) if ancestor_pids is None else set(ancestor_pids)
    if lock_pid not in ancestors:
        raise RuntimeError(
            f"[LOCK-GUARD] Node '{alias}' is exclusively locked by user={lock_user!r} (lock_pid={lock_pid}), "
            f"which is NOT an ancestor of current process (pid={cur_pid}). "
            "Do not bypass benchctl or launch jobs onto another user's locked node!"
        )

    if lock_user and bench_user and bench_user != lock_user:
        raise RuntimeError(
            f"[LOCK-GUARD] BENCH_USER={bench_user!r} does not match NODE_{alias}.lock owner {lock_user!r}."
        )

    return {
        "enforced": True,
        "node": alias,
        "lock_user": lock_user,
        "lock_pid": lock_pid,
        "pid": cur_pid,
    }
