#!/usr/bin/env python3
"""Run a command in a prepared SWE image (dual-mode: root chroot or rootless proot)."""
import ctypes
import os
from pathlib import Path
import resource
import sys

root, uid, command = sys.argv[1], int(sys.argv[2]), sys.argv[3]
root_path = Path(root)

env = {
    "PATH": "/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/bin:/usr/bin:/bin",
    "HOME": "/home/swe-agent",
    "USER": "swe-agent",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "TERM": "dumb",
    "NO_COLOR": "1",
    "PY_COLORS": "0",
    "PAGER": "cat",
    "PYTHONHASHSEED": "0",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONUNBUFFERED": "1",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "PIP_INDEX_URL": "https://pypi.tuna.tsinghua.edu.cn/simple",
    "NO_PROXY": "*",
    "no_proxy": "*",
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "safe.directory",
    "GIT_CONFIG_VALUE_0": "/testbed",
    "GIT_AUTHOR_DATE": "1767225600 +0000",
    "GIT_COMMITTER_DATE": "1767225600 +0000",
    "GIT_AUTHOR_NAME": "swe-agent",
    "GIT_AUTHOR_EMAIL": "swe-agent@local",
    "GIT_COMMITTER_NAME": "swe-agent",
    "GIT_COMMITTER_EMAIL": "swe-agent@local",
}

if list(root_path.glob("opt/miniconda3/envs/testbed/lib/python*/site-packages/pytest_rerunfailures*")):
    env["PYTEST_ADDOPTS"] = "-p no:rerunfailures"

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

# L2a+ deterministic tempfile PRNG seeding via sitecustomize.py (pure runtime PRNG seed; zero stdout rewriting)
_SWE_DET_HOOK_DIR = root_path / "etc/swe_det_hook"
_SWE_SITECUSTOMIZE_SRC = """# Auto-injected pure runtime determinism hook (PRNG seeding only; zero stdout rewriting)
import os as _os
import random as _random
import tempfile as _tempfile

try:
    def _det_tempfile_rng(self):
        cur_pid = _os.getpid()
        if cur_pid != getattr(self, "_rng_pid", None):
            self._rng = _random.Random(0)
            self._rng_pid = cur_pid
        return self._rng

    _tempfile._RandomNameSequence.rng = property(_det_tempfile_rng)
except Exception:
    pass
"""
try:
    _SWE_DET_HOOK_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(_SWE_DET_HOOK_DIR, 0o755)
    _sc_path = _SWE_DET_HOOK_DIR / "sitecustomize.py"
    if not _sc_path.is_file():
        _sc_path.write_text(_SWE_SITECUSTOMIZE_SRC, encoding="utf-8")
    os.chmod(_sc_path, 0o644)
    env["PYTHONPATH"] = "/etc/swe_det_hook"
except Exception:
    pass

# L2a+ deterministic execution hardening (disable ASLR + single-core pinning; zero output rewriting)
try:
    _det_libc = ctypes.CDLL(None, use_errno=True)
    _det_libc.personality.argtypes = [ctypes.c_ulong]
    _det_libc.personality.restype = ctypes.c_int
    _cur_pers = _det_libc.personality(0xFFFFFFFF)
    if _cur_pers >= 0:
        _det_libc.personality(_cur_pers | 0x0040000)  # ADDR_NO_RANDOMIZE
except Exception:
    pass

try:
    if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        _avail_cpus = sorted(os.sched_getaffinity(0))
        if _avail_cpus:
            _core_env = os.environ.get("BENCH_SWE_CORE_ID", "").strip()
            if _core_env and _core_env.lstrip("-").isdigit():
                _req_cpu = int(_core_env)
                _target_cpu = _req_cpu if _req_cpu in _avail_cpus else _avail_cpus[_req_cpu % len(_avail_cpus)]
            else:
                _target_cpu = _avail_cpus[uid % len(_avail_cpus)]
            os.sched_setaffinity(0, {_target_cpu})
except Exception:
    pass

if os.geteuid() == 0 and os.environ.get("BENCH_FORCE_PROOT") != "1":
    libc = ctypes.CDLL(None, use_errno=True)
    os.chroot(root)
    os.chdir("/testbed")
    for cap in range(41):
        libc.prctl(24, cap, 0, 0, 0)
    if libc.prctl(38, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS")
    os.setgroups([])
    os.setgid(uid)
    os.setuid(uid)
    resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))
    os.execve("/bin/bash", ["bash", "--noprofile", "--norc", "-c", command], env)
else:
    # Rootless mode: do NOT set RLIMIT_NPROC (shared across uid on host!).
    proot_bin = os.environ.get("BENCH_PROOT_BIN") or str(
        Path(os.environ.get("BENCH_HOME", "/root/phr")) / "bin/proot"
    )
    proot_tmp = Path(os.environ.get("PROOT_TMP_DIR", f"/dev/shm/proot_tmp_{os.getuid()}"))
    proot_tmp.mkdir(parents=True, exist_ok=True)
    private_shm = Path(f"/dev/shm/swe_shm_{os.getuid()}_{uid}")
    private_shm.mkdir(parents=True, exist_ok=True)

    for rel in ("proc", "dev", "dev/shm", "tmp"):
        (root_path / rel).mkdir(parents=True, exist_ok=True)

    env["PROOT_TMP_DIR"] = str(proot_tmp)
    env["PROOT_NO_SECCOMP"] = "1"
    os.execve(
        proot_bin,
        [
            proot_bin,
            "-i",
            f"{uid}:{uid}",
            "-b",
            "/dev/null:/dev/null",
            "-b",
            "/dev/zero:/dev/zero",
            "-b",
            "/dev/urandom:/dev/urandom",
            "-b",
            "/dev/random:/dev/random",
            "-b",
            "/proc:/proc",
            "-b",
            f"{private_shm}:/dev/shm",
            "-r",
            str(root),
            "-w",
            "/testbed",
            "/bin/bash",
            "--noprofile",
            "--norc",
            "-c",
            command,
        ],
        env,
    )
