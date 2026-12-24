"""Rootless SAB sandbox launcher using proot + unprivileged seccomp + in-process runpy (no post-seccomp execve)."""
import ctypes
import errno
import os
from pathlib import Path
import resource
import runpy
import shutil
import sys

SAMPLES = Path("/usr/share/sab-geodata")
SALEM = "salem-sample-data-454bf696324000d198f574a1bf5bc56e3e489051"
OGGM = "oggm-sample-data-e6da53aea8438a06d7702769e73fe5df8ab0d669"


def configure_host_side(host_home: Path) -> None:
    host_home.mkdir(parents=True, exist_ok=True)
    (host_home / ".config/matplotlib").mkdir(parents=True, exist_ok=True)
    for cache, name in ((".salem_cache", SALEM), (".salem_cache", SALEM + ".zip"), (".oggm", OGGM)):
        parent = host_home / cache
        parent.mkdir(exist_ok=True)
        link = parent / name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(SAMPLES / name)
    cfg = host_home / ".oggm_config"
    if not cfg.exists():
        cfg.write_text(
            "dl_cache_dir = ~/OGGM/download_cache\ndl_cache_readonly = False\n"
            "tmp_dir = ~/OGGM/tmp\nrgi_dir = ~/OGGM/rgi\ntest_dir = ~/OGGM/tests\nhas_internet = False\n",
            encoding="utf-8",
        )


if len(sys.argv) >= 2 and sys.argv[1] == "--inside-proot":
    cwd, uid, filename = sys.argv[2], int(sys.argv[3]), sys.argv[4]
    os.environ.pop("PROOT_TMP_DIR", None)
    os.environ.pop("PROOT_NO_SECCOMP", None)

    libc = ctypes.CDLL(None, use_errno=True)
    _sec_so = Path(f"{cwd.rstrip('/')}/_libseccomp.so.2")
    seccomp = ctypes.CDLL(str(_sec_so) if _sec_so.is_file() else "libseccomp.so.2")
    _sec_so.unlink(missing_ok=True)
    Path(f"{cwd.rstrip('/')}/_sab_proot_entry.py").unlink(missing_ok=True)

    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_attr_set.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]

    class SyscallArg(ctypes.Structure):
        _fields_ = [
            ("arg", ctypes.c_uint),
            ("op", ctypes.c_int),
            ("mask", ctypes.c_uint64),
            ("value", ctypes.c_uint64),
        ]

    seccomp.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(SyscallArg),
    ]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]

    if libc.prctl(38, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")

    for kind, limit in (
        (resource.RLIMIT_AS, 6 * 2**30),
        (resource.RLIMIT_FSIZE, 128 * 2**20),
        (resource.RLIMIT_CPU, 90),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_NOFILE, 256),
    ):
        resource.setrlimit(kind, (limit, limit))

    context = seccomp.seccomp_init(0x7FFF0000)
    if not context:
        raise RuntimeError("seccomp initialization failed")
    try:
        # Avoid SIGSYS (31) if ptrace cancels/rewrites syscall numbers: return ENOSYS on badarch
        seccomp.seccomp_attr_set(context, 2, 0x00050000 | errno.ENOSYS)
        for name in (
            "socket",
            "connect",
            "socketcall",
            "io_uring_setup",
            "fork",
            "vfork",
            "unshare",
            "setns",
            "ptrace",
            "kill",
            "tkill",
            "tgkill",
            "pidfd_send_signal",
        ):
            syscall = seccomp.seccomp_syscall_resolve_name(name.encode())
            if syscall == -1 or seccomp.seccomp_rule_add(context, 0x00050000 | errno.EPERM, syscall, 0):
                raise RuntimeError(f"Could not block syscall {name}")
        clone3 = seccomp.seccomp_syscall_resolve_name(b"clone3")
        if seccomp.seccomp_rule_add(context, 0x00050000 | errno.ENOSYS, clone3, 0):
            raise RuntimeError("Could not block clone3")
        clone = seccomp.seccomp_syscall_resolve_name(b"clone")
        namespaces = (
            0x00020000,
            0x02000000,
            0x04000000,
            0x08000000,
            0x10000000,
            0x20000000,
            0x40000000,
        )
        invalid = [(0x00010000, 0), (0x00000100, 0)]
        invalid.extend((flag, flag) for flag in namespaces)
        for mask, value in invalid:
            deny_clone = SyscallArg(0, 7, mask, value)
            if seccomp.seccomp_rule_add_array(
                context, 0x00050000 | errno.EPERM, clone, 1, ctypes.byref(deny_clone)
            ):
                raise RuntimeError("Could not restrict clone flags")
        if seccomp.seccomp_load(context):
            raise RuntimeError("seccomp activation failed")
    finally:
        seccomp.seccomp_release(context)

    os.chdir(cwd)
    if "/wheels" not in sys.path:
        sys.path.insert(0, "/wheels")
    sys.path.insert(0, cwd)
    # L2_SEED: Deterministic PRNG initialization (zero tool output rewriting)
    import random as _det_random
    _det_random.seed(0)
    try:
        import numpy as _det_np
        _det_np.random.seed(0)
    except Exception:
        pass
    try:
        import torch as _det_torch
        _det_torch.manual_seed(0)
    except Exception:
        pass

    sys.argv = [filename]
    runpy.run_path(filename, run_name="__main__")
else:
    root, cwd, uid, filename = sys.argv[1:]
    root_path = Path(root).resolve()
    sandbox_host = root_path / cwd.lstrip("/")
    configure_host_side(sandbox_host / "home")

    for cand_so in ("/lib/x86_64-linux-gnu/libseccomp.so.2", "/usr/lib/x86_64-linux-gnu/libseccomp.so.2"):
        if Path(cand_so).is_file():
            dst_so = sandbox_host / "_libseccomp.so.2"
            dst_so.unlink(missing_ok=True)
            shutil.copyfile(cand_so, dst_so)
            dst_so.chmod(0o444)
            break

    inner_helper = sandbox_host / "_sab_proot_entry.py"
    inner_helper.unlink(missing_ok=True)
    shutil.copyfile(Path(__file__).resolve(), inner_helper)
    inner_helper.chmod(0o444)

    proot_bin = os.environ.get("BENCH_PROOT_BIN") or str(
        Path(os.environ.get("BENCH_HOME", "/root/phr")) / "bin/proot"
    )
    proot_tmp = Path(os.environ.get("PROOT_TMP_DIR", f"/dev/shm/proot_tmp_{os.getuid()}"))
    proot_tmp.mkdir(parents=True, exist_ok=True)

    sandbox_env = {
        "PATH": "/usr/bin",
        "HOME": cwd + "/home",
        "USER": str(int(uid)),
        "TF_NUM_INTRAOP_THREADS": "1",
        "TF_NUM_INTEROP_THREADS": "1",
        "GDAL_CACHEMAX": "64",
        "CARTOPY_DATA_DIR": "/usr/share/cartopy",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        "TMPDIR": cwd + "/home",
        "PYTHONHASHSEED": "0",
        "SOURCE_DATE_EPOCH": "0",
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": cwd + "/home/.config/matplotlib",
        "PYTHONPATH": "/wheels",
        "PYTHONDONTWRITEBYTECODE": "1",
        "JOBLIB_MULTIPROCESSING": "0",
        "LOKY_MAX_CPU_COUNT": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
        "PROOT_TMP_DIR": str(proot_tmp),
        "PROOT_NO_SECCOMP": "1",
    }
    os.execve(
        proot_bin,
        [
            proot_bin,
            "-i",
            f"{int(uid)}:{int(uid)}",
            "-r",
            str(root_path),
            "-w",
            cwd,
            "/usr/bin/python3.10",
            "-s",
            "-u",
            f"{cwd.rstrip('/')}/_sab_proot_entry.py",
            "--inside-proot",
            cwd,
            str(int(uid)),
            filename,
        ],
        sandbox_env,
    )
