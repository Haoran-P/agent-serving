"""SWE sandbox entrypoint with unprivileged seccomp network syscall filter (proot-compatible via BADARCH=ENOSYS)."""
import ctypes
import errno
import os
from pathlib import Path
import runpy

libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(38, 1, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")

seccomp = ctypes.CDLL("libseccomp.so.2")
seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
seccomp.seccomp_init.restype = ctypes.c_void_p
seccomp.seccomp_attr_set.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
seccomp.seccomp_rule_add.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_int,
    ctypes.c_uint,
]
seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
context = seccomp.seccomp_init(0x7FFF0000)
if not context:
    raise RuntimeError("seccomp initialization failed")
try:
    # Return ENOSYS instead of SIGSYS (31) when proot cancels/rewrites syscall numbers (orig_rax=-1)
    seccomp.seccomp_attr_set(context, 2, 0x00050000 | errno.ENOSYS)
    for name in (b"socket", b"connect", b"socketcall", b"io_uring_setup"):
        syscall = seccomp.seccomp_syscall_resolve_name(name)
        if syscall == -1 or seccomp.seccomp_rule_add(context, 0x00050000 | errno.EPERM, syscall, 0) != 0:
            raise RuntimeError(f"seccomp rule failed for {name.decode()}")
    if seccomp.seccomp_load(context) != 0:
        raise RuntimeError("seccomp activation failed")
finally:
    seccomp.seccomp_release(context)

inner = os.environ.get("BENCH_SWE_CHROOT_EXEC") or str(
    Path(__file__).resolve().parent / "swe_chroot_exec.py"
)
if not Path(inner).is_file():
    inner = str(
        Path(os.environ.get("BENCH_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
        / "external_glue/swe/swe_chroot_exec.py"
    )
runpy.run_path(inner, run_name="__main__")
