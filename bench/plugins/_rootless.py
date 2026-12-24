"""Dual-mode sandbox helpers: native kernel chroot (when euid==0) vs user-space PRoot (when rootless)."""
from __future__ import annotations

import os
from pathlib import Path
import stat

from bench.contracts import PROOT_BIN


def is_rootless() -> bool:
    """Return True when running as an unprivileged user or when BENCH_FORCE_PROOT=1."""
    return os.geteuid() != 0 or os.environ.get("BENCH_FORCE_PROOT", "").strip() == "1"


def ensure_proot_tmp() -> Path:
    default_dir = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path("/tmp")
    p = Path(os.environ.get("PROOT_TMP_DIR", str(default_dir / f"proot_tmp_{os.getuid()}")))
    p.mkdir(mode=0o700, parents=True, exist_ok=True)
    return p


def safe_chown(path: Path | str, uid: int, gid: int, *, follow_symlinks: bool = True) -> None:
    if is_rootless():
        return
    if follow_symlinks:
        os.chown(path, uid, gid)
    else:
        os.lchown(path, uid, gid)


def ensure_passwd_entry(rootfs: Path, uid: int | None = None, gid: int | None = None, username: str = "benchuser") -> None:
    """Ensure current host UID/GID exists in `<rootfs>/etc/passwd` & `etc/group` for glibc `getpwuid()`."""
    u = os.getuid() if uid is None else int(uid)
    g = os.getgid() if gid is None else int(gid)
    passwd = rootfs / "etc/passwd"
    if passwd.is_file() and not passwd.is_symlink():
        lines = passwd.read_text(encoding="utf-8", errors="replace").splitlines()
        if not any(len(r.split(":")) >= 3 and r.split(":")[2] == str(u) for r in lines):
            passwd.chmod(stat.S_IMODE(passwd.stat().st_mode) | 0o200)
            passwd.write_text("\n".join(lines) + f"\n{username}:x:{u}:{g}:bench:/tmp:/bin/sh\n", encoding="utf-8")
    group = rootfs / "etc/group"
    if group.is_file() and not group.is_symlink():
        glines = group.read_text(encoding="utf-8", errors="replace").splitlines()
        if not any(len(r.split(":")) >= 3 and r.split(":")[2] == str(g) for r in glines):
            group.chmod(stat.S_IMODE(group.stat().st_mode) | 0o200)
            group.write_text("\n".join(glines) + f"\n{username}:x:{g}:\n", encoding="utf-8")


def build_chroot_cmd(
    rootfs: Path | str,
    inner_argv: list[str],
    *,
    userspec: str | None = None,
    groups: str | None = None,
    fake_root: bool = False,
    cwd: str = "/",
) -> tuple[list[str], dict[str, str]]:
    """Build either `/usr/sbin/chroot` argv or `proot` argv plus required extra env vars."""
    if not is_rootless():
        cmd = ["/usr/sbin/chroot"]
        if userspec:
            cmd.append(f"--userspec={userspec}")
        if groups:
            cmd.append(f"--groups={groups}")
        cmd.extend([str(rootfs), *inner_argv])
        return cmd, {}

    proot_tmp = ensure_proot_tmp()
    cmd = [str(PROOT_BIN)]
    if fake_root:
        cmd.append("-0")
    elif userspec:
        cmd.extend(["-i", userspec])
    cmd.extend(["-r", str(rootfs), "-w", cwd, *inner_argv])
    return cmd, {"PROOT_TMP_DIR": str(proot_tmp), "PROOT_NO_SECCOMP": "1"}
