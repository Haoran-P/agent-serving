"""Shared single-instance GitLab & Plane lifecycle + snapshot manager for TAC Mode 4."""
from __future__ import annotations

import atexit
from contextlib import contextmanager
import fcntl
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from typing import Any, Iterator
import uuid

from bench.contracts import BENCH_FAST_SEEDS_ROOT, BENCH_RUNTIME_TMP, PROOT_BIN, SYSTEM_PYTHON, TAC_TURN30_DIR, atomic_write_json
from bench.plugins._rootless import build_chroot_cmd, ensure_passwd_entry, is_rootless, safe_chown
from bench.plugins._tac_inventory import TAC_DEEPSEEK70_DIR, TAC_ENV_REPAIR_ORIG_DIR

SHARED_LOCK_PATH = BENCH_RUNTIME_TMP / "tac-shared-services.lock"
SHARED_RUNTIME_ROOT = BENCH_RUNTIME_TMP / "tac-shared-services-runtime"


def _copy_writable_file(src: Path, dst: Path, mode: int = 0o644) -> None:
    """Copy a possibly read-only L1 source file into a writable runtime path safely."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copyfile(src, dst)
    dst.chmod(mode)
SHARED_STATE_PATH = SHARED_RUNTIME_ROOT / "shared-state.json"

GITLAB_PORT = 18086
GITLAB_CTRL_PORT = 18087
PLANE_PORTS: tuple[int, ...] = (15433, 16381, 18880, 18881, 18882)


def snapshot_id_for_workdir(workdir: Path) -> str:
    """Deterministic alphanumeric+underscore snapshot identifier for QMP & PostgreSQL."""
    digest = hashlib.sha256(str(Path(workdir).resolve()).encode("utf-8")).hexdigest()[:12]
    return f"tac_snap_{digest}"


def _is_tcp_open(port: int, timeout_s: float = 0.8) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout_s)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _qmp_command(qmp_sock: Path, hmp_cmd: str, timeout_s: float = 600.0) -> str:
    if not qmp_sock.is_socket():
        raise RuntimeError(f"GitLab QMP socket not available: {qmp_sock}")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout_s)
        client.connect(str(qmp_sock))
        with client.makefile("rwb", buffering=0) as stream:
            greeting_raw = stream.readline()
            if not greeting_raw or b"QMP" not in greeting_raw:
                raise RuntimeError("Invalid greeting from GitLab QMP monitor")

            def _exec(name: str, arguments: dict[str, Any] | None = None) -> Any:
                payload: dict[str, Any] = {"execute": name, "id": name}
                if arguments:
                    payload["arguments"] = arguments
                stream.write(json.dumps(payload).encode("utf-8") + b"\r\n")
                while True:
                    line = stream.readline()
                    if not line:
                        raise RuntimeError("GitLab QMP monitor closed unexpectedly")
                    resp = json.loads(line.decode("utf-8"))
                    if resp.get("id") == name:
                        if "error" in resp:
                            raise RuntimeError(f"GitLab QMP {name} failed: {resp['error']}")
                        return resp.get("return")

            _exec("qmp_capabilities")
            out = _exec("human-monitor-command", {"command-line": hmp_cmd})
            text = str(out or "")
            if text.strip() and not hmp_cmd.startswith(("info ", "delvm ")):
                raise RuntimeError(f"GitLab QMP command {hmp_cmd!r} reported error: {text.strip()}")
            status = _exec("query-status") or {}
            if status.get("running") is not True:
                raise RuntimeError(f"GitLab VM not running after {hmp_cmd!r}: {status}")
            return text


def _wait_gitlab_api(port: int, token: str, timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        conn = HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request(
                "GET",
                "/api/v4/user",
                headers={
                    "Host": "the-agent-company.com:8929",
                    "Accept": "application/json",
                    "PRIVATE-TOKEN": token,
                },
            )
            resp = conn.getresponse()
            raw = resp.read(65536)
            if resp.status == 200:
                user = json.loads(raw.decode("utf-8"))
                if isinstance(user, dict) and user.get("username") == "root":
                    return
        except Exception:
            pass
        finally:
            conn.close()
        time.sleep(1.5)
    raise TimeoutError("Timed out waiting for authenticated GitLab root API readiness")


def _patch_plane_launch_exact(src_text: str) -> str:
    """Extend staged `launch_exact.py` so reset tickets also support `save:<db>`, `restore:<db>`, `drop:<db>`."""
    old_tpl_block = '''    temporary_db_sql(pg_env, "postgres-template-drop",
                     f'DROP DATABASE IF EXISTS "{RESET_TEMPLATE}" WITH (FORCE)')
    temporary_db_sql(pg_env, "postgres-template",
                     f'CREATE DATABASE "{RESET_TEMPLATE}" TEMPLATE "{database}"')'''
    new_tpl_block = '''    temporary_db_sql(pg_env, "postgres-template-terminate",
                     f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = '{database}' AND pid <> pg_backend_pid();")
    temporary_db_sql(pg_env, "postgres-template-drop",
                     f'DROP DATABASE IF EXISTS "{RESET_TEMPLATE}" WITH (FORCE)')
    temporary_db_sql(pg_env, "postgres-template",
                     f'CREATE DATABASE "{RESET_TEMPLATE}" TEMPLATE "{database}"')'''
    if old_tpl_block in src_text:
        src_text = src_text.replace(old_tpl_block, new_tpl_block, 1)

    old_block = '''def reset_fixture(extras, pg_env, token):
    reset_request = TEMP/"reset-plane.request"
    ticket = reset_request.read_text().strip()
    reset_request.unlink()
    response = TEMP/"reset-plane.response"
    try:
        stop_component("api")
        stop_component("valkey")
        database = extras["POSTGRES_DB"]
        temporary_db_sql(pg_env, "postgres-reset-drop", f'DROP DATABASE "{database}" WITH (FORCE)')
        temporary_db_sql(pg_env, "postgres-reset-clone", f'CREATE DATABASE "{database}" TEMPLATE "{RESET_TEMPLATE}"')
        start_cache()
        start_api(extras)
        api_check(token)
        event("original_snapshot_reset", {"ticket": ticket})
        write(response, json.dumps({"ticket": ticket, "status": "ready"}), 0o600)
    except Exception as error:
        write(response, json.dumps({"ticket": ticket, "status": "failed", "error": str(error)}), 0o600)
        raise'''

    new_block = '''def reset_fixture(extras, pg_env, token):
    reset_request = TEMP/"reset-plane.request"
    raw_req = reset_request.read_text().strip()
    reset_request.unlink()
    response = TEMP/"reset-plane.response"
    parts = raw_req.split("|", 2)
    ticket = parts[0]
    op = parts[1] if len(parts) >= 2 else "reset"
    snap_db = parts[2] if len(parts) >= 3 else ""
    try:
        database = extras["POSTGRES_DB"]
        if snap_db and not re.fullmatch(r"tac_snap_[a-z0-9_]+", snap_db):
            raise RuntimeError(f"Invalid Plane snapshot identifier: {snap_db!r}")
        if op == "drop":
            temporary_db_sql(pg_env, "postgres-snap-drop", f'DROP DATABASE IF EXISTS "{snap_db}" WITH (FORCE)')
        elif op == "save":
            stop_component("api")
            stop_component("valkey")
            temporary_db_sql(
                pg_env,
                "postgres-snap-terminate",
                f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = '{database}' AND pid <> pg_backend_pid();",
            )
            temporary_db_sql(pg_env, "postgres-snap-drop", f'DROP DATABASE IF EXISTS "{snap_db}" WITH (FORCE)')
            temporary_db_sql(pg_env, "postgres-snap-save", f'CREATE DATABASE "{snap_db}" TEMPLATE "{database}"')
            start_cache()
            start_api(extras)
            api_check(token)
        elif op == "restore":
            stop_component("api")
            stop_component("valkey")
            temporary_db_sql(
                pg_env,
                "postgres-restore-terminate",
                f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = '{snap_db}' AND pid <> pg_backend_pid();",
            )
            temporary_db_sql(pg_env, "postgres-restore-drop", f'DROP DATABASE "{database}" WITH (FORCE)')
            temporary_db_sql(pg_env, "postgres-restore-clone", f'CREATE DATABASE "{database}" TEMPLATE "{snap_db}"')
            start_cache()
            start_api(extras)
            api_check(token)
        else:
            stop_component("api")
            stop_component("valkey")
            temporary_db_sql(
                pg_env,
                "postgres-reset-terminate",
                f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = '{RESET_TEMPLATE}' AND pid <> pg_backend_pid();",
            )
            temporary_db_sql(pg_env, "postgres-reset-drop", f'DROP DATABASE "{database}" WITH (FORCE)')
            temporary_db_sql(pg_env, "postgres-reset-clone", f'CREATE DATABASE "{database}" TEMPLATE "{RESET_TEMPLATE}"')
            start_cache()
            start_api(extras)
            api_check(token)
        event("plane_fixture_op", {"ticket": ticket, "op": op, "snap_db": snap_db})
        write(response, json.dumps({"ticket": ticket, "status": "ready", "op": op}), 0o600)
    except Exception as error:
        try:
            if "valkey" not in PIDS or PIDS["valkey"].poll() is not None:
                start_cache()
        except Exception:
            pass
        try:
            if "api" not in PIDS or PIDS["api"].poll() is not None:
                start_api(extras)
        except Exception:
            pass
        event("plane_fixture_error", {"ticket": ticket, "op": op, "error": str(error)})
        write(response, json.dumps({"ticket": ticket, "status": "failed", "error": str(error)}), 0o600)'''
    if old_block not in src_text:
        raise RuntimeError("Unexpected launch_exact.py template layout when patching snapshot support")
    patched = src_text.replace(old_block, new_block, 1)
    patched = patched.replace(
        'SOURCE_TREE = Path("/tmp/tac-smoke.cLUdTb/TheAgentCompany-98b68ef82a47690c316f42fddb05baafaab56851")',
        f"SOURCE_TREE = Path({str(BENCH_FAST_SEEDS_ROOT / 'tac/cache_root/TheAgentCompany-98b68ef82a47690c316f42fddb05baafaab56851')!r}) if Path({str(BENCH_FAST_SEEDS_ROOT / 'tac/cache_root')!r}).is_dir() else Path('/tmp/tac-smoke.cLUdTb/TheAgentCompany-98b68ef82a47690c316f42fddb05baafaab56851')",
    )
    patched = patched.replace(
        'assert TEMP.parent == Path("/tmp") and TEMP.name.startswith("standalone-plane.tac-five.")',
        'assert TEMP.name.startswith("standalone-plane.tac-five.")',
    )
    if is_rootless():
        patched = patched.replace("os.chown(dest,uid,gid)", "pass")
        patched = patched.replace("os.chown(destination,uid,gid)", "pass")
        patched = patched.replace('os.chown(fs/"code/plane/logs",65534,65534)', "pass")
        patched = patched.replace('HTTPConnection("127.0.0.1",port or PORTS["api"],timeout=5)', 'HTTPConnection("127.0.0.1",port or PORTS["api"],timeout=30)')
        patched = patched.replace(
            '["/usr/sbin/chroot","--userspec="+user,str(root(key)),"/bin/sh","-c",',
            f'["env", f"PROOT_TMP_DIR=/dev/shm/proot_tmp_{{os.getuid()}}", "PROOT_NO_SECCOMP=1", {str(PROOT_BIN)!r}, "-r", str(root(key)), "-w", "/", "/bin/sh", "-c",',
        )
        patched = patched.replace(
            '["/usr/sbin/chroot","--userspec=70:70",str(root("db")),"/usr/local/bin/pg_isready",',
            f'["env", f"PROOT_TMP_DIR=/dev/shm/proot_tmp_{{os.getuid()}}", "PROOT_NO_SECCOMP=1", {str(PROOT_BIN)!r}, "-r", str(root("db")), "-w", "/", "/usr/local/bin/pg_isready",',
        )
    return patched


def _plane_pids_alive(id_path: Path) -> bool:
    """Verify every recorded Plane daemon PID in `plane-process-identities.json` is alive and non-zombie."""
    if not id_path.is_file():
        return False
    try:
        identities = json.loads(id_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(identities, dict):
        return False
    for required in ("controller", "plane-web", "plane-proxy"):
        info = identities.get(required)
        if not isinstance(info, dict) or "pid" not in info:
            return False
        pid = int(info["pid"])
        if pid <= 1:
            return False
        try:
            os.kill(pid, 0)
            fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(") ", 1)[1].split()
        except (OSError, ValueError, IndexError):
            return False
        if fields[0] in ("Z", "X"):
            return False
        if "start_ticks" in info and int(fields[19]) != int(info["start_ticks"]):
            return False
    return True


def _send_plane_ticket(plane_temp: Path, op: str = "reset", snap_db: str = "", timeout_s: float = 150.0) -> dict[str, Any]:
    if not (plane_temp / "plane-interface.json").is_file():
        raise RuntimeError(f"Plane service interface is not ready in {plane_temp}")
    lock_file = plane_temp / "reset-plane.lock"
    req_file = plane_temp / "reset-plane.request"
    resp_file = plane_temp / "reset-plane.response"
    with lock_file.open("w", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if req_file.exists():
            raise RuntimeError("Previous Plane reset/snapshot ticket is still pending")
        ticket = uuid.uuid4().hex
        payload = ticket if op == "reset" else f"{ticket}|{op}|{snap_db}"
        pending = req_file.with_suffix(".pending")
        pending.write_text(payload, encoding="utf-8")
        pending.chmod(0o600)
        pending.replace(req_file)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                res = json.loads(resp_file.read_text(encoding="utf-8"))
            except (FileNotFoundError, ValueError):
                time.sleep(0.3)
                continue
            if res.get("ticket") != ticket:
                time.sleep(0.3)
                continue
            if res.get("status") != "ready":
                raise RuntimeError(f"Plane {op} failed: {res.get('error')}")
            return res
        raise TimeoutError(f"Plane {op} ticket timed out after {timeout_s}s")


class TACSharedServicesManager:
    """Manages shared stateful `gitlab` & `plane` instances across serial and deferred 3-stage runs."""

    def __init__(
        self,
        *,
        runtime_root: Path = SHARED_RUNTIME_ROOT,
        lock_path: Path = SHARED_LOCK_PATH,
    ) -> None:
        self.runtime_root = Path(runtime_root).resolve()
        self.lock_path = Path(lock_path).resolve()
        self.gitlab_ctrl_dir = self.runtime_root / "gitlab"
        self.plane_ctrl_dir = self.runtime_root / "plane"
        self.pacing_dir = self.runtime_root / "plane-pacing"
        self.state_path = self.runtime_root / "shared-state.json"
        self._thread_lock = threading.RLock()
        self._lock_depth = 0
        self._started_gitlab = False
        self._started_plane = False

    @contextmanager
    def acquire_lock(self, timeout_s: float = 600.0) -> Iterator[None]:
        """Acquire both thread RLock and cross-process flock on `/tmp/tac-shared-services.lock`."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        if not self._thread_lock.acquire(timeout=max(0.0, float(timeout_s))):
            raise TimeoutError(f"Timed out acquiring in-process TAC shared services lock after {timeout_s}s")
        try:
            if self._lock_depth > 0:
                self._lock_depth += 1
                try:
                    yield
                finally:
                    self._lock_depth -= 1
                return
            with self.lock_path.open("a+", encoding="utf-8") as lock_f:
                while True:
                    try:
                        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out acquiring flock on {self.lock_path} after {timeout_s}s"
                            ) from None
                        time.sleep(0.1)
                self._lock_depth = 1
                try:
                    yield
                finally:
                    self._lock_depth = 0
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        finally:
            self._thread_lock.release()

    def _ensure_dirs(self) -> None:
        self.runtime_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.runtime_root.chmod(0o700)
        self.pacing_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.pacing_dir.chmod(0o700)

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.is_file():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "gitlab_owner": None,
            "plane_owner": None,
            "gitlab_snapshots": {},
            "plane_snapshots": {},
        }

    def _save_state(self, state: dict[str, Any]) -> None:
        self._ensure_dirs()
        atomic_write_json(self.state_path, state)
        self.state_path.chmod(0o600)

    def ensure_gitlab_started(self) -> dict[str, Any]:
        """Ensure shared GitLab VM (`18086`) is running and return its endpoint metadata."""
        self._ensure_dirs()
        ep_path = self.gitlab_ctrl_dir / "gitlab-service.json"
        if ep_path.is_file() and _is_tcp_open(GITLAB_PORT):
            ep = json.loads(ep_path.read_text(encoding="utf-8"))
            _wait_gitlab_api(int(ep["port"]), str(ep["token"]), timeout_s=15.0)
            return ep

        # Clean any stale controller dir before fresh boot
        if self.gitlab_ctrl_dir.exists():
            shutil.rmtree(self.gitlab_ctrl_dir)
        self.gitlab_ctrl_dir.mkdir(mode=0o700, parents=True)

        src_gitlab_dir = TAC_TURN30_DIR / "services/gitlab"
        if (BENCH_FAST_SEEDS_ROOT / "tac/gitlab_host_and_kernel").is_dir():
            golden_sweep = BENCH_FAST_SEEDS_ROOT / "tac/gitlab_host_and_kernel"
        else:
            golden_sweep = Path("/tmp/tac-gitlab-sweep.OvdbGxbu")
        if (BENCH_FAST_SEEDS_ROOT / "tac/gitlab_qcow2/full.qcow2").is_file():
            old_work = BENCH_FAST_SEEDS_ROOT / "tac/gitlab_qcow2"
        else:
            old_work_ptr = TAC_ENV_REPAIR_ORIG_DIR / "services/gitlab/runtime-directory.txt"
            old_work = Path(old_work_ptr.read_text(encoding="utf-8").strip())
        if not (old_work / "full.qcow2").is_file():
            raise FileNotFoundError(f"Golden GitLab qcow2 not found: {old_work / 'full.qcow2'}")

        rt_tmp = BENCH_RUNTIME_TMP.resolve()
        rt_tmp.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="tac-gitlab-sweep.turn30.", dir=str(rt_tmp)))
        (self.gitlab_ctrl_dir / "runtime-directory.txt").write_text(f"{work}\n", encoding="utf-8")
        for fname in (
            "gitlab_session.py",
            "gitlab_prepare_task.py",
            "stop_guest.py",
            "full-image-provenance.json",
            "gitlab-candidates.json",
        ):
            _copy_writable_file(src_gitlab_dir / fname, self.gitlab_ctrl_dir / fname)
        if (BENCH_FAST_SEEDS_ROOT / "tac/cache_root").is_dir():
            gp = self.gitlab_ctrl_dir / "gitlab_prepare_task.py"
            gp.write_text(
                gp.read_text(encoding="utf-8").replace(
                    'Path("/tmp/tac-smoke.cLUdTb")',
                    f'Path({str((BENCH_FAST_SEEDS_ROOT / "tac/cache_root").resolve())!r})',
                ),
                encoding="utf-8",
            )
        sg = self.gitlab_ctrl_dir / "stop_guest.py"
        sg.write_text(
            sg.read_text(encoding="utf-8").replace(
                'WORK.parent != Path("/tmp")',
                f'WORK.parent not in (Path("/tmp"), Path({str(rt_tmp)!r}))',
            ),
            encoding="utf-8",
        )

        for link_name in ("full-image", "host-tools"):
            (work / link_name).symlink_to((golden_sweep / link_name).resolve(), target_is_directory=True)

        disk = work / "full.qcow2"
        subprocess.run(
            ["cp", "--reflink=auto", "--sparse=always", str(old_work / "full.qcow2"), str(disk)],
            check=True,
            timeout=300,
        )
        host_tools = work / "host-tools"
        qemu_env = {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "LANG": "C.UTF-8",
            "LD_LIBRARY_PATH": f"{host_tools / 'usr/lib/x86_64-linux-gnu'}:{host_tools / 'lib/x86_64-linux-gnu'}",
            "QEMU_MODULE_DIR": str(host_tools / "usr/lib/x86_64-linux-gnu/qemu"),
        }
        qemu_args = [
            str(host_tools / "usr/bin/qemu-system-x86_64"),
            "-L",
            str(host_tools / "usr/share/qemu"),
            "-bios",
            str(host_tools / "usr/share/seabios/bios.bin"),
            "-machine",
            "pc",
            "-accel",
            "tcg,thread=multi",
            "-cpu",
            "max",
            "-smp",
            "8",
            "-m",
            "14336",
            "-nodefaults",
            "-display",
            "none",
            "-serial",
            "stdio",
            "-monitor",
            "none",
            "-qmp",
            f"unix:{work / 'full-qmp.sock'},server=on,wait=off",
            "-no-reboot",
            "-netdev",
            f"user,id=gitlabnet,restrict=on,hostfwd=tcp:127.0.0.1:{GITLAB_PORT}-:80,hostfwd=tcp:127.0.0.1:{GITLAB_CTRL_PORT}-:18081",
            "-device",
            "virtio-net-pci,netdev=gitlabnet,romfile=",
            "-drive",
            f"file={disk},format=qcow2,if=virtio,cache=writeback",
            "-kernel",
            str(golden_sweep / "guest-root/boot/vmlinuz-virt"),
            "-initrd",
            str(golden_sweep / "full-initramfs.gz"),
            "-append",
            "console=ttyS0 rdinit=/init panic=-1 tsc=unstable clocksource=hpet nohz=off",
            "-loadvm",
            "tac-envrepair-clean",
        ]
        with (self.gitlab_ctrl_dir / "full-guest-console.log").open("wb") as console_log:
            proc = subprocess.Popen(
                qemu_args,
                env=qemu_env,
                stdin=subprocess.DEVNULL,
                stdout=console_log,
                stderr=console_log,
                start_new_session=True,
            )
        (work / "full-controller.pid").write_text(f"{proc.pid}\n", encoding="utf-8")
        self._started_gitlab = True
        try:
            session_py = self.gitlab_ctrl_dir / "gitlab_session.py"
            with (self.gitlab_ctrl_dir / "preflight.log").open("wb") as pf_log:
                subprocess.run(
                    [str(SYSTEM_PYTHON), "-B", str(session_py), "full", "ready", "--wait-seconds", "1050"],
                    stdout=pf_log,
                    stderr=pf_log,
                    check=True,
                    timeout=1100,
                )
            with (self.gitlab_ctrl_dir / "reset.log").open("wb") as rst_log:
                subprocess.run(
                    [str(SYSTEM_PYTHON), "-B", str(session_py), "full", "reset"],
                    stdout=rst_log,
                    stderr=rst_log,
                    check=True,
                    timeout=180,
                )
            return json.loads(ep_path.read_text(encoding="utf-8"))
        except BaseException:
            self.stop_gitlab()
            raise

    def ensure_plane_started(self) -> dict[str, Any]:
        """Ensure shared Plane stack (`18881`, `18880`, `15433`, `16381`, `18882`) is running with `pacing_state_dir`."""
        self._ensure_dirs()
        temp_ptr = self.plane_ctrl_dir / "temporary-path.txt"
        id_path = self.plane_ctrl_dir / "plane-process-identities.json"
        if temp_ptr.is_file() or id_path.is_file():
            if temp_ptr.is_file():
                plane_temp = Path(temp_ptr.read_text(encoding="utf-8").strip())
                ep_path = plane_temp / "plane-interface.json"
                if ep_path.is_file() and _plane_pids_alive(id_path) and all(_is_tcp_open(p) for p in PLANE_PORTS):
                    ep = json.loads(ep_path.read_text(encoding="utf-8"))
                    if ep.get("pacing_state_dir") != str(self.pacing_dir):
                        ep["pacing_state_dir"] = str(self.pacing_dir)
                        atomic_write_json(ep_path, ep)
                        ep_path.chmod(0o600)
                    return ep
            self.stop_plane()

        if self.plane_ctrl_dir.exists():
            shutil.rmtree(self.plane_ctrl_dir)
        self.plane_ctrl_dir.mkdir(mode=0o700, parents=True)

        src_plane_dir = TAC_TURN30_DIR / "services/plane"
        if (BENCH_FAST_SEEDS_ROOT / "tac/seed_plane").is_dir():
            cached = BENCH_FAST_SEEDS_ROOT / "tac/seed_plane"
        else:
            cached_ptr = TAC_DEEPSEEK70_DIR / "services/plane/temporary-path.txt"
            cached = Path(cached_ptr.read_text(encoding="utf-8").strip())
        if not cached.is_dir():
            raise FileNotFoundError(f"Golden Plane template directory not found: {cached}")

        rt_tmp = Path("/dev/shm/tac_t") if Path("/dev/shm").is_dir() else BENCH_RUNTIME_TMP.resolve()
        rt_tmp.mkdir(parents=True, exist_ok=True)
        dest = Path(tempfile.mkdtemp(prefix="standalone-plane.tac-five.all.turn30.", dir=str(rt_tmp)))
        dest.chmod(0o700)
        temp_ptr.write_text(f"{dest}\n", encoding="utf-8")

        for fname in (
            "reset_plane.py",
            "stop_plane.py",
            "tac-original-core-image-provenance.json",
            "tac-original-seed-provenance.json",
        ):
            _copy_writable_file(src_plane_dir / fname, self.plane_ctrl_dir / fname)
        rp = self.plane_ctrl_dir / "reset_plane.py"
        rp.write_text(
            rp.read_text(encoding="utf-8").replace(
                'workdir.parent == Path("/tmp")',
                f'workdir.parent in (Path("/tmp"), Path({str(rt_tmp)!r}))',
            ),
            encoding="utf-8",
        )
        sp_py = self.plane_ctrl_dir / "stop_plane.py"
        sp_py.write_text(
            sp_py.read_text(encoding="utf-8").replace(
                'WORK.parent != Path("/tmp")',
                f'WORK.parent not in (Path("/tmp"), Path({str(rt_tmp)!r}))',
            ),
            encoding="utf-8",
        )

        patched_launch = _patch_plane_launch_exact((src_plane_dir / "launch_exact.py").read_text(encoding="utf-8"))
        le_py = self.plane_ctrl_dir / "launch_exact.py"
        le_py.unlink(missing_ok=True)
        le_py.write_text(patched_launch, encoding="utf-8")

        _copy_writable_file(cached / "tac-plane-original.env", dest / "tac-plane-original.env")
        exact = dest / "exact"
        exact.mkdir()
        seed_prov = json.loads((self.plane_ctrl_dir / "tac-original-seed-provenance.json").read_text(encoding="utf-8"))
        for asset in seed_prov["assets"]:
            seed = cached / "exact" / asset["name"]
            (exact / asset["name"]).symlink_to(seed.resolve())

        for key in ("db", "cache", "backend", "web", "proxy"):
            group = "ui" if key in ("web", "proxy") else "exact"
            source = cached / group / key / "rootfs"
            target = dest / group / key
            target.mkdir(parents=True)
            subprocess.run(["cp", "-a", "--reflink=auto", str(source), str(target / "rootfs")], check=True, timeout=240)

        for component, rel in (("db", "var/lib/postgresql/data"), ("cache", "data")):
            (exact / component / "rootfs" / rel).rename(exact / component / "prior-copy")

        proxy_fs = dest / "ui/proxy/rootfs"
        (proxy_fs / "tmp/tac-plane-loopback-nginx.conf").chmod(0o644)
        for log_name in ("access.log", "error.log"):
            lpath = proxy_fs / "var/log/nginx" / log_name
            lpath.unlink(missing_ok=True)
            lpath.touch(mode=0o600)
            safe_chown(lpath, 101, 101)

        ids: dict[str, dict[str, int]] = {}
        base_env = {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "LANG": "C.UTF-8",
            "HOME": "/tmp",
        }

        def _spawn(label: str, argv: list[str], env: dict[str, str]) -> subprocess.Popen[Any]:
            with (self.plane_ctrl_dir / f"{label}.log").open("wb") as log_f:
                child = subprocess.Popen(
                    argv,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_f,
                    stderr=log_f,
                    start_new_session=True,
                )
            stat = Path(f"/proc/{child.pid}/stat").read_text(encoding="utf-8").rsplit(") ", 1)[1].split()
            ids[label] = {"pid": child.pid, "session": int(stat[3]), "start_ticks": int(stat[19])}
            atomic_write_json(self.plane_ctrl_dir / "plane-process-identities.json", ids)
            return child

        if is_rootless():
            for _sub_fs in (dest / "exact/db/rootfs", dest / "exact/cache/rootfs", dest / "exact/backend/rootfs", dest / "ui/web/rootfs", dest / "ui/proxy/rootfs"):
                if _sub_fs.is_dir():
                    ensure_passwd_entry(_sub_fs)
        controller = _spawn("controller", [str(SYSTEM_PYTHON), str(self.plane_ctrl_dir / "launch_exact.py")], base_env)
        _web_cmd, _web_extra = build_chroot_cmd(
            dest / "ui/web/rootfs",
            ["/usr/local/bin/node", "/app/web/server.js"],
            userspec=None if is_rootless() else "65534:65534",
        )
        web = _spawn(
            "plane-web",
            _web_cmd,
            {**base_env, **_web_extra, "PORT": "18882", "HOSTNAME": "127.0.0.1", "NODE_ENV": "production", "NEXT_TELEMETRY_DISABLED": "1"},
        )
        _proxy_cmd, _proxy_extra = build_chroot_cmd(
            dest / "ui/proxy/rootfs",
            ["/usr/sbin/nginx", "-c", "/tmp/tac-plane-loopback-nginx.conf", "-g", "daemon off;"],
            userspec=None if is_rootless() else "101:101",
        )
        proxy = _spawn("plane-proxy", _proxy_cmd, {**base_env, **_proxy_extra})
        self._started_plane = True
        try:
            ep_path = dest / "plane-interface.json"
            for _ in range(180):
                if any(p.poll() is not None for p in (controller, web, proxy)):
                    raise RuntimeError(f"Plane component exited prematurely during startup in {self.plane_ctrl_dir}")
                if ep_path.is_file() and all(_is_tcp_open(p) for p in PLANE_PORTS):
                    ep = json.loads(ep_path.read_text(encoding="utf-8"))
                    ep.update(
                        browser_port=18880,
                        native_app_session=True,
                        pacing_state_dir=str(self.pacing_dir),
                    )
                    atomic_write_json(ep_path, ep)
                    ep_path.chmod(0o600)
                    return ep
                time.sleep(1.0)
            raise TimeoutError("Timed out waiting for Plane readiness")
        except BaseException:
            self.stop_plane()
            raise

    def ensure_services(self, services: list[str] | tuple[str, ...]) -> dict[str, dict[str, Any]]:
        """Start/verify requested shared services (`gitlab` / `plane`) under lock and return endpoint dicts."""
        out: dict[str, dict[str, Any]] = {}
        if "gitlab" in services:
            out["gitlab"] = self.ensure_gitlab_started()
        if "plane" in services:
            out["plane"] = self.ensure_plane_started()
        return out

    def reset_for_task(self, case_id: str, workdir: Path, plan: dict[str, Any], services: list[str]) -> dict[str, dict[str, Any]]:
        """Reset shared GitLab/Plane to clean baseline (plus `external_gitlab_setup`) and mark `workdir` owner."""
        w_str = str(Path(workdir).resolve())
        endpoints = self.ensure_services(services)
        state = self._load_state()

        if "gitlab" in services:
            if plan.get("external_gitlab_setup"):
                prep_py = self.gitlab_ctrl_dir / "gitlab_prepare_task.py"
                subprocess.run(
                    [str(SYSTEM_PYTHON), "-B", str(prep_py), "full", case_id],
                    cwd=self.gitlab_ctrl_dir,
                    check=True,
                    timeout=210,
                    capture_output=True,
                    text=True,
                )
            else:
                session_py = self.gitlab_ctrl_dir / "gitlab_session.py"
                subprocess.run(
                    [str(SYSTEM_PYTHON), "-B", str(session_py), "full", "reset"],
                    cwd=self.gitlab_ctrl_dir,
                    check=True,
                    timeout=180,
                    capture_output=True,
                    text=True,
                )
            endpoints["gitlab"] = json.loads((self.gitlab_ctrl_dir / "gitlab-service.json").read_text(encoding="utf-8"))
            state["gitlab_owner"] = w_str

        if "plane" in services:
            plane_temp = Path((self.plane_ctrl_dir / "temporary-path.txt").read_text(encoding="utf-8").strip())
            _send_plane_ticket(plane_temp, op="reset")
            # Clear stale pacing timestamps on clean reset
            for pfile in self.pacing_dir.glob("plane-v1-*.pacing.json"):
                pfile.unlink(missing_ok=True)
            ep_path = plane_temp / "plane-interface.json"
            ep = json.loads(ep_path.read_text(encoding="utf-8"))
            ep["pacing_state_dir"] = str(self.pacing_dir)
            atomic_write_json(ep_path, ep)
            ep_path.chmod(0o600)
            endpoints["plane"] = ep
            state["plane_owner"] = w_str

        self._save_state(state)
        return endpoints

    def is_current_owner(self, workdir: Path, services: list[str]) -> bool:
        w_str = str(Path(workdir).resolve())
        state = self._load_state()
        if "gitlab" in services and state.get("gitlab_owner") != w_str:
            return False
        if "plane" in services and state.get("plane_owner") != w_str:
            return False
        return True

    def mark_current_owner(self, workdir: Path, services: list[str]) -> None:
        """Record `workdir` as current live owner without writing a heavy disk snapshot."""
        w_str = str(Path(workdir).resolve())
        state = self._load_state()
        if "gitlab" in services:
            state["gitlab_owner"] = w_str
        if "plane" in services:
            state["plane_owner"] = w_str
        self._save_state(state)

    def save_task_snapshot(self, workdir: Path, services: list[str]) -> dict[str, str]:
        """Save post-`run_online()` VM / PostgreSQL snapshot so deferred Stage 3 `grade()` can restore it."""
        w_str = str(Path(workdir).resolve())
        snap_id = snapshot_id_for_workdir(workdir)
        state = self._load_state()
        saved: dict[str, str] = {}

        if "gitlab" in services:
            g_work = Path((self.gitlab_ctrl_dir / "runtime-directory.txt").read_text(encoding="utf-8").strip())
            _qmp_command(g_work / "full-qmp.sock", f"savevm {snap_id}")
            state.setdefault("gitlab_snapshots", {})[w_str] = snap_id
            state["gitlab_owner"] = w_str
            saved["gitlab"] = snap_id

        if "plane" in services:
            plane_temp = Path((self.plane_ctrl_dir / "temporary-path.txt").read_text(encoding="utf-8").strip())
            _send_plane_ticket(plane_temp, op="save", snap_db=snap_id)
            state.setdefault("plane_snapshots", {})[w_str] = snap_id
            state["plane_owner"] = w_str
            saved["plane"] = snap_id

        self._save_state(state)
        return saved

    def restore_task_snapshot_if_needed(self, workdir: Path, services: list[str]) -> dict[str, dict[str, Any]]:
        """Ensure shared GitLab/Plane matches `workdir`'s post-`run_online()` state before `grade()`."""
        w_str = str(Path(workdir).resolve())
        endpoints = self.ensure_services(services)
        state = self._load_state()

        if "gitlab" in services and state.get("gitlab_owner") != w_str:
            snap_id = (state.get("gitlab_snapshots") or {}).get(w_str) or snapshot_id_for_workdir(workdir)
            g_work = Path((self.gitlab_ctrl_dir / "runtime-directory.txt").read_text(encoding="utf-8").strip())
            _qmp_command(g_work / "full-qmp.sock", f"loadvm {snap_id}")
            _wait_gitlab_api(int(endpoints["gitlab"]["port"]), str(endpoints["gitlab"]["token"]), timeout_s=90.0)
            state["gitlab_owner"] = w_str

        if "plane" in services and state.get("plane_owner") != w_str:
            snap_id = (state.get("plane_snapshots") or {}).get(w_str) or snapshot_id_for_workdir(workdir)
            plane_temp = Path((self.plane_ctrl_dir / "temporary-path.txt").read_text(encoding="utf-8").strip())
            _send_plane_ticket(plane_temp, op="restore", snap_db=snap_id)
            ep_path = plane_temp / "plane-interface.json"
            ep = json.loads(ep_path.read_text(encoding="utf-8"))
            ep["pacing_state_dir"] = str(self.pacing_dir)
            atomic_write_json(ep_path, ep)
            ep_path.chmod(0o600)
            endpoints["plane"] = ep
            state["plane_owner"] = w_str

        self._save_state(state)
        return endpoints

    def delete_task_snapshot(self, workdir: Path, services: list[str]) -> dict[str, bool]:
        """Delete per-task QMP / PG snapshots in `cleanup()`."""
        w_str = str(Path(workdir).resolve())
        snap_id = snapshot_id_for_workdir(workdir)
        state = self._load_state()
        deleted: dict[str, bool] = {}

        if "gitlab" in services and (self.gitlab_ctrl_dir / "runtime-directory.txt").is_file():
            try:
                g_work = Path((self.gitlab_ctrl_dir / "runtime-directory.txt").read_text(encoding="utf-8").strip())
                qmp_sock = g_work / "full-qmp.sock"
                if qmp_sock.is_socket():
                    _qmp_command(qmp_sock, f"delvm {snap_id}")
                deleted["gitlab"] = True
            except Exception:
                deleted["gitlab"] = False
            (state.get("gitlab_snapshots") or {}).pop(w_str, None)

        if "plane" in services and (self.plane_ctrl_dir / "temporary-path.txt").is_file():
            try:
                plane_temp = Path((self.plane_ctrl_dir / "temporary-path.txt").read_text(encoding="utf-8").strip())
                if (plane_temp / "plane-interface.json").is_file():
                    _send_plane_ticket(plane_temp, op="drop", snap_db=snap_id)
                deleted["plane"] = True
            except Exception:
                deleted["plane"] = False
            (state.get("plane_snapshots") or {}).pop(w_str, None)

        self._save_state(state)
        return deleted

    def stop_gitlab(self) -> None:
        stop_py = self.gitlab_ctrl_dir / "stop_guest.py"
        rt_ptr = self.gitlab_ctrl_dir / "runtime-directory.txt"
        g_work = Path(rt_ptr.read_text(encoding="utf-8").strip()) if rt_ptr.is_file() else None
        if stop_py.is_file():
            subprocess.run([str(SYSTEM_PYTHON), "-B", str(stop_py), "full"], check=False, timeout=110, capture_output=True)
        if g_work is not None and g_work.exists() and g_work.parent in (Path("/tmp"), BENCH_RUNTIME_TMP.resolve()) and g_work.name.startswith("tac-gitlab-sweep.turn30."):
            shutil.rmtree(g_work, ignore_errors=True)
        if self.gitlab_ctrl_dir.exists():
            shutil.rmtree(self.gitlab_ctrl_dir, ignore_errors=True)
        self._started_gitlab = False

    def stop_plane(self) -> None:
        stop_py = self.plane_ctrl_dir / "stop_plane.py"
        tp_ptr = self.plane_ctrl_dir / "temporary-path.txt"
        id_path = self.plane_ctrl_dir / "plane-process-identities.json"
        p_work = Path(tp_ptr.read_text(encoding="utf-8").strip()) if tp_ptr.is_file() else None
        if stop_py.is_file() and tp_ptr.is_file() and id_path.is_file():
            subprocess.run([str(SYSTEM_PYTHON), "-B", str(stop_py)], check=False, timeout=60, capture_output=True)
        # Reap any surviving recorded Plane daemon PGIDs or processes chrooted inside p_work
        if id_path.is_file():
            try:
                identities = json.loads(id_path.read_text(encoding="utf-8"))
                for info in (identities.values() if isinstance(identities, dict) else ()):
                    pid = int((info or {}).get("pid") or 0)
                    if pid > 1 and pid != os.getpid():
                        try:
                            pgid = os.getpgid(pid)
                            if pgid > 1 and pgid != os.getpgrp():
                                os.killpg(pgid, signal.SIGKILL)
                        except OSError:
                            try:
                                os.kill(pid, signal.SIGKILL)
                            except OSError:
                                pass
            except Exception:
                pass
        if p_work is not None and p_work.exists():
            p_work_resolved = p_work.resolve()
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                pid = int(entry.name)
                if pid <= 1 or pid == os.getpid():
                    continue
                try:
                    proc_root = (entry / "root").resolve()
                    if proc_root == p_work_resolved or p_work_resolved in proc_root.parents:
                        os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        if p_work is not None and p_work.exists() and p_work.parent in (Path("/tmp"), Path("/dev/shm/tac_t"), BENCH_RUNTIME_TMP.resolve()) and p_work.name.startswith("standalone-plane.tac-five.all.turn30."):
            shutil.rmtree(p_work, ignore_errors=True)
        if self.plane_ctrl_dir.exists():
            shutil.rmtree(self.plane_ctrl_dir, ignore_errors=True)
        self._started_plane = False

    def stop_all(self, *, only_if_started_by_self: bool = False) -> dict[str, Any]:
        with self.acquire_lock():
            stopped_gitlab = False
            stopped_plane = False
            if not only_if_started_by_self or self._started_gitlab:
                if self.gitlab_ctrl_dir.exists():
                    self.stop_gitlab()
                    stopped_gitlab = True
            if not only_if_started_by_self or self._started_plane:
                if self.plane_ctrl_dir.exists():
                    self.stop_plane()
                    stopped_plane = True
            if not self.gitlab_ctrl_dir.exists() and not self.plane_ctrl_dir.exists() and self.runtime_root.exists():
                shutil.rmtree(self.runtime_root, ignore_errors=True)
            return {"stopped_gitlab": stopped_gitlab, "stopped_plane": stopped_plane}


_SHARED_SINGLETON = TACSharedServicesManager()


def get_shared_services_manager() -> TACSharedServicesManager:
    return _SHARED_SINGLETON


def stop_tac_shared_services() -> dict[str, Any]:
    """Stop any shared GitLab/Plane instances managed by `TACSharedServicesManager`."""
    return _SHARED_SINGLETON.stop_all(only_if_started_by_self=False)


atexit.register(lambda: _SHARED_SINGLETON.stop_all(only_if_started_by_self=True))


__all__ = [
    "GITLAB_CTRL_PORT",
    "GITLAB_PORT",
    "PLANE_PORTS",
    "SHARED_LOCK_PATH",
    "SHARED_RUNTIME_ROOT",
    "TACSharedServicesManager",
    "get_shared_services_manager",
    "snapshot_id_for_workdir",
    "stop_tac_shared_services",
]
