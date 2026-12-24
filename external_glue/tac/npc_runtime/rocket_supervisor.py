"""Run the pinned TAC Rocket.Chat fixture on private loopback endpoints."""
import fcntl
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException
import json
import os
import resource
from pathlib import Path
import signal
import shutil
import socket
import sys
import subprocess
import time
from urllib.parse import urlencode
from uuid import uuid4

from pymongo import MongoClient
from pymongo.errors import OperationFailure, PyMongoError


OUTPUT = Path(__file__).resolve().parent
WORK = Path((OUTPUT / "temporary-path.txt").read_text().strip())
ROOT = WORK / "bundle/rootfs"
PORT = 13000
DB_PORT = 27027
REPLICA = "tac-rocketchat"
ACTOR = "theagentcompany"  # Public synthetic actor from the pinned TAC config.
DB = "rocketchat"
VERSION = "5.3.0"


class StopRequested(BaseException):
    pass


def stop_supervisor(*_):
    raise StopRequested()


def clock():
    return datetime.now(timezone.utc).isoformat()


def output(name, value, mode=0o600):
    temporary = OUTPUT / f"{name}.tmp"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_TRUNC | os.O_CREAT, mode)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
    temporary.chmod(mode)
    temporary.replace(OUTPUT / name)


def http(path, method="GET", data=None, headers=None):
    connection = HTTPConnection("127.0.0.1", PORT, timeout=8)
    headers = {"Accept": "application/json", **(headers or {})}
    try:
        if data is not None:
            data = json.dumps(data).encode()
            headers["Content-Type"] = "application/json"
        connection.request(method, path, body=data, headers=headers)
        response = connection.getresponse()
        return response.status, json.loads(response.read(2 * 1024**2))
    finally:
        connection.close()


def wait_for(process, probe, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"Service process {process.pid} exited with status {code}.")
        try:
            result = probe()
            if result:
                return result
        except (OSError, HTTPException, ValueError, PyMongoError):
            pass
        time.sleep(.5)
    raise TimeoutError(f"Service readiness did not pass within {seconds} seconds.")


def listeners():
    addresses = []
    for identity in ("/proc/net/tcp", "/proc/net/tcp6"):
        for row in Path(identity).read_text().splitlines()[1:]:
            fields = row.split()
            if fields[3] == "0A":
                address, port = fields[1].split(":")
                addresses.append((address, int(port, 16)))
    return set(addresses)


def check_ports():
    for port in (PORT, DB_PORT):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))


def closed(port):
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) != 0


def app_command():
    metadata = json.loads((OUTPUT / "image-provenance.json").read_text())["config"]
    env = dict(item.split("=", 1) for item in metadata["Env"] if "=" in item)
    env.update({
        "BIND_IP": "127.0.0.1",
        "PORT": str(PORT),
        "ROOT_URL": f"http://127.0.0.1:{PORT}",
        "MONGO_URL": f"mongodb://127.0.0.1:{DB_PORT}/{DB}?replicaSet={REPLICA}",
        "MONGO_OPLOG_URL": f"mongodb://127.0.0.1:{DB_PORT}/local?replicaSet={REPLICA}",
        "ADMIN_USERNAME": ACTOR,
        "ADMIN_PASS": ACTOR,
        "ADMIN_EMAIL": f"{ACTOR}@example.com",
        "ADMIN_NAME": ACTOR,
        "Show_Setup_Wizard": "completed",
        "OVERWRITE_SETTING_Show_Setup_Wizard": "completed",
        "OVERWRITE_SETTING_Statistics_reporting": "false",
        "OVERWRITE_SETTING_Push_enable": "false",
        "REG_TOKEN": "",
        "NODE_OPTIONS": "--require=/tmp/tac-loopback-listener.js --max-old-space-size=3072",
    })
    for file, contents in (("hosts", "127.0.0.1 localhost\n::1 localhost\n"),
                           ("resolv.conf", "nameserver 127.0.0.1\noptions timeout:1 attempts:1\n")):
        path = ROOT / "etc" / file
        if path.is_symlink():
            path.unlink()
        path.write_text(contents)
    # Constrain incidental Node listener defaults without changing application code.
    localizer = ROOT / "tmp/tac-loopback-listener.js"
    localizer.write_text("""
const { Server, Socket, _normalizeArgs } = require('net');
const connect = Socket.prototype.connect;
Socket.prototype.connect = function(...args) {
    const target = Array.isArray(args[0]) && args[0].length
        ? args[0][0] : _normalizeArgs(args)[0];
    const host = (target.host || 'localhost').toLowerCase();
    if (!target.path && !['127.0.0.1', 'localhost', '::1', '::ffff:127.0.0.1'].includes(host)) {
        const error = new Error('TAC Rocket.Chat only connects to local processes');
        error.code = 'ENETUNREACH';
        process.nextTick(() => this.destroy(error));
        return this;
    }
    return connect.apply(this, args);
};
const listen = Server.prototype.listen;
Server.prototype.listen = function(...args) {
    const target = args[0];
    if (target && typeof target === 'object' && target.port !== undefined) {
        args[0] = { ...target, host: '127.0.0.1' };
    } else if (typeof target === 'number' || (typeof target === 'string' && /^\\d+$/.test(target))) {
        args[0] = Number(target);
        if (typeof args[1] === 'string') args[1] = '127.0.0.1';
        else args.splice(1, 0, '127.0.0.1');
    }
    return listen.apply(this, args);
};
""")
    user = metadata["User"]
    entry = next(row.split(":") for row in (ROOT / "etc/passwd").read_text().splitlines()
                 if row.startswith(f"{user}:"))
    uid, gid = int(entry[2]), int(entry[3])
    upload = ROOT / "app/uploads"
    if upload.exists():
        shutil.rmtree(upload)
    upload.mkdir()
    os.chown(upload, uid, gid)
    workdir = metadata["WorkingDir"]
    assert (ROOT / workdir.lstrip("/") / "main.js").is_file()
    args = ["/usr/sbin/chroot", f"--userspec={uid}:{gid}", f"--groups={gid}", str(ROOT), "/bin/sh",
            "-c", 'cd "$1" && shift && exec "$@"', "rocketchat", workdir,
            *metadata["Entrypoint"], *metadata["Cmd"]]
    return args, env


def authenticate():
    status, data = http("/api/v1/login", "POST", {"user": ACTOR, "password": ACTOR})
    if status != 200 or data.get("status") != "success":
        raise RuntimeError(f"Pinned TAC actor could not authenticate (HTTP status {status}).")
    identity = data["data"]
    if identity.get("me", {}).get("username") not in (None, ACTOR):
        raise RuntimeError("Rocket.Chat authenticated an unexpected user.")
    token, user_id = identity["authToken"], identity["userId"]
    headers = {"X-Auth-Token": token, "X-User-Id": user_id}
    status, channel = http("/api/v1/channels.info?" + urlencode({"roomName": "general"}), headers=headers)
    if status != 200 or channel.get("success") is not True:
        raise RuntimeError(f"Could not read the official general channel (HTTP {status}).")
    room_id = channel["channel"]["_id"]
    status, history = http("/api/v1/channels.history?" + urlencode({"roomId": room_id}), headers=headers)
    if status != 200 or history.get("success") is not True:
        raise RuntimeError(f"Could not read benchmark chat history (HTTP {status}).")
    return token, user_id, room_id, len(history["messages"])


def isolate_notifications(database):
    settings = database["rocketchat_settings"]
    push = settings.find_one({"_id": "Push_enable"}, {"value": 1})
    audit = {
        "configured_integrations": database["rocketchat_integrations"].count_documents({}),
        "registered_push_device_tokens": database["_raix_push_app_tokens"].count_documents({}),
        "smtp_host_or_url_configured": any(row.get("value") for row in settings.find(
            {"_id": {"$in": ["SMTP_Host", "SMTP_Url", "SMTP_URL"]}}, {"value": 1}
        )),
        "push_runtime_override": False,
        "push_database_value": push.get("value") if push else None,
        "runtime_dns_resolver": "127.0.0.1",
        "runtime_tcp_peers": "localhost only",
    }
    if any(audit[key] for key in ("configured_integrations", "registered_push_device_tokens",
                                  "smtp_host_or_url_configured")):
        raise RuntimeError("Rocket.Chat snapshot contains an external notification destination.")
    return audit


def stop_process(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def main():
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    target=65536 if hard==resource.RLIM_INFINITY else min(65536,hard)
    if soft<target:
        resource.setrlimit(resource.RLIMIT_NOFILE,(target,hard))
    (OUTPUT/"nofile-limit.txt").write_text(str(resource.getrlimit(resource.RLIMIT_NOFILE)[0])+"\n")
    if WORK.parent != Path("/tmp") or not WORK.name.startswith("tac-rocketchat-five.") or WORK.is_symlink():
        raise ValueError("Unexpected disposable Rocket.Chat workspace.")
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop_supervisor)
    result = {"status": "starting", "started_at_utc": clock(), "version": VERSION, "mongo": "5.0.31"}
    processes, opened = {}, {}
    endpoint = OUTPUT / "endpoint.json"
    request = OUTPUT / "reset-request.json"
    endpoint.unlink(missing_ok=True)
    request.unlink(missing_ok=True)
    client = None

    def start(name, args, **options):
        if name in opened:
            opened[name].close()
        stream = (OUTPUT / (name + ".log")).open("wb")
        opened[name] = stream
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True, **options)
        processes[name] = process
        output("pids.json", {"supervisor": os.getpid(), **{key: p.pid for key, p in processes.items()}})
        return process

    def initialize(generation, require_empty):
        endpoint.unlink(missing_ok=True)
        result.update(status="restoring", generation=generation)
        if "rocketchat" in processes:
            stop_process(processes["rocketchat"])
        if require_empty:
            if client[DB].list_collection_names():
                raise RuntimeError("Require a clean Rocket.Chat database before benchmark restore.")
        else:
            client.drop_database(DB)
        log_name = "mongo-restore.log" if require_empty else "last-reset-restore.log"
        with (OUTPUT / log_name).open("wb") as stream:
            subprocess.run([str(WORK/"mongo-tools/usr/bin/mongorestore"), "--uri="+uri,
                            f"--archive={WORK/'db.dump'}", "--nsInclude=rocketchat.*"],
                           check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=105)
        db = client[DB]
        room = db["rocketchat_room"].find_one({"name": "general"}, {"_id": 1})
        actor = db["users"].find_one({"username": ACTOR}, {"_id": 1})
        if not room or not actor:
            raise RuntimeError("Official restore did not include both the general channel and the TAC actor.")
        isolate_notifications(db)
        result["fixture"] = {"release": "rocketchat-20241123", "general_present": True,
                             "actor_present": True, "database_collections": len(db.list_collection_names())}

        args, env = app_command()
        app = start("rocketchat", args, env=env)

        def exact_release():
            status, data = http("/api/info")
            observed = data.get("version")
            banner = (OUTPUT / "rocketchat.log").read_text(errors="replace")
            return observed if status == 200 and observed in {VERSION, "5.3"} and (
                f"Rocket.Chat Version: {VERSION}" in banner
            ) else None

        result["api_version"] = wait_for(app, exact_release, 210)
        result["banner_version_verified"] = VERSION
        token, user_id, room_id, count = authenticate()
        sockets = listeners()
        intended = {(address, port) for address, port in sockets if port in {PORT, DB_PORT}}
        loopback = {("0100007F", PORT), ("0100007F", DB_PORT)}
        if intended != loopback:
            raise RuntimeError("A Rocket.Chat service listener was not restricted to loopback.")
        result.update({
            "status": "ready", "ready_at_utc": clock(), "listener_check": "loopback only",
            "read_only_preflight": {"channel": "general", "history_count": count, "http": 200},
            "outbound_audit": isolate_notifications(db),
        })
        output("readiness.json", result)
        output("endpoint.json", {
            "port": PORT, "token": token, "user_id": user_id, "base_path": "/api/v1",
            "fixture": "official TAC Rocket.Chat db.dump from release rocketchat-20241123",
            "version": VERSION, "mongo_version": "5.0.31", "user_name": ACTOR,
            "general_room_id": room_id, "generation": generation,
        })
        print(f"Rocket.Chat {VERSION} ready for {generation}", flush=True)
        with (OUTPUT / "reset-history.jsonl").open("a") as history:
            history.write(json.dumps({"generation": generation, "ready_at_utc": result["ready_at_utc"],
                                      "snapshot_release": result["fixture"]["release"]}) + "\n")

    try:
        check_ports()
        WORK.chmod(0o755)
        database = WORK / "database"
        database.mkdir(mode=0o700, exist_ok=True)
        os.chown(database, 65534, 65534)
        mongo = start("mongodb", [str(WORK/"mongo/bin/mongod"), "--dbpath", str(database), "--bind_ip",
                                   "127.0.0.1", "--port", str(DB_PORT), "--replSet", REPLICA,
                                   "--wiredTigerCacheSizeGB", "0.25", "--nounixsocket",
                                   "--setParameter", "diagnosticDataCollectionEnabled=false"],
                      user=65534, group=65534, extra_groups=[])
        uri = f"mongodb://127.0.0.1:{DB_PORT}/?directConnection=true"
        client = MongoClient(uri, serverSelectionTimeoutMS=1000, connectTimeoutMS=700)
        wait_for(mongo, lambda: client.admin.command("ping")["ok"] == 1, 30)
        try:
            client.admin.command("replSetInitiate", {"_id": REPLICA, "members": [{
                "_id": 0, "host": f"localhost:{DB_PORT}"}]})
        except OperationFailure as error:
            if error.code != 23:
                raise
        wait_for(mongo, lambda: client.admin.command("hello").get("isWritablePrimary"), 45)
        result["mongo_primary"] = True
        initialize("initial", require_empty=True)
        while True:
            if any(process.poll() is not None for process in processes.values()):
                raise RuntimeError("A benchmark service exited while under supervision.")
            if request.is_file():
                generation = json.loads(request.read_text())["generation"]
                request.unlink()
                initialize(generation, require_empty=False)
            time.sleep(.2)
    except StopRequested:
        result["status"] = "stopped" if result["status"] == "ready" else "interrupted"
    except Exception as error:
        result.update(status="failed", error_type=type(error).__name__, error=str(error))
        print(f"Rocket.Chat startup or fixture reset failed: {type(error).__name__} {error}", flush=True)
    finally:
        endpoint.unlink(missing_ok=True)
        if client is not None:
            client.close()
        for process in reversed(list(processes.values())):
            stop_process(process)
        for stream in opened.values():
            stream.close()
        result["stopped_at_utc"] = clock()
        result["ports_closed"] = {str(port): closed(port) for port in (PORT, DB_PORT)}
        output("supervisor-result.json", result)
    return int(result["status"] != "stopped")


def reset():
    endpoint = OUTPUT / "endpoint.json"
    with (OUTPUT / "reset.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not endpoint.is_file():
            raise RuntimeError("Rocket.Chat startup has not passed readiness.")
        generation = uuid4().hex
        output("reset-request.json", {"generation": generation})
        deadline = time.monotonic() + 350
        while time.monotonic() < deadline:
            if (OUTPUT / "supervisor-result.json").is_file():
                raise RuntimeError("Rocket.Chat fixture reset terminated. Check supervisor-result.json.")
            try:
                current = json.loads(endpoint.read_text())
                if current.get("generation") == generation:
                    print(generation)
                    return 0
            except FileNotFoundError:
                pass
            time.sleep(.4)
        raise TimeoutError("Timed out waiting for renewed authenticated Rocket.Chat readiness.")


if __name__ == "__main__":
    raise SystemExit(reset() if sys.argv[1:] == ["--reset"] else main())
