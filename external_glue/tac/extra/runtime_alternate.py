"""Lifecycle for the pinned TAC Rocket.Chat fixture and original Sotopia colleagues."""

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit


HERE = Path('/root/phr/outputs/m0-smoke/tac/qwen36-tac-env-repair/npc_runtime')
PRIOR = HERE.parent.parent / "deepseek-v4-flash-npc-judge-validation"
REVISION = "98b68ef82a47690c316f42fddb05baafaab56851"
CACHE = Path("/tmp/tac-smoke.cLUdTb")
SOURCE = CACHE / f"TheAgentCompany-{REVISION}"
TAC_PYTHON = CACHE / "chroot/bundle/rootfs/usr/local"
NPC_SOURCE = SOURCE / "workspaces/base_image/npc"
RUNNER = NPC_SOURCE / "run_one_npc.py"
CREDENTIALS = NPC_SOURCE / "npc_credential.json"
DEFINITIONS = SOURCE / "servers/rocketchat/npc/npc_definition.json"
MONGO_DEPS = HERE.parent.parent / "qwen36-rocketchat-all.2QAdU5HB/python-deps"
PINNED = {
    RUNNER: "d77d18d72d8ecb9cef85c4314e6429ec9d0e605c08852fd50ef2e0a328dcbbe9",
    NPC_SOURCE / "server.py": "ae3f6b94efe35f7fb12364b09dc5deb2269f099c2a0d87bc70fd897f25d176d6",
    DEFINITIONS: "ce5aa6651c9471a99ee647a55c6a41b0332f672a9e2cf0e37db7caccca2a876a",
}
ROCKET_PORT = 13001
MONGO_PORT = 27028
REDIS_PORT = 18093
REDIS_LAYER_HASH = "683077c6ca59b55fdb8c29f5f5da9090fd5636a4f16c51f2b5b07f0da6eb8995"
MODEL = "openai/deepseek-flash"
CHAT_HTTP_STATUS = re.compile(r'HTTP Request: POST .*?/chat/completions .*?HTTP/\d(?:\.\d)? (\d{3})')


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, payload):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    Path(stream.name).replace(path)


def private_log(path):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    return os.fdopen(descriptor, "w", encoding="utf-8", buffering=1)


def process_env():
    return {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}


def tac_python_env():
    return {**process_env(), "PYTHONHOME": str(TAC_PYTHON),
            "LD_LIBRARY_PATH": str(TAC_PYTHON / "lib"),
            "REDIS_OM_URL": f"redis://127.0.0.1:{REDIS_PORT}"}


def is_open(port):
    with socket.socket() as probe:
        probe.settimeout(.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def wait_for(process, predicate, timeout, message):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{message} Process exited with status {process.returncode}.")
        result = predicate()
        if result:
            return result
        time.sleep(.25)
    raise TimeoutError(message)


def signal_process(process, signum):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass


def reap(process, timeout=8):
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        signal_process(process, signal.SIGKILL)
        return process.wait(timeout=5)


class NpcProcess:
    def __init__(self, name, scenario, directory, provider, redactions):
        self.name = name
        self.ready = threading.Event()
        self.provider_statuses = Counter()
        self.log_path = directory / (name.replace(" ", "-").lower() + ".log")
        env = {
            **tac_python_env(), **provider,
            "BOT_URL": f"http://127.0.0.1:{ROCKET_PORT}",
            "AGENT_USERNAME": "theagentcompany",
            "CREDENTIAL_FILE_PATH": str(CREDENTIALS),
            "SCENARIOS_FILE_PATH": str(scenario),
        }
        argv = [str(TAC_PYTHON / "bin/python3"), str(HERE / "npc_entry.py"), str(RUNNER), name]
        self.process = subprocess.Popen(
            argv, cwd=NPC_SOURCE, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, start_new_session=True, text=True, errors="replace",
        )
        self.reader = threading.Thread(target=self.capture, args=(redactions,), daemon=True)
        self.reader.start()

    def capture(self, redactions):
        logged_in = False
        with self.process.stdout as source, private_log(self.log_path) as output:
            for line in source:
                status = CHAT_HTTP_STATUS.search(line)
                if status:
                    self.provider_statuses[status.group(1)] += 1
                if "Login successful! User info:" in line:
                    output.write("Login successful. Rocket.Chat account details omitted.\n")
                    continue
                if "RocketChat Agent Listening" in line:
                    logged_in = True
                if logged_in and "No message received, waiting..." in line:
                    self.ready.set()
                for value in redactions:
                    line = line.replace(value, "[redacted]")
                output.write(line)


class NpcRuntime:
    def __init__(self, directory=HERE):
        self.directory = Path(directory).resolve()
        self.rocket_dir = self.directory / "rocket-runtime"
        self.endpoint_path = self.rocket_dir / "endpoint.json"
        self.rocket_script = self.rocket_dir / "launch_benchmark.py"
        self.rocket_env = {**process_env(), "PYTHONPATH": str(MONGO_DEPS)}
        self.rocket = self.redis = self.lock = self.rocket_work = None
        self.active_task = False
        self.first_generation = True

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()

    def start(self):
        if self.lock is not None:
            raise RuntimeError("The NPC runtime is already active.")
        self.rocket_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = (self.directory / "lifecycle.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.lock.close()
            self.lock = None
            raise
        try:
            self._start_services()
            return self
        except BaseException:
            self.stop()
            raise

    def _start_services(self):
        self.first_generation = True
        for port in (ROCKET_PORT, MONGO_PORT, REDIS_PORT):
            if is_open(port):
                raise RuntimeError(f"The dedicated loopback port {port} is already in use.")
        for file, expected in PINNED.items():
            if digest(file) != expected:
                raise RuntimeError(f"Pinned TAC source has an unexpected digest: {file.name}.")

        rocket_provenance = PRIOR / "rocket-runtime"
        prior_rocket_work = Path((rocket_provenance / "temporary-path.txt").read_text().strip())
        seed = json.loads((rocket_provenance / "seed-provenance.json").read_text())
        redis_provenance = PRIOR / "redis-runtime"
        redis_work = Path((redis_provenance / "temporary-path.txt").read_text().strip())
        if digest(prior_rocket_work / "db.dump") != seed["sha256"]:
            raise RuntimeError("The Rocket.Chat seed archive digest does not match provenance.")
        if digest(redis_work / "redis-stack-image-layer.tar.gz") != REDIS_LAYER_HASH:
            raise RuntimeError("The Redis Stack image-layer digest does not match provenance.")

        self.rocket_work = Path(tempfile.mkdtemp(prefix="tac-rocketchat-five.retry70."))
        subprocess.run(["cp", "-a", "--reflink=auto", str(prior_rocket_work / "bundle"),
                        str(self.rocket_work / "bundle")], check=True, env=process_env())
        for name in ("mongo", "mongo-tools", "db.dump"):
            (self.rocket_work / name).symlink_to((prior_rocket_work / name).resolve())
        shutil.copyfile(Path(__file__).with_name("rocket_supervisor_alt.py"), self.rocket_script)
        for file in ("image-provenance.json", "seed-provenance.json"):
            shutil.copyfile(rocket_provenance / file, self.rocket_dir / file)
        shutil.copyfile(redis_provenance / "provenance.json", self.directory / "redis-provenance.json")
        (self.rocket_dir / "temporary-path.txt").write_text(f"{self.rocket_work}\n")
        for name in ("readiness.json", "supervisor-result.json", "endpoint.json"):
            (self.rocket_dir / name).unlink(missing_ok=True)

        with private_log(self.rocket_dir / "supervisor.log") as log:
            self.rocket = subprocess.Popen(
                [sys.executable, str(self.rocket_script)], env=self.rocket_env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )

        prefix = redis_work / "opt/redis-stack"
        self.redis_cli = prefix / "bin/redis-cli"
        redis_argv = [
            str(prefix / "bin/redis-server"), "--bind", "127.0.0.1", "--port", str(REDIS_PORT),
            "--protected-mode", "yes", "--save", "", "--appendonly", "no",
            "--loadmodule", str(prefix / "lib/redisearch.so"),
            "--loadmodule", str(prefix / "lib/rejson.so"),
        ]
        with private_log(self.directory / "redis.log") as log:
            self.redis = subprocess.Popen(redis_argv, cwd=self.directory, env=process_env(),
                                          stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True)
        wait_for(self.redis, lambda: self._redis_command("PING") == "PONG", 15,
                 "Redis Stack failed its loopback PING check.")
        seeding = subprocess.run(
            [str(TAC_PYTHON / "bin/python3"), str(HERE / "seed_redis.py"), str(DEFINITIONS)],
            env=tac_python_env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=NPC_SOURCE, text=True, timeout=90,
        )
        with private_log(self.directory / "seed-redis.log") as log:
            log.write(seeding.stderr)
        if seeding.returncode:
            raise RuntimeError("The original TAC profiles could not be seeded in Redis Stack.")
        self.profiles = json.loads(seeding.stdout.splitlines()[-1])
        if len(self.profiles["profiles"]) != 18:
            raise RuntimeError("Redis Stack did not contain all 18 original TAC profiles.")
        wait_for(self.rocket, self.endpoint_path.is_file, 275,
                 "Rocket.Chat failed authenticated fixture readiness.")
        write_json(self.directory / "service-readiness.json", {
            "ready_at_utc": now(), "tac_revision": REVISION,
            "rocket_generation": self._endpoint()["generation"], "redis": self.profiles,
            "rocket_supervisor_sha256": digest(self.rocket_script), "redis_layer_sha256": REDIS_LAYER_HASH,
            "runner_sha256": digest(RUNNER), "terminal_adapter_sha256": digest(HERE / "npc_entry.py"),
            "rocket_pid": self.rocket.pid, "redis_pid": self.redis.pid,
        })

    def _redis_command(self, *args):
        result = subprocess.run(
            [str(self.redis_cli), "-h", "127.0.0.1", "-p", str(REDIS_PORT), *args],
            env=process_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    def _endpoint(self):
        endpoint = json.loads(self.endpoint_path.read_text())
        if endpoint["port"] != ROCKET_PORT or endpoint["version"] != "5.3.0":
            raise RuntimeError("Unexpected Rocket.Chat fixture endpoint.")
        return endpoint

    def reset(self):
        if self.rocket is None or self.rocket.poll() is not None:
            raise RuntimeError("The Rocket.Chat supervisor is not running.")
        if self._redis_command("DBSIZE") != str(self.profiles["keys"]):
            raise RuntimeError("The disposable Redis profile store changed between TAC tasks.")
        if self.first_generation:
            self.first_generation = False
            return self._endpoint()["generation"]
        reset = subprocess.run([sys.executable, str(self.rocket_script), "--reset"], env=self.rocket_env,
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=355)
        if reset.returncode or self._endpoint()["generation"] != reset.stdout.strip():
            raise RuntimeError("The pinned Rocket.Chat fixture could not be reset for the next task.")
        return reset.stdout.strip()

    def _npc_provider(self):
        key = os.environ.get("LITELLM_API_KEY")
        base = os.environ.get("LITELLM_BASE_URL", "")
        parsed = urlsplit(base)
        if (not key or not parsed.hostname or parsed.username or parsed.password or parsed.query
                or parsed.fragment or "@" in base or parsed.scheme not in {"http", "https"}):
            raise RuntimeError("NPC startup requires LITELLM_API_KEY and a credential-free LITELLM_BASE_URL.")
        if parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise RuntimeError("The NPC inference endpoint requires HTTPS outside loopback.")
        if os.environ.get("LITELLM_MODEL", MODEL) != MODEL:
            raise RuntimeError(f"The requested TAC NPC model is {MODEL}.")
        transport = {}
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy",
                     "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE"):
            if name in os.environ:
                transport[name] = os.environ[name]
        no_proxy = os.environ.get("no_proxy", os.environ.get("NO_PROXY", ""))
        no_proxy = ",".join(filter(None, [no_proxy, "127.0.0.1", "localhost", "::1"]))
        transport.update(NO_PROXY=no_proxy, no_proxy=no_proxy)
        return {**transport, "LITELLM_API_KEY": key, "LITELLM_BASE_URL": base, "LITELLM_MODEL": MODEL}

    @contextmanager
    def task(self, slug, task_output_dir):
        if self.active_task:
            raise RuntimeError("Rocket.Chat tasks must run serially in the dedicated fixture.")
        if not re.fullmatch("[a-z0-9][a-z0-9-]*", slug):
            raise ValueError("Expected a pinned TAC task slug.")
        source_task = SOURCE / "workspaces/tasks" / slug
        if not source_task.is_dir():
            raise ValueError(f"Unknown pinned TAC task: {slug}.")
        scenario = source_task / "scenarios.json"
        contacts = list(json.loads(scenario.read_text())) if scenario.is_file() else []
        credentials = json.loads(CREDENTIALS.read_text()) if contacts else {}
        provider = self._npc_provider() if contacts else {}
        if any(name not in credentials or name not in self.profiles["profiles"] for name in contacts):
            raise RuntimeError(f"Pinned NPC directory or profile is missing a {slug} scenario colleague.")
        redactions = {row["password"] for row in credentials.values() if row["password"]}
        if contacts:
            redactions.add(provider["LITELLM_API_KEY"])
        redactions = sorted(redactions, key=len, reverse=True)

        audit_dir = Path(task_output_dir) / "npc"
        audit_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        evidence = audit_dir / "lifecycle.json"
        audit = {
            "task": slug, "started_at_utc": now(), "status": "starting",
            "scenario_sha256": digest(scenario) if contacts else None, "colleagues": contacts,
            "original_runner_sha256": PINNED[RUNNER],
            "model": MODEL if contacts else None,
            "sotopia_terminal_model_substitution": {
                "upstream": "gpt-4", "effective": MODEL,
                "site": "server.ReachGoalLLMEvaluator",
                "adapter_sha256": digest(HERE / "npc_entry.py"),
            } if contacts else None,
        }
        self.active_task = True
        processes = []
        try:
            audit["rocket_generation"] = self.reset()
            for name in contacts:
                processes.append(NpcProcess(name, scenario, audit_dir, provider, redactions))
            for child in processes:
                wait_for(child.process, child.ready.is_set, 85,
                         f"NPC {child.name} did not enter its original Rocket.Chat polling loop.")
            audit.update(status="ready", ready_at_utc=now(),
                         pids={child.name: child.process.pid for child in processes})
            write_json(evidence, audit)
            yield audit
            failures = {child.name: child.process.returncode for child in processes
                        if child.process.poll() not in (None, 0)}
            if failures:
                raise RuntimeError(f"NPC process failure during {slug}: {failures}.")
            audit["status"] = "stopped"
        except BaseException as error:
            audit.update(status="failed", error_type=type(error).__name__)
            raise
        finally:
            try:
                for child in processes:
                    signal_process(child.process, signal.SIGTERM)
                for child in processes:
                    reap(child.process)
                    child.reader.join(timeout=5)
                audit["exit_codes"] = {child.name: child.process.returncode for child in processes}
                audit["completion_http_status_counts"] = {
                    child.name: dict(child.provider_statuses) for child in processes
                }
                audit["stopped_at_utc"] = now()
                audit["all_reaped"] = all(child.process.poll() is not None for child in processes)
                write_json(evidence, audit)
            finally:
                self.active_task = False

    def stop(self):
        if self.lock is None:
            return
        try:
            children = [p for p in (self.rocket, self.redis) if p is not None]
            for child in children:
                signal_process(child, signal.SIGTERM)
            for child in children:
                reap(child, timeout=45)
            if self.rocket_work is not None:
                shutil.rmtree(self.rocket_work)
                self.rocket_work = None
            write_json(self.directory / "service-cleanup.json", {
                "stopped_at_utc": now(),
                "rocket_supervisor_exit": self.rocket.returncode if self.rocket is not None else None,
                "redis_exit": self.redis.returncode if self.redis is not None else None,
                "ports_closed": {str(port): not is_open(port) for port in (ROCKET_PORT, MONGO_PORT, REDIS_PORT)},
                "endpoint_removed": not self.endpoint_path.exists(),
            })
        finally:
            self.rocket = self.redis = None
            self.lock.close()
            self.lock = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("task_output_dir", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    command = options.command[1:] if options.command[:1] == ["--"] else options.command
    if not command:
        parser.error("provide a task command after --")

    def interrupted(signum, _):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    with NpcRuntime() as runtime, runtime.task(options.task, options.task_output_dir):
        child_env = {key: value for key, value in os.environ.items()
                     if key not in {"LITELLM_API_KEY", "CUSTOM_API_KEY", "OPENAI_API_KEY"}}
        child_env["TAC_ROCKET_ENDPOINT"] = str(runtime.endpoint_path)
        return subprocess.run(command, env=child_env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
