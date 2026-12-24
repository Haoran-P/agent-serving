"""ScienceAgentBench public requests and verified runtime assets for all supported tasks."""
from contextlib import contextmanager
import copy
import errno
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
from tempfile import NamedTemporaryFile
import zipfile


SAB_ASSETS_DIR = Path(os.environ.get("BENCH_SAB_ASSETS_DIR", str(Path(__file__).resolve().parent)))
DATA = Path(os.environ.get("BENCH_SAB_CATALOG_DATA", str(SAB_ASSETS_DIR / "catalog-data")))
ARCHIVE = Path(os.environ.get("SAB_VERIFIED_ARCHIVE", str(SAB_ASSETS_DIR / "benchmark_verified.zip")))
CACHE = DATA / ".checks"
EXPECTED_CATALOG = "64960b6f45e04164fc44bad3a3f4f4716d893b9ad8e3f8134afdc8d985fb9f64"


@lru_cache(maxsize=None)
def _document(name):
    assets_fingerprint()
    return json.loads((DATA / name).read_text())


@lru_cache(maxsize=1)
def assets_fingerprint():
    digest = hashlib.sha256()
    for name in ("assets.json", "index.json", "visual.json"):
        digest.update(hashlib.sha256((DATA / name).read_bytes()).digest())
    if digest.hexdigest() != EXPECTED_CATALOG:
        raise RuntimeError("SAB catalog metadata differs from the locked release")
    return digest.hexdigest()


def task_ids():
    return tuple(sorted(map(int, _document("index.json"))))


def get_task(task_id):
    return copy.deepcopy(_document("index.json")[str(int(task_id))]["task"])


def visual_spec(task_id):
    get_task(task_id)
    return [copy.deepcopy(row) for row in _document("visual.json") if row["task_id"] == int(task_id)]


def save_json(target, data):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as out:
        name = Path(out.name)
        try:
            json.dump(data, out, ensure_ascii=False, indent=2)
            out.write("\n")
            out.flush()
            name.replace(target)
        finally:
            name.unlink(missing_ok=True)


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _digest(stream):
    sha = hashlib.sha256()
    for block in iter(lambda: stream.read(4 << 20), b""):
        sha.update(block)
    return sha.hexdigest()


def _signature(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    # Unprivileged submissions may read these files but must never write them.
    expected_owners = {0, os.getuid()}
    if not stat.S_ISREG(info.st_mode) or info.st_uid not in expected_owners or info.st_mode & 0o222:
        return None
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def _restore(member, record, path):
    archive_path = Path(os.environ.get("SAB_VERIFIED_ARCHIVE", ARCHIVE))
    with zipfile.ZipFile(archive_path) as archive:
        info = archive.getinfo(member)
        if (info.file_size, info.CRC) != (record["size"], record["crc32"]):
            raise RuntimeError(f"Archive version mismatch for {member}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as target:
            name = Path(target.name)
            try:
                with archive.open(info, pwd=b"scienceagentbench") as source:
                    shutil.copyfileobj(source, target, 4 << 20)
                target.flush()
                with name.open("rb") as source:
                    if _digest(source) != record["sha256"]:
                        raise RuntimeError(f"Wrong archive contents for {member}")
                name.chmod(0o444)
                name.replace(path)
            finally:
                name.unlink(missing_ok=True)


def verified_asset(member):
    record = _document("assets.json")[member]
    path = DATA / "assets" / member
    key = hashlib.sha256(member.encode()).hexdigest()
    check = CACHE / (key + ".json")
    with locked(CACHE / (key + ".lock")):
        signature = _signature(path)
        expected = [record["sha256"], signature]
        if signature is not None:
            try:
                if json.loads(check.read_text()) == expected:
                    return path
            except (FileNotFoundError, ValueError):
                pass
        if signature is not None and signature[2] == record["size"]:
            with path.open("rb") as source:
                matches = _digest(source) == record["sha256"]
        else:
            matches = False
        if not matches:
            _restore(member, record, path)
        save_json(check, [record["sha256"], _signature(path)])
    return path


def stage_asset(member, target):
    """Materialize one verified file at the named destination in a prepared sandbox."""
    target = Path(target)
    source = verified_asset(member)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        with source.open("rb") as inp, target.open("xb") as out:
            shutil.copyfileobj(inp, out, 4 << 20)
        target.chmod(0o444)
    return target


def _write_matching(path, data):
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"Existing SAB input differs: {path}")
    else:
        save_json(path, data)


def prepare_inputs(run_dir, ids, model):
    """Validate inputs before generation; repeating the same initialization is safe."""
    run_dir = Path(run_dir).resolve()
    task_numbers = sorted(int(n) for n in ids)
    if not model or not task_numbers or len(set(task_numbers)) != len(task_numbers):
        raise ValueError("Expected a served model name and distinct task IDs")
    records = [_document("index.json")[str(n)] for n in task_numbers]
    rows = [r["task"] for r in records]
    identity = {"environment": assets_fingerprint(), "model": model, "task_ids": task_numbers}
    with locked(run_dir / ".sab-inputs.lock"):
        # Reserve this configuration before materializing any files, including on interruption.
        _write_matching(run_dir / "sab-inputs.json", identity)
        for member in sorted({m for row in rows for m in row["input_members"] + row["judge_members"]}):
            verified_asset(member)
        for n, record in zip(task_numbers, records):
            request = {**record["request"], "model": model}
            _write_matching(run_dir / "initial-requests" / str(n) / "request.json", request)
        _write_matching(run_dir / "schema.json", {str(n): r["schema"] for n,r in zip(task_numbers,records) if r["schema"] is not None})
        _write_matching(run_dir / "selection.json", {"split": "verified", "instance_ids": task_numbers, "tasks": rows})
    return copy.deepcopy(rows)
