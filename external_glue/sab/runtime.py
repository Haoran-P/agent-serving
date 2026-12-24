"""Install and verify the versioned, offline SAB execution environment."""
import errno
import fcntl
import hashlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path

STORE = Path(os.environ.get("BENCH_SAB_RUNTIME_STORE", str(Path(__file__).resolve().parent / "runtime-store-v3")))
LAYERS = ("lib", "lib64", "usr", "wheels", "proc")
MARKER = ".sab-runtime.sha256"
EXPECTED = "cabd464e2f70c79598bfd3cbd903cd061b1852ad2adc4536623ce5a15fa3d3b0"

QUICK_CHECKS = {
    "chroot_python.py": "1be1b6f44e7bbf2d537512b7dcd7d7a2ba2f4e451c4a012bae2aef7be0e1c1cb",
    "rootfs/wheels/scanpy/__init__.py": "2b9f4cbfbd7785467b5c465dc27aee954452a64c50351afe3d33dc8d858726c6",
    "rootfs/wheels/muon/__init__.py": "c627f967777548e0d11f36585f104f90305ae31a4a93f3ef1db60d3c258ee0f2",
    "rootfs/wheels/h5py/__init__.py": "23f92661084bd227615659414618fdf655e0558ff7ce1a739f4353b93899776a",
    "rootfs/wheels/rdkit/__init__.py": "eca4a895c02c16eadbe7887ed1463c7ed75b86b222f0843d1c090c331e7c40a7",
    "rootfs/wheels/torch/__init__.py": "fe825c99bf91627cc438ab1967e413f4efef8599de835fb71af926c15b07a223",
    "rootfs/wheels/rasterio/__init__.py": "fdee0c091582aa511b3832f8f986409822c4d7f8aea3eb3ecedeecbf8f4fa590",
    "rootfs/lib/x86_64-linux-gnu/libXrender.so.1": "2415c0b512d332522625bc65bcc5e05dba93c2e3418329ded2855111fb0cf723",
    "rootfs/wheels/modnet/__init__.py": "e86fe0897e9472ec1ea3bc393a27eda1799b34ba2a894feca1726853c6a22e66",
    "rootfs/proc/self/cmdline": "707946e72795c6b8365ec5361b59ddace830b68bb9a806c379fc4590da04be48",
    "rootfs/wheels/sitecustomize.py": "e5d9689aade6994793ff70028e6b48c75b90645aa33a564d82d00a957bc72c51",
    "rootfs/wheels/cartopy/__init__.py": "2d11abf8c51297534be089754a55a5c2101c4aba2572586b90e836e43839a51f",
    "rootfs/wheels/contextily/__init__.py": "b13d880ab197dada40ad1f93b3c52ee7ab0812d4c272fd096e1e536e80aa8cb0",
    "rootfs/wheels/phonopy/__init__.py": "d37c6574a13392c23a10e2e6268e3a709cbdcab4fd263f83d16a710f712ff265",
    "rootfs/wheels/skimage/__init__.py": "14152af6812c6f7c52472e5912f7fc5fc01ef40dbe9f9a3e50a5e8acb43d3091",
    "rootfs/wheels/tifffile/__init__.py": "084b0528805201fd52599f8ff5f89964a28f3485c8f4e7825e5a35be84f1d458",
    "rootfs/wheels/dgl/__init__.py": "cdd630152e7e6829fa27cec83616b9a9f2e2cecdac32f4c13e179ef70c15ac53",
    "rootfs/wheels/tensorflow/__init__.py": "3a9bb8646fa0be65ab34939e0bd7733fab5d41a091ca4d89b57cfaaa281b3635",
    "rootfs/wheels/oggm/__init__.py": "0ebb80460848059f170f2564da52529ffb584e326e1ed353d2657d75888d8d94",
    "rootfs/usr/share/cartopy/shapefiles/natural_earth/physical/ne_110m_coastline.prj": "3259f0e55290a82b1350646f604e8a7ee1e2136c0320a40fad838ab40819fff8",
    "rootfs/wheels/igraph/__init__.py": "9eee56584ca584e66308e0ef777e1b5b045f843af67d1829a39eeb899bde098b",
    "rootfs/wheels/leidenalg/__init__.py": "96e4962e15f4df759c322de69a91678fc1657c7bf03ea93925b7a746ea770d2e",
    "rootfs/wheels/joblib/_multiprocessing_helpers.py": "7fcf957fff2295d99d83df7578bcfcc64e032491534bf6dcae18fa0a04389715"
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint():
    """Return the pinned payload identity, validating the store manifest."""
    actual = sha256(STORE / "manifest.json")
    if actual != EXPECTED:
        raise ValueError(f"SAB runtime manifest mismatch in {STORE}")
    return actual


def _entries(root):
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(directory) / name
            yield path, path.relative_to(root).as_posix()


def _trusted_mode(path):
    attrs = path.lstat()
    if attrs.st_uid not in {0, os.getuid()} or (not stat.S_ISLNK(attrs.st_mode) and attrs.st_mode & 0o022):
        raise ValueError(f"SAB runtime file must be protected against candidate writes: {path}")
    return attrs


def _description(path, compare_to=None):
    attrs = _trusted_mode(path)
    mode = stat.S_IMODE(attrs.st_mode)
    if stat.S_ISLNK(attrs.st_mode):
        return ["link", os.readlink(path)]
    if stat.S_ISDIR(attrs.st_mode):
        return ["dir", mode]
    if not stat.S_ISREG(attrs.st_mode):
        raise ValueError(f"Invalid SAB runtime payload type: {path}")
    if compare_to is not None:
        store_path, store_record = compare_to
        if attrs.st_ino == store_path.stat().st_ino and attrs.st_dev == store_path.stat().st_dev:
            return ["file",mode,attrs.st_size,store_record[3]]
    return ["file",mode,attrs.st_size,sha256(path)]


def _managed_entries(root):
    for name in LAYERS:
        layer = root / name
        if layer.is_symlink() or not layer.is_dir():
            raise ValueError(f"Missing SAB runtime directory: {layer}")
        yield layer, name
        for path, relative in _entries(layer):
            yield path, name + "/" + relative


def _check_tree(root, records, source=None):
    seen = set()
    for path, relative in _managed_entries(root):
        record = records.get(relative)
        if record is None:
            raise ValueError(f"Unpinned SAB runtime file: {path}")
        peer = (source/relative,record) if source is not None and record[0]=="file" else None
        if _description(path,peer) != record:
            raise ValueError(f"SAB runtime file changed: {path}")
        seen.add(relative)
    missing = records.keys() - seen
    if missing:
        raise ValueError(f"SAB runtime file missing: {root / min(missing)}")


def verify_store():
    identity = fingerprint()
    manifest = json.loads((STORE / "manifest.json").read_text())
    for name,digest in manifest["metadata"].items():
        if sha256(STORE / name) != digest:
            raise ValueError(f"SAB runtime metadata changed: {name}")
    _check_tree(STORE / "rootfs", manifest["entries"])
    return identity


def _clone(src,dst):
    try:
        return os.link(src,dst)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        return shutil.copy2(src,dst)


def _seed(dev):
    dev.mkdir(mode=0o755)
    shm=dev/"shm"
    shm.mkdir(mode=0o1733)
    shm.chmod(0o1733)
    seed=dev/"urandom"
    try:
        os.mknod(seed,stat.S_IFCHR|0o444,os.makedev(1,9))
        with seed.open("rb", buffering=0) as stream:
            if len(stream.read(1))!=1:
                raise OSError(errno.EIO,"Unreadable kernel random source")
    except PermissionError:
        if seed.exists():
            seed.unlink()
        # Some container runtimes deny creating device nodes. The finite fallback
        # is fresh for each run; scientific packages also have the getrandom syscall.
        with seed.open("xb") as stream:
            stream.write(os.urandom(1<<20))
        seed.chmod(0o444)


def _check_seed(root):
    shm=root/"dev/shm"
    if shm.is_symlink() or not shm.is_dir() or shm.stat().st_uid not in {0, os.getuid()} or stat.S_IMODE(shm.stat().st_mode) not in {0o1733, 0o1777, 0o755, 0o733}:
        raise ValueError(f"Invalid run-local SAB shared-memory directory: {shm}")
    seed=root/"dev/urandom"
    if (root/"dev").is_symlink() or seed.is_symlink():
        raise ValueError(f"Invalid SAB entropy source: {seed}")
    _trusted_mode(root/"dev")
    meta=_trusted_mode(seed)
    kernel=stat.S_ISCHR(meta.st_mode) and meta.st_rdev==os.makedev(1,9)
    fallback=stat.S_ISREG(meta.st_mode) and meta.st_size==(1<<20) and not (meta.st_mode & 0o222)
    if not (kernel or fallback):
        raise ValueError(f"Incompatible SAB entropy source: {seed}")


def install(run_dir: Path) -> str:
    """Prepare a fresh run. Retain task subdirectories in an already provisioned run."""
    run_dir = Path(run_dir).resolve()
    if run_dir==STORE or STORE in run_dir.parents:
        raise ValueError("Use a run directory outside the SAB runtime store")
    run_dir.mkdir(parents=True,exist_ok=True)
    root=run_dir/"rootfs"
    launcher=run_dir/"chroot_python.py"
    with (run_dir/".sab-runtime.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        identity=verify_store()
        manifest=json.loads((STORE/"manifest.json").read_text())
        if launcher.is_symlink() or (launcher.exists() and
                (not launcher.is_file() or sha256(launcher)!=manifest["metadata"]["chroot_python.py"])):
            raise ValueError(f"Incompatible existing SAB launcher: {launcher}")
        if root.is_symlink():
            raise ValueError(f"Invalid SAB runtime path: {root}")
        if root.exists():
            receipt=root/MARKER
            if receipt.is_symlink() or not receipt.is_file() or receipt.read_text().strip()!=identity:
                raise ValueError(f"Refusing to mix an existing unregistered or different SAB environment: {root}")
            _trusted_mode(root)
            _trusted_mode(receipt)
            _check_seed(root)
            _check_tree(root,manifest["entries"],STORE/"rootfs")
            if not launcher.is_file():
                raise ValueError(f"Missing installed SAB launcher: {launcher}")
            return identity
        with tempfile.TemporaryDirectory(prefix=".sab-install-",dir=run_dir) as temp:
            staging=Path(temp)
            staged_root=staging/"rootfs"
            staged_root.mkdir(mode=0o755)
            for name in LAYERS:
                shutil.copytree(STORE/"rootfs"/name,staged_root/name,copy_function=_clone,symlinks=True)
            _seed(staged_root/"dev")
            receipt=staged_root/MARKER
            receipt.write_text(identity+"\n")
            receipt.chmod(0o444)
            shutil.copy2(STORE/"chroot_python.py",staging/"chroot_python.py")
            os.replace(staging/"chroot_python.py",launcher)
            os.rename(staged_root,root)
        return identity


def ensure_installed(run_dir: Path) -> str:
    """Check the prepared release for an evaluation subprocess in constant-sized work."""
    directory=Path(run_dir).resolve()
    root=directory/"rootfs"
    if not root.exists() and not root.is_symlink():
        return install(directory)
    receipt=root/MARKER
    if (root.is_symlink() or receipt.is_symlink() or not receipt.is_file()
            or receipt.read_text().strip()!=EXPECTED):
        raise ValueError(f"Missing or incompatible SAB environment: {root}")
    _trusted_mode(root)
    _trusted_mode(receipt)
    _check_seed(root)
    for name in LAYERS:
        layer=root/name
        if layer.is_symlink() or not layer.is_dir():
            raise ValueError(f"Invalid SAB runtime directory: {layer}")
        _trusted_mode(layer)
    exe=root/"proc/self/exe"
    if not exe.is_symlink() or os.readlink(exe)!="/usr/bin/python3.10":
        raise ValueError(f"Invalid private TensorFlow compatibility file: {exe}")
    for relative,expected_sha in QUICK_CHECKS.items():
        file=directory/relative
        if (file.is_symlink() or not file.is_file()
                or not stat.S_ISREG(_trusted_mode(file).st_mode) or sha256(file)!=expected_sha):
            raise ValueError(f"SAB runtime preflight mismatch: {file}")
    return EXPECTED
