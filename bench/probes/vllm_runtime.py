"""Self-contained vLLM 64k runtime activation helper (L1 internal, zero external collector_src dependency)."""
from __future__ import annotations

import os
from pathlib import Path
import shutil

REPO_ROOT = Path(__file__).resolve().parents[2]
STOCK_WAVEFORM_DIR = REPO_ROOT / "external_glue" / "waveform"
V3_OVERLAY_DIR = REPO_ROOT / "bench" / "probes" / "vllm_waveform_v3"


def _copy_writable_file(src: Path, dst: Path) -> None:
    """Copy file content without copying 0444 read-only mode bits, safely replacing existing read-only dst."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copyfile(src, dst)
    os.chmod(dst, 0o644)


def _copy_writable_tree(src_dir: Path, dst_dir: Path) -> None:
    """Recursively copy a directory tree with 0755 dirs and 0644 writable files (skipping __pycache__)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(dst_dir, 0o755)
    for child in src_dir.iterdir():
        if child.name == "__pycache__" or child.suffix == ".pyc":
            continue
        dst_child = dst_dir / child.name
        if child.is_dir():
            _copy_writable_tree(child, dst_child)
        else:
            _copy_writable_file(child, dst_child)


def stage_vllm_waveform_v3_dir(target_dir: Path | None = None) -> Path:
    """Stage stock waveform scripts overlaid with v3_64k_zerocopy worker & probe in /dev/shm."""
    if target_dir is None:
        uid = os.getuid() if hasattr(os, "getuid") else 0
        target_dir = Path(f"/dev/shm/wf_v3_{uid}")
    target_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(target_dir, 0o755)
    for item in STOCK_WAVEFORM_DIR.iterdir():
        if item.name == "__pycache__" or item.suffix == ".pyc":
            continue
        dst = target_dir / item.name
        if item.is_dir():
            _copy_writable_tree(item, dst)
        else:
            _copy_writable_file(item, dst)
    for name in ("serving_batch_worker.py", "serving_probe.py"):
        _copy_writable_file(V3_OVERLAY_DIR / name, target_dir / name)
    return target_dir


def apply_nonintrusive_64k_runtime_patches(max_model_len: int = 65536, shim_dir: Path | None = None) -> Path:
    """Activate staged v3_64k waveform directory and ensure swe_plugin client token budget matches max_model_len."""
    import bench.contracts as contracts
    import bench.harness.engine_manager as em_mod
    import bench.plugins.swe_plugin as swe_plugin

    staged = stage_vllm_waveform_v3_dir(shim_dir)
    os.environ["BENCH_WAVEFORM_DIR"] = str(staged)
    contracts.WAVEFORM_LEGACY_DIR = staged
    em_mod.WAVEFORM_LEGACY_DIR = staged

    target_expr = f"{int(max_model_len)} - count - 64"
    if target_expr not in swe_plugin._SWE_STAGE_SCRIPT:
        for cand in ("32768 - count - 64", "65536 - count - 64"):
            if cand in swe_plugin._SWE_STAGE_SCRIPT:
                swe_plugin._SWE_STAGE_SCRIPT = swe_plugin._SWE_STAGE_SCRIPT.replace(cand, target_expr)
                break
        else:
            raise RuntimeError("Could not locate client token cap expression in swe_plugin._SWE_STAGE_SCRIPT")
    return staged
