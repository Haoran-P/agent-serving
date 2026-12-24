#!/usr/bin/env python3
"""Relocate unpacked offline Python environments across /root/phr, /dev/shm, and /var/tmp."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

MAX_TEXT_FILE_BYTES = 32 * 1024 * 1024


def build_rewriter(envs_root: Path, bench_home: Path):
    envs_root = envs_root.resolve()
    bench_home = bench_home.resolve()
    rt_root = envs_root.parent

    legacy_map: dict[str, str] = {
        "/root/phr/thunderagent-env/.conda/envs/thunderagent": str(envs_root / "thunderagent"),
        "/root/phr/thunderagent-env/.venvs/swe-eval": str(envs_root / "swe-eval"),
        "/root/phr/outputs/m0-smoke/bfcl/full-v4-qwen36/bfcl-venv": str(envs_root / "bfcl-venv"),
        "/root/phr/outputs/m0-smoke/tau/.venv": str(envs_root / "tau-venv"),
        "/root/phr/outputs/m0-smoke/tau/pythons/cpython-3.12-linux-x86_64-gnu": str(
            envs_root / "cpython-3.12"
        ),
        "/root/phr/outputs/m0-smoke/bfcl/official": str(bench_home / "assets/bfcl/official"),
        "/root/phr/outputs/m0-smoke/tau/source/upstream": str(
            bench_home / "assets/tau/source/upstream"
        ),
        "/root/phr/agent_serving_benchmark": str(bench_home / "repos/agent_serving_benchmark"),
        "/root/phr": str(bench_home),
    }
    legacy_alts = "|".join(re.escape(k) for k in sorted(legacy_map, key=len, reverse=True))
    combined_re = re.compile(
        rf"(?P<legacy>{legacy_alts})"
        r"|(?P<rt>/(?:dev/shm|var/tmp)/[^/\s\"':;,)]+/agent_serving_rt(?:/(?P<rtsub>envs|hot_bench))?)"
    )

    def _repl(match: re.Match[str]) -> str:
        leg = match.group("legacy")
        if leg is not None:
            return legacy_map[leg]
        sub = match.group("rtsub")
        if sub == "envs":
            return str(envs_root)
        if sub == "hot_bench":
            return str(bench_home)
        return str(rt_root)

    def rewrite_str(s: str) -> str:
        return combined_re.sub(_repl, s)

    return rewrite_str


def relocate_all(envs_root: Path, bench_home: Path) -> dict[str, object]:
    envs_root = envs_root.resolve()
    bench_home = bench_home.resolve()
    conda_py = envs_root / "thunderagent/bin/python"
    py312_bin = envs_root / "cpython-3.12/bin/python3.12"
    rewrite_str = build_rewriter(envs_root, bench_home)

    # 1. Fix bin/python* symlinks in venvs and hotpot-venv top-level alias
    for venv_name, target_py in (
        ("swe-eval", conda_py),
        ("bfcl-venv", conda_py),
        ("tau-venv", py312_bin),
    ):
        vbin = envs_root / venv_name / "bin"
        if not vbin.is_dir():
            continue
        for link_name in ("python", "python3"):
            p_link = vbin / link_name
            if p_link.is_symlink() or p_link.exists():
                p_link.unlink()
            p_link.symlink_to(target_py)

    hotpot_link = envs_root / "hotpot-venv"
    if (envs_root / "tau-venv").is_dir() and (hotpot_link.is_symlink() or not hotpot_link.exists()):
        if hotpot_link.is_symlink():
            hotpot_link.unlink()
        hotpot_link.symlink_to(envs_root / "tau-venv")

    # 2. Rewrite pyvenv.cfg, bin/* text shebangs, and site-packages/*.pth / _editable / direct_url.json
    rewritten_files = 0
    rewritten_links = 0
    for root_dir, _, files in os.walk(envs_root, followlinks=False):
        rpath = Path(root_dir)
        for fname in files:
            fpath = rpath / fname
            if fpath.is_symlink():
                raw_target = os.readlink(fpath)
                new_target = rewrite_str(raw_target)
                if new_target != raw_target:
                    fpath.unlink()
                    fpath.symlink_to(new_target)
                    rewritten_links += 1
                continue

            in_bin = rpath.name == "bin"
            is_cfg_or_pth = (
                fname == "pyvenv.cfg"
                or fname.endswith(".pth")
                or fname.endswith(".egg-link")
                or (fname.startswith("__editable__") and fname.endswith(".py"))
                or fname == "direct_url.json"
            )
            if not (in_bin or is_cfg_or_pth):
                continue
            try:
                st = fpath.stat()
                if st.st_size > MAX_TEXT_FILE_BYTES:
                    continue
                with fpath.open("rb") as f:
                    head = f.read(4)
                    if head.startswith(b"\x7fELF") or b"\x00" in head:
                        continue
                    raw = head + f.read()
                if (
                    b"/root/phr" not in raw
                    and b"/dev/shm/" not in raw
                    and b"/var/tmp/" not in raw
                ):
                    continue
                txt = raw.decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue

            new_txt = rewrite_str(txt)
            if new_txt != txt:
                mode = st.st_mode
                fpath.chmod(mode | 0o200)
                fpath.write_text(new_txt, encoding="utf-8")
                fpath.chmod(mode)
                rewritten_files += 1

    summary: dict[str, object] = {
        "envs_root": str(envs_root),
        "bench_home": str(bench_home),
        "rewritten_files": rewritten_files,
        "rewritten_symlinks": rewritten_links,
    }
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    relocate_all(Path(sys.argv[1]), Path(sys.argv[2]))
