"""Regression tests for SWE rootless proot VFS isolation & swebench pre_install restoration."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from bench.plugins.swe_plugin import _SWE_STAGE_SCRIPT, SWEPlugin


class TestSWEContainerSemantics(unittest.TestCase):
    def test_stage_script_restores_pre_install_sed_commands_after_git_reset(self) -> None:
        self.assertIn("pre_install_seds", _SWE_STAGE_SCRIPT)
        self.assertIn('cmd.lstrip().startswith("sed -i ")', _SWE_STAGE_SCRIPT)
        compile(_SWE_STAGE_SCRIPT, "<_SWE_STAGE_SCRIPT>", "exec")

    def test_swe_chroot_exec_mounts_isolated_vfs_and_suppresses_rerunfailures_only_when_present(self) -> None:
        chroot_inner = (
            Path(__file__).resolve().parents[1] / "external_glue/swe/swe_chroot_exec.py"
        )
        src = chroot_inner.read_text(encoding="utf-8")
        compile(src, str(chroot_inner), "exec")
        for expected_mount in (
            '"/dev/null:/dev/null"',
            '"/dev/zero:/dev/zero"',
            '"/dev/urandom:/dev/urandom"',
            '"/dev/random:/dev/random"',
            '"/proc:/proc"',
            'f"{private_shm}:/dev/shm"',
        ):
            self.assertIn(expected_mount, src)
        self.assertIn("pytest_rerunfailures*", src)
        self.assertIn('"-p no:rerunfailures"', src)

    def test_cleanup_removes_private_swe_shm_directory(self) -> None:
        plugin = SWEPlugin()
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp) / "seq_42"
            workdir.mkdir(parents=True, exist_ok=True)
            from bench.plugins._sandbox_reap import _allocate_swe_uid
            uid = _allocate_swe_uid(workdir)
            priv_shm = Path(f"/dev/shm/swe_shm_{os.getuid()}_{uid}")
            priv_shm.mkdir(parents=True, exist_ok=True)
            (priv_shm / "sem.test").write_bytes(b"1")
            with mock.patch("bench.plugins.swe_plugin._kill_processes_by_uid", return_value=0):
                res = plugin.cleanup("sphinx-doc__sphinx-8273", workdir)
            self.assertTrue(res["cleaned"])
            self.assertFalse(priv_shm.exists())


if __name__ == "__main__":
    unittest.main()
