"""Legacy offline stub adapters (`TACStubPlugin`, `HotpotQAStubPlugin`).

Retained for backwards compatibility alongside the active `TACPlugin`
(`bench.plugins.tac_plugin`) and `HotpotQAPlugin` (`bench.plugins.hotpotqa_plugin`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from bench.contracts import BenchmarkPlugin, GradeResult, OnlineRunResult


class _OfflineStubPlugin(BenchmarkPlugin):
    """Base placeholder raising a clear diagnostic when invoked in offline runs."""

    family: str = ""
    reason: str = ""

    def _unsupported(self, stage: str) -> NotImplementedError:
        return NotImplementedError(
            f"Benchmark family {self.family!r} ({stage}) is a stub in the offline "
            f"reproducible milestone: {self.reason}"
        )

    def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
        raise self._unsupported("prepare")

    def run_online(
        self,
        run_task_id: str,
        case_id: str,
        priority: str,
        workdir: Path,
        gateway_url: str,
        timeout_s: float = 1800.0,
    ) -> OnlineRunResult:
        raise self._unsupported("run_online")

    def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
        raise self._unsupported("grade")

    def cleanup(self, case_id: str, workdir: Path) -> dict[str, Any]:
        return {"cleaned": True, "family": self.family, "stub": True}


class TACStubPlugin(_OfflineStubPlugin):
    """Legacy stub adapter for TheAgentCompany (`tac`)."""

    family = "tac"
    reason = "requires stateful external ownCloud service containers"


class HotpotQAPlugin(_OfflineStubPlugin):
    """Stub adapter for VIA HotpotQA (`hotpotqa`)."""

    family = "hotpotqa"
    reason = "requires live external Wikipedia network retrieval"


HotpotQAStubPlugin = HotpotQAPlugin

__all__ = [
    "HotpotQAPlugin",
    "TACStubPlugin",
    "HotpotQAStubPlugin",
]
