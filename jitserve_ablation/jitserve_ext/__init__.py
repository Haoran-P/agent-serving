"""Paper-faithful `JITServe` (`arXiv:2504.20068`) Layer-2 Gateway Scheduling Package (`jitserve_ext` v3).

Policies provided (`bench.contracts.SchedulerPolicy` plugins):
  - `JITServePolicy`  : Hold-out 32-tree QRF + Dynamic Pattern-Graph Sub-Deadline + Gateway Full-Slot GMAX
  - `EDFPolicy`       : Earliest-Deadline-First (`JITServe Appendix D.1.1`) under identical batch cap `B`
  - `LASPolicy`       : Least-Attained-Service (`JITServe §4.1`) under identical batch cap `B`
  - `FCFSGatedPolicy` : Pure FIFO under identical batch cap `B` (isolates concurrency-cap vs GMAX gain)
"""
from __future__ import annotations

from typing import Any

__all__ = ["JITServePolicy", "EDFPolicy", "LASPolicy", "FCFSGatedPolicy"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from jitserve_ext import policy as _policy

        return getattr(_policy, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
