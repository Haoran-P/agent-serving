"""Central registry for Layer 1 `BenchmarkPlugin` implementations."""
from __future__ import annotations

from bench.contracts import ALL_FAMILIES, BenchmarkPlugin
from bench.plugins.bfcl_plugin import BFCLPlugin
from bench.plugins.hotpotqa_plugin import HotpotQAPlugin
from bench.plugins.sab_plugin import SABPlugin
from bench.plugins.swe_plugin import SWEPlugin
from bench.plugins.tac_plugin import TACPlugin
from bench.plugins.tau_plugin import TauPlugin


class UnknownBenchmarkError(KeyError, ValueError):
    """Raised when requesting an unregistered benchmark family."""


_REGISTRY: dict[str, BenchmarkPlugin] = {
    "swe": SWEPlugin(),
    "sab": SABPlugin(),
    "tau": TauPlugin(),
    "bfcl": BFCLPlugin(),
    "tac": TACPlugin(),
    "hotpotqa": HotpotQAPlugin(),
}

if set(_REGISTRY) != set(ALL_FAMILIES):
    raise RuntimeError(
        f"Plugin registry mismatch against contracts.ALL_FAMILIES: "
        f"{sorted(_REGISTRY)} vs {sorted(ALL_FAMILIES)}"
    )


def get_plugin(family: str) -> BenchmarkPlugin:
    """Return the registered `BenchmarkPlugin` instance for `family`."""
    plugin = _REGISTRY.get(family)
    if plugin is None:
        raise UnknownBenchmarkError(
            f"Unknown benchmark family {family!r}; expected one of {sorted(_REGISTRY)}"
        )
    return plugin


def list_plugins() -> dict[str, BenchmarkPlugin]:
    """Return a shallow copy of all registered `BenchmarkPlugin` instances."""
    return dict(_REGISTRY)


__all__ = [
    "UnknownBenchmarkError",
    "get_plugin",
    "list_plugins",
]
