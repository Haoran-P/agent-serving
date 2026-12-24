"""Pluggable Benchmark Adapters (Layer 1 Plugins)."""
from __future__ import annotations

from bench.plugins.bfcl_plugin import BFCLPlugin
from bench.plugins.hotpotqa_plugin import HotpotQAPlugin, list_hotpotqa_inventory
from bench.plugins.registry import get_plugin, list_plugins
from bench.plugins.sab_plugin import SABPlugin
from bench.plugins.stubs import HotpotQAStubPlugin, TACStubPlugin
from bench.plugins.swe_plugin import SWEPlugin
from bench.plugins.tac_plugin import TACPlugin, list_tac_inventory
from bench.plugins.tau_plugin import TauPlugin

__all__ = [
    "BFCLPlugin",
    "SABPlugin",
    "SWEPlugin",
    "TauPlugin",
    "TACPlugin",
    "TACStubPlugin",
    "HotpotQAPlugin",
    "HotpotQAStubPlugin",
    "get_plugin",
    "list_plugins",
    "list_tac_inventory",
    "list_hotpotqa_inventory",
]
