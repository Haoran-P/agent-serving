"""Benchmark Harness, Arrival Dispatcher, SLO Evaluator, and Waveform Renderer (Layer 1)."""
from __future__ import annotations

from bench.harness.engine_manager import EngineManager, query_gpus, select_idle_gpu
from bench.harness.evaluator import evaluate_run, nearest_rank_quantile, summarize_distribution
from bench.harness.orchestrator import run_benchmark
from bench.harness.scenario_builder import (
    COMMON_BATCH_SPECS,
    SMOKE4_SPECS,
    SUPPORTED_SCENARIOS,
    build_scenario_arrivals,
    load_solo_profiles,
    read_arrivals_csv,
    write_arrivals_csv,
)
from bench.harness.waveform_ext import (
    build_priority_viewer_template,
    build_priority_waveform_trace,
    render_benchmark_waveform,
)

__all__ = [
    "COMMON_BATCH_SPECS",
    "SMOKE4_SPECS",
    "SUPPORTED_SCENARIOS",
    "EngineManager",
    "build_priority_viewer_template",
    "build_priority_waveform_trace",
    "build_scenario_arrivals",
    "evaluate_run",
    "load_solo_profiles",
    "nearest_rank_quantile",
    "query_gpus",
    "read_arrivals_csv",
    "render_benchmark_waveform",
    "run_benchmark",
    "select_idle_gpu",
    "summarize_distribution",
    "write_arrivals_csv",
]
