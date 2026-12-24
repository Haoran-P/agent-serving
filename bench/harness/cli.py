"""Unified CLI entrypoint for Layer 1 Benchmark Harness (`python -m bench.harness.cli`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
import threading
from typing import Sequence

from bench.contracts import (
    DEFAULT_GATEWAY_HOST,
    DEFAULT_GATEWAY_PORT,
    DEFAULT_ENGINE,
    DEFAULT_KAPPA_THRESHOLDS,
    DEFAULT_MAX_MODEL_LEN,
    SUPPORTED_ENGINES,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_PATH,
    DEFAULT_VLLM_HOST,
    DEFAULT_VLLM_PORT,
    SOLO_PROFILES_PATH,
)
from bench.harness.evaluator import evaluate_run
from bench.harness.orchestrator import run_benchmark
from bench.harness.scenario_builder import (
    SUPPORTED_SCENARIOS,
    VALID_BATCH_MODES,
    build_scenario_arrivals,
)
from bench.harness.waveform_ext import render_benchmark_waveform


def _resolve_run_dir(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Path:
    target = getattr(args, "run_dir", None) or getattr(args, "run_dir_pos", None)
    if target is None:
        parser.error("Must provide --run-dir or positional run_dir")
    return Path(target).resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench.harness.cli",
        description="Layer 1 Agent Serving Benchmark Harness CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. build-arrivals
    p_build = sub.add_parser("build-arrivals", help="Generate deterministic arrivals.csv for a scenario")
    p_build.add_argument("--scenario", required=True, choices=SUPPORTED_SCENARIOS)
    p_build.add_argument("--out-csv", "-o", type=Path, required=True, help="Output arrivals.csv path")
    p_build.add_argument("--seed", type=int, default=42)
    p_build.add_argument("--duration-s", type=float, default=None)
    p_build.add_argument("--warmup-s", type=float, default=None)
    p_build.add_argument("--guard-s", type=float, default=None)
    p_build.add_argument("--rate-per-min", type=float, default=None)
    p_build.add_argument("--urgent-ratio", type=float, default=0.20)
    p_build.add_argument("--batch-mode", default="urgent", choices=VALID_BATCH_MODES)
    p_build.add_argument("--solo-profiles", type=Path, default=SOLO_PROFILES_PATH)

    # 2. run
    p_run = sub.add_parser("run", help="Execute 3-stage benchmark pipeline (Prepare -> Online -> Grade -> Evaluate)")
    p_run.add_argument("run_dir_pos", nargs="?", type=Path, help="Run directory path")
    p_run.add_argument("--run-dir", type=Path, default=None, help="Run directory path")
    p_run.add_argument("--arrivals-csv", type=Path, default=None, help="Pre-built arrivals.csv")
    p_run.add_argument("--scenario", choices=SUPPORTED_SCENARIOS, default=None, help="Scenario to generate on-the-fly")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--duration-s", type=float, default=None)
    p_run.add_argument("--warmup-s", type=float, default=None)
    p_run.add_argument("--guard-s", type=float, default=None)
    p_run.add_argument("--rate-per-min", type=float, default=None)
    p_run.add_argument("--urgent-ratio", type=float, default=0.20)
    p_run.add_argument("--batch-mode", default="urgent", choices=VALID_BATCH_MODES)
    p_run.add_argument("--solo-profiles", type=Path, default=SOLO_PROFILES_PATH)
    p_run.add_argument("--engine", default=DEFAULT_ENGINE, choices=SUPPORTED_ENGINES, help="Layer 3 engine")
    p_run.add_argument("--policy", default="noop", help="Layer 2 Gateway policy spec (default: noop)")
    p_run.add_argument("--gpu", type=int, default=None, help="Physical GPU index (auto-select idle GPU if omitted)")
    p_run.add_argument("--gpus", default=None, help="Comma-separated physical GPU indices for TP>1 (e.g. 0,1,2,3,4,5,6,7)")
    p_run.add_argument("--tp-size", type=int, default=None, help="Tensor parallel world size (defaults to ModelProfile)")
    p_run.add_argument("--engram-in-hbm", action="store_true", default=False, help="Shard Engram tables in GPU HBM instead of CPU RAM")
    p_run.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    p_run.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p_run.add_argument("--gateway-host", default=DEFAULT_GATEWAY_HOST)
    p_run.add_argument("--gateway-port", type=int, default=DEFAULT_GATEWAY_PORT)
    p_run.add_argument("--vllm-host", default=DEFAULT_VLLM_HOST)
    p_run.add_argument("--vllm-port", type=int, default=DEFAULT_VLLM_PORT)
    p_run.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    p_run.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="Explicit GPU memory utilization cap; omit (None) to use vLLM 0.34.0 Extensible KV Cache auto-sizing",
    )
    p_run.add_argument("--max-num-seqs", type=int, default=48)
    p_run.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p_run.add_argument("--extra-vllm-arg", action="append", default=[], help="Extra flag passed to engine")
    p_run.add_argument("--extra-engine-arg", action="append", default=[], help="Extra flag passed to engine")
    p_run.add_argument("--expose-benchmark-hint", action="store_true")
    p_run.add_argument("--prepare-workers", type=int, default=4)
    p_run.add_argument("--grade-workers", type=int, default=4)
    p_run.add_argument("--task-timeout-s", type=float, default=1800.0)
    p_run.add_argument("--no-cleanup", action="store_true", help="Retain unpacked task workspaces after grading")
    p_run.add_argument("--window-s", type=float, default=1.0, help="Rate aggregation window for waveform")

    # 3. evaluate
    p_eval = sub.add_parser("evaluate", help="Re-run 4-way trace audit and Urgent/Normal SLO evaluation")
    p_eval.add_argument("run_dir_pos", nargs="?", type=Path, help="Finished run directory")
    p_eval.add_argument("--run-dir", type=Path, default=None, help="Finished run directory")
    p_eval.add_argument(
        "--kappas",
        type=float,
        nargs="+",
        default=list(DEFAULT_KAPPA_THRESHOLDS),
        help="Urgent slowdown thresholds κ",
    )

    # 4. render-waveform
    p_wave = sub.add_parser("render-waveform", help="Render self-contained dual-priority HTML waveform")
    p_wave.add_argument("run_dir_pos", nargs="?", type=Path, help="Run directory")
    p_wave.add_argument("--run-dir", type=Path, default=None, help="Run directory")
    p_wave.add_argument("--observations", type=Path, default=None, help="Custom agent-observations.json path")
    p_wave.add_argument("--output", "-o", type=Path, default=None, help="Custom output HTML path")
    p_wave.add_argument("--window-s", type=float, default=1.0)
    p_wave.add_argument("--title", default=None)

    return parser


def _sigterm_handler(_signum: int, _frame: object) -> None:
    raise SystemExit(143)


def cmd_run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    run_dir = _resolve_run_dir(args, parser)
    installed_sigterm = threading.current_thread() is threading.main_thread()
    prev_handler = signal.signal(signal.SIGTERM, _sigterm_handler) if installed_sigterm else None
    try:
        summary = run_benchmark(
            run_dir,
            arrivals_csv=args.arrivals_csv,
            scenario=args.scenario,
            seed=args.seed,
            duration_s=args.duration_s,
            warmup_s=args.warmup_s,
            guard_s=args.guard_s,
            rate_per_min=args.rate_per_min,
            urgent_ratio=args.urgent_ratio,
            batch_mode=args.batch_mode,
            solo_profiles_path=args.solo_profiles,
            engine=args.engine,
            policy_spec=args.policy,
            gpu_index=args.gpu,
            gpu_indices=[int(x.strip()) for x in args.gpus.split(",") if x.strip()] if args.gpus else None,
            tp_size=args.tp_size,
            engram_offload=("hbm" if args.engram_in_hbm else None),
            model_path=args.model_path,
            model_id=args.model_id,
            gateway_host=args.gateway_host,
            gateway_port=args.gateway_port,
            vllm_host=args.vllm_host,
            vllm_port=args.vllm_port,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            extra_vllm_args=list(args.extra_vllm_arg or []) + list(args.extra_engine_arg or []),
            expose_benchmark_hint=args.expose_benchmark_hint,
            prepare_workers=args.prepare_workers,
            grade_workers=args.grade_workers,
            task_timeout_s=args.task_timeout_s,
            cleanup_workspaces=not args.no_cleanup,
            window_s=args.window_s,
        )
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, prev_handler if prev_handler is not None else signal.SIG_DFL)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build-arrivals":
        rows = build_scenario_arrivals(
            args.scenario,
            out_csv=args.out_csv,
            seed=args.seed,
            duration_s=args.duration_s,
            warmup_s=args.warmup_s,
            guard_s=args.guard_s,
            rate_per_min=args.rate_per_min,
            urgent_ratio=args.urgent_ratio,
            batch_mode=args.batch_mode,
            solo_profiles_path=args.solo_profiles,
        )
        urgent_cnt = sum(1 for r in rows if r.priority == "urgent")
        normal_cnt = sum(1 for r in rows if r.priority == "normal")
        scored_cnt = sum(1 for r in rows if r.is_scored == 1)
        print(
            json.dumps(
                {
                    "out_csv": str(args.out_csv.resolve()),
                    "scenario": args.scenario,
                    "batch_mode": args.batch_mode,
                    "total_rows": len(rows),
                    "scored_rows": scored_cnt,
                    "urgent_rows": urgent_cnt,
                    "normal_rows": normal_cnt,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "run":
        return cmd_run(args, parser)

    if args.command == "evaluate":
        run_dir = _resolve_run_dir(args, parser)
        report = evaluate_run(run_dir, kappa_thresholds=tuple(args.kappas))
        print(
            json.dumps(
                {
                    "run_dir": report["run_dir"],
                    "audit_passed": report["audit_passed"],
                    "urgent_slo_attainment": report["urgent"]["slo_attainment_by_kappa"],
                    "urgent_slowdown": report["urgent"]["slowdown"],
                    "normal_goodput_tasks_per_min": report["normal"]["goodput_tasks_per_min"],
                    "normal_slowdown": report["normal"]["slowdown"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "render-waveform":
        run_dir = _resolve_run_dir(args, parser)
        outputs = render_benchmark_waveform(
            run_dir,
            observations_path=args.observations,
            output_html=args.output,
            window_s=args.window_s,
            title=args.title,
        )
        print(json.dumps({k: str(v) for k, v in outputs.items()}, ensure_ascii=False, indent=2))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
