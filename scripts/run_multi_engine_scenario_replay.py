#!/usr/bin/env python3
"""CLI Entrypoint for Multi-Engine (`vllm`, `sglang`, `lmdeploy`, `trtllm`) M0–M6 Scenario Replay."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Sequence
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.contracts import DEFAULT_ENGINE, DEFAULT_MAX_MODEL_LEN, DEFAULT_MODEL_ID, DEFAULT_MODEL_PATH, SUPPORTED_ENGINES, atomic_write_json
from bench.replay.orchestrator import DEFAULT_TRAJ_ROOT, execute_multi_engine_replay_run, resolve_companion_arrivals_meta
from bench.replay.storage_layout import (
    VALID_AUX_BUCKETS,
    VALID_CATEGORIES,
    ExportPathAudit,
    audit_export_dir,
    build_run_export_dir,
    resolve_model_slug,
    sanitize_run_id,
    validate_slug,
)


def build_replay_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Multi-Engine M0-M6 Concurrent Trajectory Replay Runner")
    ap.add_argument("--engine", default=DEFAULT_ENGINE, choices=SUPPORTED_ENGINES)
    ap.add_argument("--replay-mode", default="replay_moe", choices=("replay_non_moe", "replay_moe"))
    ap.add_argument(
        "--scenario",
        default=None,
        choices=("M0", "M1", "M2", "M3", "M4", "M5", "M6"),
        help="Scenario name (defaults to companion arrivals_meta.json if --arrivals-csv is set, else 'M0')",
    )
    ap.add_argument(
        "--rate",
        type=float,
        default=None,
        help="Arrival rate in tasks/min (defaults to companion arrivals_meta.json if --arrivals-csv is set, else 4.0)",
    )
    ap.add_argument(
        "--batch-mode",
        default=None,
        choices=("none", "normal", "urgent"),
        help="Paired probe batch mode (defaults to companion arrivals_meta.json if --arrivals-csv is set, else 'none')",
    )
    ap.add_argument("--policy", default="noop", help="Gateway scheduling policy ('noop' or 'pkg.module:ClassName')")
    ap.add_argument(
        "--policy-config",
        default=None,
        help="Optional JSON string or path to JSON file for custom policy hyperparameters",
    )
    ap.add_argument("--user", default=None, help="Experiment owner tag recorded in run-config & summary JSON")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup-s", type=float, default=None)
    ap.add_argument("--scored-s", type=float, default=None)
    ap.add_argument("--guard-s", type=float, default=None)
    ap.add_argument("--urgent-ratio", type=float, default=0.15)
    ap.add_argument("--bg-unsolved-ratio", type=float, default=0.20)
    ap.add_argument("--arrivals-csv", type=Path, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gpus", default=None, help="Comma-separated GPU indices for TP>1")
    ap.add_argument("--tp-size", type=int, default=None, help="Tensor parallel world size (defaults to ModelProfile)")
    ap.add_argument("--engram-in-hbm", action="store_true", default=False, help="Shard Engram tables in GPU HBM instead of CPU RAM")
    ap.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--gateway-port", type=int, default=None)
    ap.add_argument("--vllm-port", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    ap.add_argument("--max-num-seqs", type=int, default=48)
    ap.add_argument("--max-num-batched-tokens", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument(
        "--extra-engine-arg",
        dest="extra_engine_args",
        action="append",
        default=[],
        help="Repeatable extra flag passed directly to the underlying inference engine serve command",
    )
    ap.add_argument(
        "--keep-raw-traces",
        action="store_true",
        default=False,
        help="Export gpu-worker-steps.jsonl & gateway-requests.jsonl to --export-dir for offline micro-analysis",
    )
    ap.add_argument("--task-timeout-s", type=float, default=900.0)
    ap.add_argument(
        "--shm-work-dir",
        type=Path,
        default=Path("/dev/shm/hitsz_miaozhang_1_scen_replay"),
    )
    ap.add_argument("--traj-root", type=Path, default=DEFAULT_TRAJ_ROOT)
    ap.add_argument("--export-dir", type=Path, default=None)
    ap.add_argument(
        "--replays-root",
        type=Path,
        default=None,
        help="Override canonical replays root ($BENCH_REPLAYS_ROOT or $BENCH_COLD_ROOT/replays)",
    )
    ap.add_argument(
        "--replay-model",
        default=None,
        help="Canonical Scheme A model alias (auto-derived from --model-path/--model-id when omitted)",
    )
    ap.add_argument(
        "--replay-category",
        default=None,
        choices=VALID_CATEGORIES,
        help="Canonical Scheme A category (used with --replay-exp to auto-derive --export-dir)",
    )
    ap.add_argument(
        "--replay-exp",
        default=None,
        help="Canonical Scheme A experiment slug (lowercase ASCII, used with --replay-category)",
    )
    ap.add_argument(
        "--replay-scenario-subdir",
        default=None,
        help="Optional M0..M6 scenario subdir for multi-scenario suites (e.g. baseline/m0_m6)",
    )
    ap.add_argument(
        "--run-id",
        default=None,
        help="Run directory name inside runs/ or _aux/<bucket>/ (auto-generated when structured flags are used)",
    )
    ap.add_argument(
        "--aux-bucket",
        default=None,
        choices=VALID_AUX_BUCKETS,
        help="Route structured export to _aux/<bucket>/<run_id> instead of runs/<run_id>",
    )
    ap.add_argument(
        "--strict-storage-layout",
        action="store_true",
        default=False,
        help="Fail with ValueError before engine startup if export-dir violates Scheme A under managed storage (also via BENCH_STRICT_STORAGE_LAYOUT=1)",
    )
    ap.add_argument("--max-moe-fallback-rate", type=float, default=None)
    ap.add_argument(
        "--tool-exec-mode",
        default="simulated",
        choices=("simulated", "live"),
        help="Tool execution mode: 'simulated' replays recorded payloads + delays; 'live' runs real plugin sandboxes/tools via Gateway Replay Router",
    )
    ap.add_argument(
        "--prompt-replay-mode",
        default=None,
        choices=("override", "live"),
        help="Engine prompt token replay mode (defaults to 'live' for --tool-exec-mode live, 'override' for simulated)",
    )
    ap.add_argument(
        "--live-grade",
        action="store_true",
        default=False,
        help="Run real Stage 3 plugin grade() instead of replaying archived solo 64K grade outcomes (live tool mode only)",
    )
    ap.add_argument(
        "--tac-shared-mode",
        default="live",
        choices=("live", "simulated_fallback"),
        help="TAC shared-service (gitlab/plane) handling in live tool mode: 'live' or 'simulated_fallback'",
    )
    ap.add_argument(
        "--run-swe-baseline-pytest",
        action="store_true",
        default=False,
        help="Run SWE baseline pytest during Stage 1 prepare() instead of skipping it in live tool mode",
    )
    ap.add_argument(
        "--prepare-workers",
        type=int,
        default=4,
        help="Parallel Stage 1 workspace preparation worker threads (default: 4)",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    return ap


def _infer_cli_model_slug(args: argparse.Namespace) -> str:
    if args.replay_model is not None:
        return resolve_model_slug(args.replay_model)

    path_changed = (
        args.model_path is not None
        and os.path.abspath(os.path.expanduser(str(args.model_path)))
        != os.path.abspath(os.path.expanduser(str(DEFAULT_MODEL_PATH)))
    )
    id_changed = args.model_id is not None and str(args.model_id).strip() != str(DEFAULT_MODEL_ID).strip()

    if path_changed and id_changed:
        slug_from_id = resolve_model_slug(model_id=args.model_id)
        slug_from_path = resolve_model_slug(model_path=args.model_path)
        if slug_from_id != slug_from_path:
            raise ValueError(
                f"Conflicting model overrides: --model-id={args.model_id!r} (-> {slug_from_id!r}) vs "
                f"--model-path={str(args.model_path)!r} (-> {slug_from_path!r}). Pass --replay-model explicitly."
            )
        return slug_from_id
    if path_changed:
        return resolve_model_slug(model_path=args.model_path)
    if id_changed:
        return resolve_model_slug(model_id=args.model_id)
    return resolve_model_slug(model_id=args.model_id, model_path=args.model_path)


def _infer_auto_run_id(args: argparse.Namespace) -> str:
    if args.scenario is not None:
        sc_label = str(args.scenario)
    elif args.arrivals_csv is not None:
        comp_meta, _ = resolve_companion_arrivals_meta(Path(args.arrivals_csv))
        sc_label = str(comp_meta.get("scenario") or "M0")
    else:
        sc_label = "M0"
    suffix = (
        Path(args.arrivals_csv).stem
        if args.arrivals_csv is not None
        else datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    return sanitize_run_id(f"{sc_label.lower()}-{args.tool_exec_mode}-{args.engine}-{suffix}")


def resolve_cli_export_and_audit(
    args: argparse.Namespace,
) -> tuple[Path | None, Path | None, ExportPathAudit | None]:
    """Resolve CLI export_dir/out_json from structured flags or --export-dir and run Scheme A path audit."""
    conflict_flags: list[str] = []
    if args.replay_model is not None:
        conflict_flags.append("--replay-model")
    if args.replay_category is not None:
        conflict_flags.append("--replay-category")
    if args.replay_exp is not None:
        conflict_flags.append("--replay-exp")
    if args.replay_scenario_subdir is not None:
        conflict_flags.append("--replay-scenario-subdir")
    if args.run_id is not None:
        conflict_flags.append("--run-id")
    if args.aux_bucket is not None:
        conflict_flags.append("--aux-bucket")

    if args.export_dir is not None and conflict_flags:
        raise ValueError(
            f"Cannot combine --export-dir with structured replay flags ({', '.join(conflict_flags)}). "
            "Use either --export-dir alone (optionally with --replays-root/--strict-storage-layout) "
            "or structured --replay-category/--replay-exp flags."
        )

    export_dir: Path | None
    out_json: Path | None = args.out_json

    if args.export_dir is not None:
        export_dir = Path(os.path.abspath(os.path.expanduser(str(args.export_dir))))
    elif args.replay_category is not None and args.replay_exp is not None:
        model_slug = _infer_cli_model_slug(args)
        eff_run_id = validate_slug(args.run_id, kind="run_id") if args.run_id is not None else _infer_auto_run_id(args)
        export_dir = build_run_export_dir(
            model_slug,
            args.replay_category,
            args.replay_exp,
            args.engine,
            eff_run_id,
            scenario_subdir=args.replay_scenario_subdir,
            aux_bucket=args.aux_bucket,
            replays_root=args.replays_root,
        )
        if out_json is None:
            out_json = export_dir / "cli_result.json"
    elif conflict_flags:
        raise ValueError(
            f"Incomplete structured replay flags ({', '.join(conflict_flags)}): "
            "both --replay-category and --replay-exp are required when --export-dir is omitted."
        )
    else:
        return None, out_json, None

    audit = audit_export_dir(export_dir, replays_root=args.replays_root)
    if audit.warnings:
        for warn in audit.warnings:
            print(f"[WARN][storage-layout] {warn}", file=sys.stderr, flush=True)
        strict_mode = bool(args.strict_storage_layout) or (
            os.environ.get("BENCH_STRICT_STORAGE_LAYOUT", "").strip() == "1"
        )
        if strict_mode:
            raise ValueError(
                f"Strict storage layout rejected export_dir={export_dir}: {'; '.join(audit.warnings)}"
            )
    return export_dir, out_json, audit


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_replay_cli_parser()
    args = ap.parse_args(argv)

    os.environ.setdefault("HOME", "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/home")
    Path(os.environ["HOME"]).mkdir(parents=True, exist_ok=True)

    eff_export_dir, eff_out_json, storage_audit = resolve_cli_export_and_audit(args)

    eff_scenario = args.scenario if (args.scenario is not None or args.arrivals_csv is not None) else "M0"
    eff_rate = args.rate if (args.rate is not None or args.arrivals_csv is not None) else 4.0
    eff_batch = args.batch_mode if (args.batch_mode is not None or args.arrivals_csv is not None) else "none"

    res = execute_multi_engine_replay_run(
        engine=args.engine,
        replay_mode=args.replay_mode,
        scenario=eff_scenario,
        rate_per_min=eff_rate,
        batch_mode=eff_batch,
        policy_spec=args.policy,
        policy_config=args.policy_config,
        user=args.user,
        seed=args.seed,
        warmup_s=args.warmup_s,
        scored_s=args.scored_s,
        guard_s=args.guard_s,
        urgent_ratio=args.urgent_ratio,
        bg_unsolved_ratio=args.bg_unsolved_ratio,
        arrivals_csv=args.arrivals_csv.resolve() if args.arrivals_csv else None,
        gpu_index=args.gpu,
        gpu_indices=[int(x.strip()) for x in args.gpus.split(",") if x.strip()] if args.gpus else None,
        tp_size=args.tp_size,
        engram_offload=("hbm" if args.engram_in_hbm else None),
        model_path=args.model_path,
        model_id=args.model_id,
        gateway_port=args.gateway_port,
        vllm_port=args.vllm_port,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        extra_engine_args=list(args.extra_engine_args or []),
        keep_raw_traces=bool(args.keep_raw_traces),
        task_timeout_s=args.task_timeout_s,
        shm_work_dir=args.shm_work_dir.resolve(),
        traj_root=args.traj_root.resolve(),
        export_dir=eff_export_dir,
        max_moe_fallback_rate=args.max_moe_fallback_rate,
        tool_exec_mode=args.tool_exec_mode,
        prompt_replay_mode=args.prompt_replay_mode,
        live_grade=bool(args.live_grade),
        tac_shared_mode=args.tac_shared_mode,
        skip_swe_baseline_pytest=(not bool(args.run_swe_baseline_pytest)),
        prepare_workers=args.prepare_workers,
        storage_layout_audit=storage_audit.to_dict() if storage_audit is not None else None,
    )
    if eff_out_json is not None:
        atomic_write_json(Path(os.path.abspath(os.path.expanduser(str(eff_out_json)))), res)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
