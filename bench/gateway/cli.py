"""Command-line entrypoint for the Layer 2 Task-Aware Scheduling Gateway."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

import uvicorn

from bench.contracts import (
    DEFAULT_ENGINE,
    DEFAULT_GATEWAY_HOST,
    DEFAULT_GATEWAY_PORT,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MODEL_PATH,
    DEFAULT_VLLM_HOST,
    DEFAULT_VLLM_PORT,
    SUPPORTED_ENGINES,
)
from bench.gateway.policy import load_policy
from bench.gateway.server import create_gateway_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bench.gateway.cli",
        description="Layer 2 Task-Aware Scheduling Gateway for the Agent Serving Benchmark.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the Layer 2 FastAPI scheduling gateway server.",
    )
    serve_parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_GATEWAY_HOST,
        help=f"Gateway bind host (default: {DEFAULT_GATEWAY_HOST}).",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_GATEWAY_PORT,
        help=f"Gateway bind port (default: {DEFAULT_GATEWAY_PORT}).",
    )
    serve_parser.add_argument(
        "--vllm-url",
        type=str,
        default=f"http://{DEFAULT_VLLM_HOST}:{DEFAULT_VLLM_PORT}",
        help=f"Upstream Layer 3 engine base URL (default: http://{DEFAULT_VLLM_HOST}:{DEFAULT_VLLM_PORT}).",
    )
    serve_parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Benchmark run directory where gateway JSONL trace files are written.",
    )
    serve_parser.add_argument(
        "--policy",
        type=str,
        default="noop",
        help="Scheduler policy spec: 'noop' or 'pkg.module:ClassName' (default: noop).",
    )
    serve_parser.add_argument(
        "--policy-config",
        type=str,
        default=None,
        help="Optional JSON string or JSON file path for custom policy hyperparameters (falls back to BENCH_POLICY_CONFIG).",
    )
    serve_parser.add_argument(
        "--engine-name",
        type=str,
        default=DEFAULT_ENGINE,
        choices=SUPPORTED_ENGINES,
        help=f"Upstream Layer 3 engine type (default: {DEFAULT_ENGINE}).",
    )
    serve_parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Local HuggingFace model path for Gateway CPU /tokenize service.",
    )
    serve_parser.add_argument(
        "--max-model-len",
        type=int,
        default=DEFAULT_MAX_MODEL_LEN,
        help=f"Max context length advertised by /tokenize (default: {DEFAULT_MAX_MODEL_LEN}).",
    )
    serve_parser.add_argument(
        "--emit-engine-http-trace",
        action="store_true",
        default=False,
        help="Write http-requests.jsonl (and record_solo http_turns.jsonl) from Gateway wire-tap.",
    )
    serve_parser.add_argument(
        "--disable-tool-normalizer",
        action="store_true",
        default=False,
        help="Disable Gateway fallback Qwen3 thinking & qwen3_coder tool-call normalizer.",
    )
    serve_parser.add_argument(
        "--log-level",
        type=str,
        default="info",
        help="Uvicorn log level (default: info).",
    )
    serve_parser.add_argument(
        "--access-log",
        action="store_true",
        default=False,
        help="Enable per-request Uvicorn access logging.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0].startswith("-") and args_list[0] not in ("-h", "--help"):
        args_list = ["serve", *args_list]

    parser = build_parser()
    args = parser.parse_args(args_list)

    if args.command == "serve":
        policy = load_policy(args.policy, args.policy_config)
        app = create_gateway_app(
            vllm_base_url=args.vllm_url,
            run_dir=Path(args.run_dir),
            policy=policy,
            engine_name=args.engine_name,
            model_path=args.model_path,
            max_model_len=args.max_model_len,
            emit_engine_http_trace=args.emit_engine_http_trace,
            normalize_tool_calls=not args.disable_tool_normalizer,
        )
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level=args.log_level,
            access_log=args.access_log,
        )
        return 0

    parser.error(f"Unknown command: {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
