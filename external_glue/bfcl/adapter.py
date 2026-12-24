"""Run the pinned BFCL V4 dataset on the local Qwen native tool endpoint."""

import argparse
import ast
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
OFFICIAL = Path(os.environ.get("BENCH_BFCL_OFFICIAL", str(HERE.parent / "official")))
MODEL = os.environ.get("BENCH_MODEL_ID", "Qwen3.6-35B-A3B")
REGISTRY_NAME = MODEL + "-FC"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generate", "evaluate", "plan"))
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18100/v1")
    parser.add_argument("--test-category", nargs="+", default=["all_scoring"])
    parser.add_argument("--exclude-category", nargs="+", default=[])
    parser.add_argument("--id-file", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument("--include-input-log", action="store_true")
    parser.add_argument("--partial-eval", action="store_true")
    options = parser.parse_args()
    endpoint = urlsplit(options.endpoint)
    if (
        endpoint.scheme != "http"
        or endpoint.hostname not in {"127.0.0.1", "localhost", "::1"}
        or endpoint.username is not None
        or endpoint.password is not None
        or endpoint.path.rstrip("/") != "/v1"
        or endpoint.query
        or endpoint.fragment
    ):
        parser.error("--endpoint must be a loopback HTTP URL ending in /v1")
    if options.threads < 1 or options.max_tokens < 1:
        parser.error("--threads and --max-tokens must be positive")
    if options.id_file is not None and options.exclude_category:
        parser.error("Use either --id-file or --exclude-category")
    options.run_root = options.run_root.resolve()
    return options


@lru_cache(maxsize=1)
def documented_tool_names():
    tool_docs = OFFICIAL / "bfcl_eval" / "data" / "multi_turn_func_doc"
    return frozenset(
        json.loads(line)["name"]
        for path in tool_docs.glob("*.json")
        for line in path.read_text().splitlines()
        if line.strip()
    )


def register_model(endpoint, max_tokens):
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
    from bfcl_eval.model_handler.api_inference.openai_completion import (
        OpenAICompletionsHandler,
    )
    import httpx

    class QwenVllmHandler(OpenAICompletionsHandler):
        def _build_client_kwargs(self):
            bfcl_timeout = float(os.environ.get("BENCH_BFCL_REQUEST_TIMEOUT", "600"))
            bfcl_max_retries = int(os.environ.get("BENCH_BFCL_MAX_RETRIES", "0"))
            return {
                "api_key": "EMPTY",
                "base_url": endpoint,
                "http_client": httpx.Client(trust_env=False, timeout=bfcl_timeout),
                "max_retries": bfcl_max_retries,
                "timeout": bfcl_timeout,
            }

        def generate_with_backoff(self, **kwargs):
            kwargs["max_tokens"] = max_tokens
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            if kwargs.get("tools"):
                kwargs["tool_choice"] = "auto"
            return super().generate_with_backoff(**kwargs)

        def decode_execute(self, result, has_tool_call_tag):
            decoded = super().decode_execute(result, has_tool_call_tag)
            # The pinned official evaluator evaluates these expressions. Only
            # documented tool names and literal arguments may reach it.
            tool_names = documented_tool_names()
            for expression in decoded:
                call = ast.parse(expression, mode="eval").body
                if (
                    not isinstance(call, ast.Call)
                    or not isinstance(call.func, ast.Name)
                    or call.func.id not in tool_names
                    or call.args
                    or any(arg.arg is None for arg in call.keywords)
                ):
                    raise ValueError("Invalid BFCL tool invocation")
                for arg in call.keywords:
                    ast.literal_eval(arg.value)
            return decoded

    MODEL_CONFIG_MAPPING[REGISTRY_NAME] = ModelConfig(
        model_name=MODEL,
        display_name=MODEL + " (local vLLM FC)",
        url="https://huggingface.co/Qwen/Qwen3.6-35B-A3B",
        org="Qwen",
        license="Apache-2.0",
        model_handler=QwenVllmHandler,
        is_fc_model=True,
        underscore_to_dot=True,
    )
    return QwenVllmHandler


def selected_categories(options):
    from bfcl_eval.constants.category_mapping import NON_SCORING_CATEGORY
    from bfcl_eval.utils import (
        load_test_entries_from_id_file,
        parse_test_category_argument,
    )

    if options.id_file is not None:
        requested = json.loads(options.id_file.read_text())
        categories, entries = load_test_entries_from_id_file(options.id_file)
        requested_ids = {test_id for group in requested.values() for test_id in group}
        resolved_ids = {entry["id"] for entry in entries}
        missing = requested_ids - resolved_ids
        if missing:
            raise ValueError(f"Unknown BFCL test IDs: {sorted(missing)}")
    else:
        categories = parse_test_category_argument(options.test_category)
        exclusions = set(parse_test_category_argument(options.exclude_category))
        categories = [category for category in categories if category not in exclusions]
    categories = [category for category in categories if category not in NON_SCORING_CATEGORY]
    if not categories:
        raise ValueError("No native function-calling categories selected")
    return categories


def main():
    options = parse_args()
    sys.path.insert(0, str(OFFICIAL))
    os.environ["BFCL_PROJECT_ROOT"] = str(options.run_root)
    from dotenv import load_dotenv

    load_dotenv(options.run_root / ".env")

    categories = selected_categories(options)
    if options.phase == "plan":
        print(json.dumps(
            {"model": MODEL, "categories": categories, "run_root": str(options.run_root)},
            indent=2,
        ))
        return

    handler = register_model(options.endpoint, options.max_tokens)
    from telemetry import install

    install(options.run_root, handler)

    if options.phase == "generate":
        from bfcl_eval import _llm_response_generation as generation

        if options.id_file is not None:
            generation.TEST_IDS_TO_GENERATE_PATH = options.id_file.resolve()

        generation.main(argparse.Namespace(
            model=[REGISTRY_NAME],
            test_category=categories,
            temperature=0.0,
            include_input_log=options.include_input_log,
            exclude_state_log=False,
            num_threads=options.threads,
            num_gpus=1,
            backend="vllm",
            gpu_memory_utilization=0.95,
            result_dir="result",
            run_ids=options.id_file is not None,
            allow_overwrite=options.allow_overwrite,
            skip_server_setup=True,
            local_model_path=None,
        ))
    else:
        from bfcl_eval.eval_checker import eval_runner

        eval_runner.main(
            model=[REGISTRY_NAME],
            test_categories=categories,
            result_dir="result",
            score_dir="score",
            partial_eval=options.partial_eval or options.id_file is not None,
        )


if __name__ == "__main__":
    main()
