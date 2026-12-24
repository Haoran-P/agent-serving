"""Run the pinned single-NPC entry point with a process-local terminal model override."""

import os
from pathlib import Path
import runpy
import sys


def main():
    runner = Path(sys.argv[1]).resolve()
    colleague = sys.argv[2]
    sys.path.insert(0, str(runner.parent))
    import server

    original = server.ReachGoalLLMEvaluator
    model = os.environ["LITELLM_MODEL"].removeprefix("openai/")
    endpoint = os.environ["LITELLM_BASE_URL"]

    def reach_goal(model_name, **options):
        if model_name != "gpt-4":
            raise RuntimeError("Unexpected upstream Sotopia terminal evaluator model.")
        return original(f"custom/{model}@{endpoint}", **options)

    server.ReachGoalLLMEvaluator = reach_goal
    sys.argv = [str(runner), "--agent_name", colleague]
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
