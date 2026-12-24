"""Run pinned source under the exact cached TAC evaluator Python dependencies."""
import json
import logging
import os
from pathlib import Path
import sys

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"]="True"
os.environ["LITELLM_TELEMETRY"]="False"
os.environ.pop("TAC_TEST_MODE",None)
from original_grade import EnvironmentBlocked, official_grade, run_initializer
from runtime import TASKS, write_json


logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

def main():
    action,task_id,directory,*hooks=sys.argv[1:]
    task=TASKS/task_id
    directory=Path(directory)
    workspace=directory/"workspace"
    endpoints=json.loads((directory/"local-endpoints.json").read_text())
    output=directory/(action+"-result.json")
    try:
        if action=="initialize":
            for hook in hooks:
                run_initializer(task,workspace,endpoints,hook)
            result={}
        elif action=="grade":
            trajectory=(directory/"grader-trajectory.txt").read_text()
            result={"official_score":official_grade(task,workspace,endpoints,trajectory)}
        else:
            raise ValueError("Invalid evaluator action.")
    except Exception as error:
        key=os.environ.get("LITELLM_API_KEY") or ""
        reason=str(error).replace(key,"[redacted]") if key else str(error)
        result={"error_type":type(error).__name__,"reason":reason[:850],
                "environment":isinstance(error,(EnvironmentBlocked,ImportError,FileNotFoundError))}
        write_json(output,result)
        return 1
    write_json(output,result)
    return 0


if __name__=="__main__":
    sys.exit(main())
