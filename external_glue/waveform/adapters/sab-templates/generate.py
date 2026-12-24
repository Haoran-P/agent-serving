"""Generate one untouched prediction per selected SAB Verified task."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener



RUN = Path(__file__).resolve().parent
CONNECTION = json.loads((RUN.parent / "connection.json").read_text())


def stamp(event, **details):
    return {
        "event": event, "utc": datetime.now(timezone.utc).isoformat(),
        "monotonic_ns": time.monotonic_ns(), **details,
    }


def save_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def generate(task, payload, decode):
    task_id = task["instance_id"]
    folder = RUN / "tasks" / str(task_id)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "generation.json").exists():
        return json.loads((folder / "generation.json").read_text())
    save_json(folder / "request.json", payload)
    request = Request(
        CONNECTION["endpoint"], json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-Request-Id": f"{CONNECTION['prefix']}direct-{task_id}"},
    )
    opener = build_opener(ProxyHandler({}))
    timeline = [stamp("model_request_start")]
    result = {
        "instance_id": task_id, "domain": task["domain"], "model": payload["model"],
        "expected_output": task["output_fname"], "official_judge": task["eval_script_name"],
        "status": "generation_error",
    }
    try:
        with opener.open(request, timeout=240) as response:
            body = response.read()
            result["http_status"] = response.status
        response, choice, content = decode(body)
        (folder / "response.json").write_bytes(body)
        result.update(
            response_id=response.get("id"), usage=response.get("usage"),
            server_metrics=response.get("metrics"), finish_reason=choice.get("finish_reason"),
        )
        found = re.search(r"```python(.*?)```", content, re.DOTALL)
        if found is None:
            result.update(status="no_python_block")
        else:
            code = found.group(1).strip() + "\n"
            (folder / "prediction.py").write_text(code)
            try:
                ast.parse(code)
            except SyntaxError as exc:
                result.update(status="invalid_python", error=str(exc))
            else:
                result.update(status="generated", prediction_sha256=hashlib.sha256(code.encode()).hexdigest())
    except Exception as exc:
        result["error"] = str(exc)
        if isinstance(exc, HTTPError):
            result["http_status"] = exc.code
            (folder / "request-error.txt").write_bytes(exc.read())
    timeline.append(stamp("model_request_end", status=result["status"]))
    result["client_request_ms"] = (timeline[1]["monotonic_ns"] - timeline[0]["monotonic_ns"]) / 1e6
    (folder / "generation-events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in timeline))
    save_json(folder / "generation.json", result)
    print(f"{task_id}: {result['status']}", flush=True)
    return result
