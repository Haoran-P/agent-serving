"""Run one BFCL, tau2 retail, or VIA HotpotQA task with the shared serving-metrics event schema."""

import argparse
from pathlib import Path
import importlib.util
import json
import os
import subprocess
import sys
from time import monotonic_ns
from urllib.parse import urlparse

ADAPTERS = Path(__file__).resolve().parent
SMOKE = Path("/root/phr/outputs/m0-smoke")
BFCL = SMOKE / "bfcl/full-v4-qwen36"
TAU = SMOKE / "tau"
HP = SMOKE / "via-hotpotqa-smoke"
VIA = SMOKE / "via-agentbench"
DEFAULT = {
    "bfcl": "irrelevance_135",
    "tau": "18",
    "hotpotqa": "5a85ea095542994775f606a8",
}
PYTHON = {
    "bfcl": BFCL / "bfcl-venv/bin/python",
    "tau": TAU / ".venv/bin/python",
    "hotpotqa": HP / ".venv/bin/python",
}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write("\n")


def preflight(family, tid):
    if family == "bfcl":
        source = (
            BFCL.parent
            / "official/bfcl_eval/data"
            / ("BFCL_v4_" + tid.rsplit("_", 1)[0] + ".json")
        )
        task = next(t for t in rows(source) if t["id"] == tid)
    elif family == "tau":
        source = TAU / "source/upstream/data/tau2/domains/retail/tasks.json"
        task = next(t for t in read(source) if str(t["id"]) == tid)
    else:
        source = VIA / "dataset/hotpot_dev_fullwiki_v1.json"
        task = next(t for t in read(source) if t["_id"] == tid)
    assert task and PYTHON[family].is_file()
    return dict(task_id=tid, source=str(source), python=str(PYTHON[family]))


def tau_native(tid, out, port):
    spec = importlib.util.spec_from_file_location(
        "instrumented_retail", TAU / "retail30-20261123/run_batch.py"
    )
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    harness.ROOT = out
    harness.install_http_hooks(port)
    harness.install_tau_hooks()
    # Record the actual simulation boundaries separately from creating its environment and grading it.
    from tau2.orchestrator.orchestrator import Orchestrator

    old = Orchestrator.run

    def measured(orchestrator, *a, **kw):
        harness.emit("agent_phase_start")
        try:
            return old(orchestrator, *a, **kw)
        finally:
            harness.emit("agent_phase_end")

    Orchestrator.run = measured
    from tau2.cli import main

    sys.argv = ["tau2", *harness.cli_arguments(port, 1, [tid])]
    main()


def collect_tau(tid, out):
    events = rows(out / "events.jsonl")
    starts = {}
    requests = []
    tools = []
    bounds = {}
    for e in events:
        if str(e.get("task_id")) != tid:
            continue
        typ = e["event"]
        if typ in (
            "agent_phase_start",
            "agent_phase_end",
            "evaluator_start",
            "evaluator_end",
        ):
            bounds[typ] = e["monotonic_ns"]
        if typ.startswith("model_request_"):
            key = e["request_seq"]
            if typ.endswith("_start"):
                starts[key] = e
            else:
                orig = starts.pop(key)
                assert e.get("http_status") == 200 and e.get("response_id")
                u = e["usage"]
                requests.append(
                    dict(
                        start_ns=orig["monotonic_ns"],
                        end_ns=e["monotonic_ns"],
                        role=orig["role"],
                        input_tokens=u["prompt_tokens"],
                        output_tokens=u["completion_tokens"],
                        request_id=e["response_id"],
                        server_metrics=e.get("metrics") or {},
                    )
                )
        if (
            typ.startswith("tool_")
            and e.get("stage") == "live"
            and e.get("requestor") in ("assistant", "agent")
        ):
            key = e["tool_id"]
            if typ.endswith("_start"):
                starts[key] = e
            else:
                orig = starts.pop(key)
                tools.append(
                    dict(
                        start_ns=orig["monotonic_ns"],
                        end_ns=e["monotonic_ns"],
                        name=e["tool"],
                        role="agent",
                        blocking=True,
                        status=(
                            "error" if e.get("tool_error") or e.get("error") else "ok"
                        ),
                    )
                )
    assert not starts
    sims = read(out / "native/results.json")["simulations"]
    assert len(sims) == 1 and str(sims[0]["task_id"]) == tid
    return dict(
        requests=requests,
        tools=tools,
        agent_start_ns=bounds["agent_phase_start"],
        agent_end_ns=bounds["agent_phase_end"],
        grade_start_ns=bounds["evaluator_start"],
        grade_end_ns=bounds["evaluator_end"],
        native_score=float(sims[0]["reward_info"]["reward"]),
        status="graded",
        protocol="tau2 retail; local Qwen serves both agent and user simulator; only agent-initiated live tools counted.",
    )


def collect_bfcl(tid, out):
    telemetry = rows(out / "telemetry.jsonl")
    requests = read(out / "adapter-http-tools.json")
    starts = [
        r
        for r in telemetry
        if r.get("case_id") == tid and r["kind"] == "case" and r["event"] == "start"
    ]
    ends = [
        r
        for r in telemetry
        if r.get("case_id") == tid and r["kind"] == "case" and r["event"] == "end"
    ]
    reqs = [
        r
        for r in telemetry
        if r.get("case_id") == tid and r["kind"] == "request" and r["event"] == "end"
    ]
    assert len(starts) == len(ends) == 1
    assert [r["response_id"] for r in reqs] == [
        r["request_id"] for r in requests["requests"]
    ]
    scores = list((out / "score").rglob("*_score.json"))
    assert len(scores) == 1
    native = rows(scores[0])[0]
    assert native["total_count"] == 1
    grades = [
        r
        for r in telemetry
        if r["kind"] == "score_case"
        and r["phase"] == "scoring"
        and r.get("case_id") == tid
    ]
    assert len(grades) == 2
    return dict(
        **requests,
        agent_start_ns=starts[0]["monotonic_ns"],
        agent_end_ns=ends[0]["monotonic_ns"],
        grade_start_ns=min((r["monotonic_ns"] for r in grades), default=None),
        grade_end_ns=max((r["monotonic_ns"] for r in grades), default=None),
        native_score=float(native["correct_count"]),
        status="graded",
        protocol="BFCL V4 native generation, simulated tool execution if applicable, and official scoring; inferred function strings alone do not count as execution.",
    )


def run(family, tid, root, endpoint):
    out = root / family
    out.mkdir(exist_ok=False, parents=True)
    env = dict(
        os.environ,
        OPENAI_API_KEY="local-only",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        TAU2_DATA_DIR=str(TAU / "source/upstream/data"),
        HF_HOME=str(BFCL / "hf-cache"),
        BFCL_PROJECT_ROOT=str(out),
        HF_HUB_OFFLINE="1",
    )

    def launch(name, args):
        with (out / f"{name}.log").open("x") as log:
            subprocess.run(
                [str(v) for v in args],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    start = monotonic_ns()
    if family == "bfcl":
        write(out / "input-id.json", {tid.rsplit("_", 1)[0]: [tid]})
        launch(
            "generate",
            [PYTHON[family], ADAPTERS / "light_native.py", family, out, tid, endpoint],
        )
        launch(
            "grade",
            [
                PYTHON[family],
                BFCL / "adapter.py",
                "evaluate",
                "--run-root",
                out,
                "--id-file",
                out / "input-id.json",
                "--endpoint",
                endpoint,
                "--threads",
                "1",
            ],
        )
        result = collect_bfcl(tid, out)
    elif family == "tau":
        launch(
            "native",
            [
                PYTHON[family],
                __file__,
                "tau-native",
                family,
                "--task-id",
                tid,
                "--run-root",
                out,
                "--endpoint",
                endpoint,
            ],
        )
        result = collect_tau(tid, out)
    else:
        launch(
            "native",
            [PYTHON[family], ADAPTERS / "light_native.py", family, out, tid, endpoint],
        )
        result = read(out / "native.json")
        result.update(read(out / "adapter-http-tools.json"))
        result["protocol"] = (
            result["retriever"]
            + "; VIA ReAct graph, search/lookup/finish are actual tool dispatches; normalized exact match."
        )
    result.update(
        start_ns=start,
        end_ns=monotonic_ns(),
        benchmark=family,
        task_id=tid,
        max_score=1,
    )
    for req in result["requests"]:
        assert (
            req["input_tokens"] >= 0 and req["output_tokens"] >= 0 and req["request_id"]
        )
        assert (
            result["agent_start_ns"]
            <= req["start_ns"]
            <= req["end_ns"]
            <= result["agent_end_ns"]
        )
    for t in result["tools"]:
        assert (
            result["agent_start_ns"]
            <= t["start_ns"]
            <= t["end_ns"]
            <= result["agent_end_ns"]
        )
    write(root / (family + "-result.json"), result)


def main(default_root=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "run", "tau-native"))
    p.add_argument("family", nargs="?", choices=DEFAULT)
    p.add_argument("--task-id")
    p.add_argument(
        "--run-root", type=Path, default=default_root, required=default_root is None
    )
    p.add_argument("--endpoint", default="http://127.0.0.1:18120/v1")
    a = p.parse_args()
    if a.action == "prepare":
        a.run_root.mkdir(exist_ok=True, parents=True)
        roster = {
            k: preflight(k, a.task_id or DEFAULT[k])
            for k in ([a.family] if a.family else DEFAULT)
        }
        write(a.run_root / "light-preflight.json", roster)
    else:
        if not a.family:
            p.error("a family must be specified")
        tid = a.task_id or DEFAULT[a.family]
        if a.action == "run":
            run(a.family, tid, a.run_root.resolve(), a.endpoint)
        else:
            tau_native(tid, a.run_root.resolve(), urlparse(a.endpoint).port)


if __name__ == "__main__":
    main()
