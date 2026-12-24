"""Join native task events to API and GPU observations; fail visibly on missing joins."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from run_agent_metrics import task_offset_ns, values_from_metrics, write_json

def read(path):
    return json.loads(path.read_text())

def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def collect(root):
    manifest = read(root / "manifest.json")
    windows = {r["key"]:r for r in read(root/"task-windows.json")}
    scheduled = any("offset_s" in t for t in manifest["tasks"])
    run_origin = read(root / "run-start.json")["monotonic_ns"] if scheduled else None
    api = records(root/"http-requests.jsonl")
    by_id = {r["request_id"]:r for r in api}
    if None in by_id or len(by_id) != len(api):
        raise ValueError("One or more HTTP observations have missing or duplicate generation IDs")
    requests, tasks, owners = [], [], {}
    for t in manifest["tasks"]:
        native = read(root / t["result"])
        family, tid = t["benchmark"], str(native["task_id"])
        if family != native["benchmark"] or tid != str(t["task_id"]):
            raise ValueError(f"Unexpected native result identity for {t['key']}")
        dispatch = windows[t["key"]]
        if dispatch["exit_code"]:
            raise ValueError(f"Native runner exited {dispatch['exit_code']} for {tid}")
        task = dict(benchmark=family, task_id=tid, label=f"{family} / {tid}",
                    start_ns=dispatch["start_ns"], end_ns=dispatch["end_ns"],
                    agent_start_ns=native["agent_start_ns"], agent_end_ns=native["agent_end_ns"],
                    native_start_ns=native.get("start_ns"), native_end_ns=native.get("end_ns"),
                    score=native["native_score"], max_score=native.get("max_score",1),
                    status=native["status"], tools=native.get("tools"),
                    tools_complete=native.get("tools_complete",native.get("tools") is not None),
                    agent_exclusions=native.get("excluded_agent_intervals",native.get("agent_exclusions",[])),
                    gates=[], events=native.get("events",[]), score_details=native.get("score_details"))
        if scheduled:
            expected = run_origin + task_offset_ns(t)
            if dispatch["planned_ns"] != expected:
                raise ValueError(f"Recorded deadline differs from the task manifest: {t['key']}")
            task.update(planned_ns=dispatch["planned_ns"], submitted_ns=dispatch["submitted_ns"])
        if not task["start_ns"] <= task["agent_start_ns"] <= task["agent_end_ns"] <= task["end_ns"]:
            raise ValueError(f"Agent window outside dispatch window: {t['key']}")
        for idx, req in enumerate(native["requests"], 1):
            rid=req["request_id"]
            if rid in owners:
                raise ValueError(f"Duplicate native request ID: {rid}")
            observed=by_id[rid]
            owners[rid]=(family,tid)
            usage=observed["usage"]
            if (req["input_tokens"],req["output_tokens"]) != (usage["prompt_tokens"],usage["completion_tokens"]):
                raise ValueError(f"Client/API token mismatch for {rid}")
            metrics=observed["metrics"] or req.get("server_metrics") or {}
            queue,ttft=metrics.get("queue_time_ms"),metrics.get("time_to_first_token_ms")
            if observed["http_status"]!=200 or queue is None or ttft is None:
                raise ValueError(f"Missing successful native vLLM response timing: {rid}")
            if observed["gated"]:
                task["gates"].append(dict(name="首轮汇合",start_ns=observed["server_arrival_ns"],
                                          end_ns=observed["server_dispatch_ns"]))
            boundary = req.get("client_boundary")
            if boundary is None:
                if req.get("first_token_ns") is not None:
                    boundary = "客户端流式首个输出"
                elif observed.get("streamed"):
                    boundary = "客户端调用起止（流式首个输出未观测）"
                else:
                    boundary = "客户端调用起止（非流式）"
            requests.append(dict(benchmark=family,task_id=tid,request_id=rid,
                    turn=req.get("turn",idx),role=req["role"],start_ns=req["start_ns"],end_ns=req["end_ns"],
                    first_token_ns=req.get("first_token_ns"),input_tokens=req["input_tokens"],
                    output_tokens=req["output_tokens"],queue_time_ms=queue,ttft_ms=ttft,
                    client_boundary=boundary,mean_itl_ms=metrics.get("mean_itl_ms"),
                    status=req.get("status","completed"),client_clock_source=req.get("clock_source","native"),
                    server_arrival_ns=observed["server_arrival_ns"],server_dispatch_ns=observed["server_dispatch_ns"],
                    server_end_ns=observed["server_end_ns"],server_metrics=metrics))
        tasks.append(task)
    if set(owners)!=set(by_id):
        raise ValueError("Dedicated endpoint contains unattributed requests")
    worker=records(root/"gpu-worker-steps.jsonl")
    request_set=set()
    widths=Counter()
    exact_family_width=Counter()
    distinct_task_width=Counter()
    prompt_positions=0
    scheduled_positions=0
    first_admit={}
    largest_example=None
    prior_peak=0
    largest_task_step=None
    resumed_observations=preempted_observations=0
    event_steps=0
    for i,step in enumerate(worker,1):
        if step["step"]!=i or set(step["tokens_by_request"])!=set(step["prefill_by_request"]):
            raise ValueError(f"Incomplete worker assignment at step {i}")
        step_tasks=set()
        for internal,n in step["tokens_by_request"].items():
            rid=internal if internal in owners else re.sub(r"-[0-9a-f]{8}$","",internal)
            if not 0<=step["prefill_by_request"][internal]<=n:
                raise ValueError(f"Invalid allocation for {rid}")
            owner=owners[rid]
            step_tasks.add(owner)
            request_set.add(rid)
            new=step["new_requests"].get(internal)
            if new and rid not in first_admit:
                first_admit[rid]=new["prompt_length"]-new["computed_before"]
        widths[len(step["tokens_by_request"])]+=1
        distinct_task_width[len(step_tasks)]+=1
        assigned=sum(step["tokens_by_request"].values())
        step_prompt=sum(step["prefill_by_request"].values())
        scheduled_positions+=assigned
        if largest_task_step is None or len(step_tasks)>largest_task_step["count"]:
            largest_task_step=dict(step=i,count=len(step_tasks),before_ns=step["before_ns"],at_ns=step["at_ns"],
                                   tasks=[dict(benchmark=g,task_id=q) for g,q in sorted(step_tasks)],
                                   scheduled_tokens=assigned,original_prompt_positions=step_prompt)
        if "resumed_request_ids" in step and "preempted_request_ids" in step:
            event_steps+=1
            resumed_observations+=len(step["resumed_request_ids"])
            preempted_observations+=len(step["preempted_request_ids"])
        families=sorted({g for g,_ in step_tasks})
        exact_family_width[len(families)]+=1
        if len(families)>prior_peak:
            prior_peak=len(families)
            largest_example=dict(step=i,before_ns=step["before_ns"],at_ns=step["at_ns"],
                               families=families,scheduled_tokens=sum(step["tokens_by_request"].values()),
                               original_prompt_positions=sum(step["prefill_by_request"].values()))
        prompt_positions+=step_prompt
    if request_set!=set(by_id) or set(first_admit)!=request_set:
        raise ValueError("Worker and HTTP request ID sets differ")
    initial=values_from_metrics((root/"metrics-initial.prom").read_text())
    final=values_from_metrics((root/"metrics-final.prom").read_text())
    delta={k:final[k]-initial[k] for k in final if k in initial}
    reference=dict(prompt_tokens_total=sum(r["input_tokens"] for r in requests),
                   generation_tokens_total=sum(r["output_tokens"] for r in requests),
                   request_success_total=len(requests),
                   prompt_tokens_local_compute_total=sum(first_admit.values()))
    if not all(delta.get(k)==v for k,v in reference.items()):
        raise ValueError(f"Request totals and counters differ: {reference}, {delta}")
    if delta.get("num_preemptions_total")==0 and prompt_positions!=reference["prompt_tokens_local_compute_total"]:
        raise ValueError("Prompt position totals do not match unpreempted model")
    gated=[r for r in api if r["gated"]]
    gate_size=manifest.get("initial_gate",0)
    if (len(gated) != gate_size or len({owners[r["request_id"]] for r in gated}) != gate_size
            or any(r["gate_timeout"] for r in api)):
        raise ValueError(f"Expected {gate_size} requests in the first-request rendezvous, observed {len(gated)}; check task identities and timeouts")
    audit=dict(tasks=len(tasks),requests=len(requests),http_ids=len(api),worker_ids=len(request_set),
               worker_steps=len(worker),batch_width=dict(widths),distinct_family_width=dict(exact_family_width),
               distinct_task_width=dict(distinct_task_width),first_maximum_task_step=largest_task_step,
               first_maximum_family_step=largest_example,raw_original_prompt_positions=prompt_positions,
               worker_scheduled_output_positions=scheduled_positions-prompt_positions,
               prompt_positions_minus_first_admission_local_compute=prompt_positions-sum(first_admit.values()),
               worker_scheduling_events=dict(nonempty_steps_with_flags=event_steps,
                       resumed_req_ids_reported=resumed_observations if event_steps else None,
                       preempted_req_ids_reported=preempted_observations if event_steps else None),
               counter_deltas=delta,verified_counter_values=reference,gate_tasks=len(gated),
               native_result_files={t["key"]:t["result"] for t in manifest["tasks"]})
    observations = dict(title=manifest.get("title","Agent / vLLM"), tasks=tasks, requests=requests)
    if scheduled:
        observations["schedule_origin_ns"] = run_origin
    write_json(root/"agent-observations.json", observations)
    write_json(root/"data-path-audit.json",audit)
    print(json.dumps(audit,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    collect(parser.parse_args().run_dir.resolve())
