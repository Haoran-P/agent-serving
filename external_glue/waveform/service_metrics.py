"""Aggregate monotonic agent, HTTP, worker, Prometheus and NVML observations."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import re

from merge_gpu_metrics import join
from render_waveform import normalize_trace, render_html, strict_json, write_output

SEC = 1_000_000_000
HERE = Path(__file__).resolve().parent
COUNTERS = ("generation_tokens_total", "prefix_cache_hits_total", "prefix_cache_queries_total")
GAUGES = {
    "kv_cache_usage_perc": ("KV 池使用率", "%", 100),
    "num_requests_running": ("vLLM 运行请求数", "请求", 1),
    "num_requests_waiting": ("vLLM 等待请求数", "请求", 1),
    "num_preemptions_total": ("vLLM 累计抢占", "次", 1),
}
CATEGORY = {"agent": "Agent 解题", "turn": "模型请求", "tool": "工具调用", "barrier": "实验同步",
            "first_output": "首个输出", "prefill": "Worker · prompt 位置", "decode": "Worker · 输出位置",
            "stage": "任务阶段", "worker_gap": "调度中断结束"}

def json_file(path):
    return strict_json(path.read_text())

def lines(path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def interval_union(items):
    union = []
    for a, b in sorted(items):
        if b < a:
            raise ValueError("interval end precedes start")
        if b == a:
            continue
        if union and a <= union[-1][1]:
            union[-1] = (union[-1][0], max(b, union[-1][1]))
        else:
            union.append((a, b))
    return union

def duration(items):
    return sum(b - a for a,b in interval_union(items))

def intersect(items, a, b):
    return interval_union((max(a, x), min(b, y)) for x,y in items if x < b and y > a)

def overlap(union1, union2):
    return sum(duration(intersect(union2, a, b)) for a,b in union1)

def quantile(values, fraction):
    if not values:
        return None
    return sorted(values)[math.ceil(len(values)*fraction) - 1]

def span(label, category, start, end, track=None, **metadata):
    return dict(type="span", label=label, category=category, start=start, end=end,
                track=track or category, metadata=metadata)

def marker(label, category, at, track=None, **metadata):
    return dict(type="marker", label=label, category=category, at=at, track=track or category, metadata=metadata)

def task_key(item):
    return item["benchmark"], item["task_id"]

def checked_interval(item, bounds):
    a,b = int(item["start_ns"]), int(item["end_ns"])
    if not bounds[0] <= a <= b <= bounds[1]:
        raise ValueError(f"outside observation bounds {bounds}: {(a,b)}")
    return a,b

def checked_count(value, name):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"invalid {name}: {value}")
    return value

def task_statistics(task, calls, bounds, events, origin):
    a,b = int(task["agent_start_ns"]),int(task["agent_end_ns"])
    if not bounds[0] <= a <= b <= bounds[1]:
        raise ValueError(f"invalid agent interval {a},{b} for {task_key(task)}")
    events.append(span("Agent 解题", "agent", a, b, "任务阶段"))
    gates = []
    for g in task.get("gates", []):
        x,y = checked_interval(g, bounds)
        gates.append((x,y))
        events.append(span(g.get("label") or "等待实验同步", "barrier", x,y, "实验同步"))
    gates = intersect(gates, a,b)
    exclusions = []
    grade_intervals={(e["start"],e["end"]) for e in events if e["type"]=="span" and e["category"]=="grade"}
    for exclusion in task.get("agent_exclusions", []):
        x,y = checked_interval(exclusion,bounds)
        exclusions.append((x,y))
        if (x,y) not in grade_intervals:
            events.append(span(exclusion.get("name") or exclusion.get("label") or "评分", "grade", x,y, "评分"))
            grade_intervals.add((x,y))
    exclusions = intersect(exclusions,a,b)
    excluded = interval_union(gates+exclusions)
    active = b-a-duration(excluded)
    tools = task.get("tools")
    complete = tools is not None and task.get("tools_complete", True)
    measured_calls, blocked, calls_missing_duration = [], [], 0
    for t in tools or []:
        if t.get("dispatched") is False:
            continue
        x = int(t["start_ns"])
        y = t.get("end_ns")
        if not bounds[0] <= x <= bounds[1] or (y is not None and not x <= y <= bounds[1]):
            raise ValueError(f"invalid tool interval {t.get('name')} in {task_key(task)}")
        if x > b or (y is not None and y < a):
            continue
        if any(i<=x<j and y is not None and y<=j for i,j in exclusions):
            continue
        measured_calls.append(t)
        label=t.get("name") or "工具"
        meta=dict(status=t.get("status"),role=t.get("role"),blocking=t.get("blocking",True))
        if y is None:
            events.append(marker(label+" · 仅记录开始","tool",x,"工具",**meta))
        else:
            events.append(span(label,"tool",x,y,"工具",**meta))
        if t.get("blocking", True):
            if y is None:
                calls_missing_duration += 1
            else:
                blocked.append((max(x,a), min(y,b)))
    blocked = interval_union(blocked)
    wait_ns = duration(blocked) - overlap(blocked, excluded)
    measured = [c for c in calls if c["input_tokens"] is not None and c["output_tokens"] is not None]
    result = dict(benchmark=task["benchmark"], task_id=task["task_id"], status=task["status"],
                  score=task.get("score"), llm_calls=len(calls), calls_with_usage=len(measured),
                  calls_by_role=json.dumps(dict(Counter(c["role"] for c in calls)), ensure_ascii=False))
    for key in ("input_tokens", "output_tokens"):
        values = [c[key] for c in calls if c[key] is not None]
        result[key] = sum(values) if len(values)==len(calls) else None
        result["observed_"+key] = sum(values)
        result[key+"_per_call_p50"] = quantile(values, .50)
        result[key+"_per_call_p95"] = quantile(values, .95)
        result[key+"_per_call_mean"] = sum(values)/len(values) if values else None
    for key in ("ttft_ms","queue_time_ms"):
        values=[c[key] for c in calls if c[key] is not None]
        result[key+"_p50"]=quantile(values,.50)
        result[key+"_p95"]=quantile(values,.95)
    delay_coverage = complete and not calls_missing_duration
    result.update(tool_calls=len(measured_calls) if complete else None,
                  observed_tool_calls=len(measured_calls), tool_wait_s=wait_ns/SEC if delay_coverage else None,
                  tool_wait_ratio=wait_ns/active if active and delay_coverage else None,
                  e2e_s=(bounds[1]-bounds[0])/SEC, agent_s=active/SEC, gate_s=duration(gates)/SEC,
                  other_excluded_s=duration(exclusions)/SEC, total_excluded_s=duration(excluded)/SEC,
                  task_start_s=(bounds[0]-origin)/SEC, task_end_s=(bounds[1]-origin)/SEC,
                  agent_start_s=(a-origin)/SEC,agent_end_s=(b-origin)/SEC)
    return result

def prepare_observations(obs):
    origin = (int(obs["schedule_origin_ns"]) if "schedule_origin_ns" in obs
              else min(int(t["start_ns"]) for t in obs["tasks"]))
    end = max(int(t["end_ns"]) for t in obs["tasks"])
    if end <= origin:
        raise ValueError("run needs positive duration")
    tasks, summaries, calls, ids, requests = [], [], [], {}, []
    grouped = defaultdict(list)
    for r in obs["requests"]:
        grouped[task_key(r)].append(r)
    keys = list(map(task_key, obs["tasks"]))
    if len(set(keys))!=len(keys) or not set(grouped).issubset(keys):
        raise ValueError("duplicate task keys or unowned requests")
    for t in sorted(obs["tasks"], key=lambda t:t["start_ns"]):
        key = task_key(t)
        start, stop = checked_interval(t,(origin,end))
        label = t.get("label") or " · ".join(map(str,key))
        events, task_calls = [], []
        for entry in t.get("events", []):
            x,y = checked_interval(entry,(start,stop))
            events.append(span(entry["label"],entry.get("category","stage"),x,y,entry.get("track","任务阶段")))
        for turn,r in enumerate(sorted(grouped[key], key=lambda x:x["start_ns"]),1):
            x,y = checked_interval(r,(start,stop))
            rid = r["request_id"]
            if not rid or rid in ids:
                raise ValueError(f"duplicate or missing request id {rid!r}")
            number = r.get("turn",turn)
            role = r.get("role") or "agent"
            first = r.get("first_token_ns")
            if first is not None and not x <= first <= y:
                raise ValueError(f"invalid first-token time for {rid}")
            for field in ("queue_time_ms", "ttft_ms"):
                if r.get(field) is not None and not (math.isfinite(r[field]) and r[field]>=0):
                    raise ValueError(f"invalid {field} for {rid}")
            row = dict(benchmark=key[0], task_id=key[1], turn=number, role=role, request_id=rid,
                       status=r.get("status","completed"),
                       start_s=(x-origin)/SEC, end_s=(y-origin)/SEC, duration_s=(y-x)/SEC,
                       input_tokens=checked_count(r.get("input_tokens"),"input_tokens"),
                       output_tokens=checked_count(r.get("output_tokens"),"output_tokens"),
                       queue_time_ms=r.get("queue_time_ms"), ttft_ms=r.get("ttft_ms"),
                       client_ttft_ms=(first-x)/1e6 if first is not None else None,
                       client_boundary=r.get("client_boundary",r.get("timing_source")),
                       mean_itl_ms=r.get("mean_itl_ms"))
            task_calls.append(row)
            calls.append(row)
            ids[rid] = len(requests)
            requests.append((r,len(tasks),number,label))
            events.append(span(f"请求 {number} · {role}", "turn", x,y, "模型请求",
                               **{k:row[k] for k in ("request_id","status","role","input_tokens","output_tokens",
                                                       "queue_time_ms","ttft_ms","client_ttft_ms","mean_itl_ms","client_boundary")}))
            if first is not None:
                events.append(marker(f"请求 {number} · 客户端首个输出","first_output",first,"模型请求"))
        summary = task_statistics(t,task_calls,(start,stop),events,origin)
        if "schedule_origin_ns" in obs:
            planned, submitted = t["planned_ns"], t["submitted_ns"]
            if not origin <= planned <= submitted <= start:
                raise ValueError(f"invalid planned, submitted or launch time for {key}")
            schedule = dict(planned_s=(planned-origin)/SEC, submitted_s=(submitted-origin)/SEC,
                            dispatch_lag_ms=(submitted-planned)/1e6)
            summary.update(schedule)
            events.append(marker("计划投放", "planned", planned, "投放", **schedule))
            events.append(marker("实际投放", "submitted", submitted, "投放", **schedule))
        summaries.append(summary)
        # Canonical pair in a JSON string keeps IDs collision-free even when task names contain separators.
        tasks.append(dict(id=json.dumps(list(key),ensure_ascii=False,separators=(",",":")), label=label,
                          start=start,end=stop,events=events,metadata=summary))
    return origin,end,tasks,summaries,calls,ids,requests

def series(key,label,unit,source,description,samples,period=None):
    m = dict(id=key,label=label,unit=unit,source=source,description=description,samples=samples)
    if period:
        m["interval_ns"]=period
    return m

def point(at,value):
    return dict(at=at,value=value)

class Windows:
    """Half-open intervals; the final interval includes the observation end."""
    keys = ("arrivals","completions","logical_input","missing_input","worker_prompt",
            "generated","prefix_hits","prefix_queries","counter_observations")
    def __init__(self,origin,end,period):
        self.origin,self.end,self.period=origin,end,period
        self.rows=[]
        for a in range(origin,end,period):
            b=min(end,a+period)
            self.rows.append(dict(start_ns=a-origin,end_ns=b-origin,duration_s=(b-a)/SEC,
                                  **dict.fromkeys(self.keys,0)))

    def at(self,t):
        if not self.origin<=t<=self.end:
            raise ValueError(f"window observation outside task time span: {t}")
        return self.rows[min((t-self.origin)//self.period,len(self.rows)-1)]

    def rate(self,key):
        result=[]
        for w in self.rows:
            known = (key!="logical_input" or not w["missing_input"]) and (key!="generated" or w["counter_observations"])
            value=w[key]/w["duration_s"] if known else None
            result.append(point((w["start_ns"]+w["end_ns"])//2,value))
        return result

    def prefix(self):
        return [point((w["start_ns"]+w["end_ns"])//2,100*w["prefix_hits"]/w["prefix_queries"]
                      if w["prefix_queries"] else None) for w in self.rows]

def worker_trace(path,tasks,requests,ids,windows):
    catalog, spans, last = [], {}, {}
    request_labels = [[label,number,r["request_id"],r["benchmark"]] for r,_,number,label in requests]
    coverage = Counter()
    for step in lines(path):
        a,b = int(step["before_ns"]), int(step["at_ns"])
        if b<windows.origin or a>windows.end:
            continue
        if not windows.origin<=a<=b<=windows.end:
            raise ValueError("task observation cuts through worker call")
        row=[step["step"],a-windows.origin,b-windows.origin]
        tokens,prefill=step["tokens_by_request"],step["prefill_by_request"]
        if tokens.keys()!=prefill.keys() or not tokens:
            raise ValueError(f"incomplete worker step {step['step']}")
        if catalog and not (catalog[-1][0]<row[0] and catalog[-1][2]<row[2]):
            raise ValueError("unordered worker steps")
        for internal,n in tokens.items():
            rid=internal if internal in ids else re.sub(r"-[a-f0-9]{8}$","",internal)
            if rid not in ids:
                raise ValueError(f"unowned worker request {internal}")
            idx=ids[rid]
            _,ti,turn,_=requests[idx]
            p=prefill[internal]
            if not (0<=p<=n and n>0):
                raise ValueError(f"invalid worker token split for {rid}")
            row.extend([idx,p,n-p])
            coverage[idx]+=1
            if idx in last and step["step"]!=last[idx]+1:
                tasks[ti]["events"].append(marker(f"请求 {turn} · 恢复调度","worker_gap",a,"vLLM worker",
                                          previous_step=last[idx],current_step=step["step"]))
            last[idx]=step["step"]
            for phase,count in (("prefill",p),("decode",n-p)):
                if count==0:
                    continue
                key=(idx,phase)
                previous=spans.get(key)
                if previous and previous["metadata"]["last_step"]+1==step["step"]:
                    previous["end"]=b
                    previous["metadata"]["last_step"]=step["step"]
                    previous["metadata"]["scheduled_tokens"]+=count
                else:
                    event=span(f"请求 {turn} · {phase}",phase,a,b,"vLLM worker",request_id=rid,
                               scheduled_tokens=count,first_step=step["step"],last_step=step["step"])
                    spans[key]=event
                    tasks[ti]["events"].append(event)
        windows.at(b)["worker_prompt"]+=sum(prefill.values())
        catalog.append(row)
    for i,(r,_,_,_) in enumerate(requests):
        if r.get("output_tokens",0) and not coverage[i]:
            raise ValueError(f"completed request without worker steps: {r['request_id']}")
    return dict(requests=request_labels,steps=catalog)

def _detect_engine(run=None, body=""):
    if run is not None:
        for fname in ("run-device.json", "run-config.json"):
            fp = Path(run) / fname
            if fp.is_file():
                try:
                    doc = json.loads(fp.read_text(encoding="utf-8"))
                    eng = doc.get("engine")
                    if eng:
                        return str(eng).strip().lower()
                except Exception:
                    pass
    if body:
        if "vllm:" in body:
            return "vllm"
        if "sglang:" in body:
            return "sglang"
        if "lmdeploy:" in body:
            return "lmdeploy"
    return None


def _ensure_repo_on_path():
    import sys
    repo_root = str(HERE.parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def snapshots(path, engine=None):
    p = Path(path)
    body = p.read_text(encoding="utf-8")
    eff_engine = engine or _detect_engine(p.parent, body)
    _ensure_repo_on_path()
    from bench.harness.engine_manager import values_from_metrics
    parsed = values_from_metrics(body, engine=eff_engine)
    return {k: float(v) for k, v in parsed.items() if k in COUNTERS or k in GAUGES or k.endswith("_total")}


def read_engine(run, windows):
    run = Path(run)
    engine = _detect_engine(run)
    _ensure_repo_on_path()
    from bench.harness.adapters.base import compute_prometheus_deltas
    samples_path = run / "engine-samples.jsonl"
    raw_data = list(lines(samples_path)) if samples_path.is_file() else []
    data = [s for s in raw_data if isinstance(s, dict) and "at" in s]
    if any(a["at"] >= b["at"] for a, b in zip(data, data[1:])):
        raise ValueError("engine sample clock did not increase")

    def anchor(side, moment):
        file = run / f"metrics-{side}.prom"
        if file.exists():
            return snapshots(file, engine=engine)
        candidates = [
            s for s in data
            if isinstance(s.get("values"), dict)
            and any(k in s["values"] for k in COUNTERS)
            and (s["at"] <= moment if side == "initial" else s["at"] >= moment)
        ]
        if not candidates:
            return {}
        return dict(candidates[-1 if side == "initial" else 0]["values"])

    initial = anchor("initial", windows.origin)
    final = anchor("final", windows.end)
    gauges = {k: [] for k in GAUGES}
    samples = []
    for s in data:
        if not windows.origin <= s["at"] <= windows.end:
            continue
        v = s.get("values")
        if not isinstance(v, dict):
            continue
        for k, (_, _, mul) in GAUGES.items():
            value = v.get(k)
            gauges[k].append(point(s["at"] - windows.origin, None if value is None else value * mul))
        if any(k in v for k in COUNTERS):
            samples.append((s["at"], v))
    prev = dict(initial)
    totals = {}
    columns = (
        ("generation_tokens_total", "generated"),
        ("prefix_cache_hits_total", "prefix_hits"),
        ("prefix_cache_queries_total", "prefix_queries"),
    )
    # The snapshots surround a dedicated run. Credit changes at Prometheus publication
    # time rather than charging a whole request's output to its completion timestamp.
    seq_points = [*samples]
    if final:
        seq_points.append((windows.end, final))
    for at, v in seq_points:
        w = windows.at(at)
        step_deltas = compute_prometheus_deltas(prev, v)
        if "generation_tokens_total" in step_deltas:
            w["counter_observations"] += 1
        for key, column in columns:
            if key not in step_deltas:
                continue
            delta = step_deltas[key]
            if delta < 0 or not float(delta).is_integer():
                raise ValueError(f"counter reset or invalid token delta: {key} at {at}")
            w[column] += int(delta)
            totals[key] = totals.get(key, 0) + int(delta)
        for k, val in v.items():
            if k.endswith("_total") or k in COUNTERS:
                prev[k] = val
    if initial or final:
        for k, dv in compute_prometheus_deltas(initial, final).items():
            if k not in totals and k.endswith("_total"):
                totals[k] = dv
    src_label = f"{engine} Prometheus" if (engine and engine != "vllm") else "vLLM Prometheus"
    return [series(key, label, unit, src_label, "引擎定时采样。", gauges[key])
            for key, (label, unit, _) in GAUGES.items()], totals

def metric_series(catalog,engine,windows):
    width_metrics=[]
    for key,label,unit,index in [("worker_request_width","同批请求数","请求",None),
                                  ("worker_tokens","每步调度 token 数","token/步",0),
                                  ("worker_prompt_positions","每步 prompt 位置数","token/步",1),
                                  ("worker_output_positions","每步输出位置数","token/步",2)]:
        samples=[]
        for r in catalog["steps"]:
            if index is None:
                v=(len(r)-3)//3
            elif index==0:
                v=sum(r[4::3])+sum(r[5::3])
            else:
                v=sum(r[3+index::3])
            samples.append(point(r[2],v))
        width_metrics.append(series(key,label,unit,"vLLM GPU worker",
            "每点为一个非空 worker 调度步。prompt 与输出位置均含可能的再次调度，可悬停查看该步成员。",samples))
    specs=[
      ("arrivals","客户端请求到达率","请求/s","请求发送时刻"),
      ("completions","客户端请求完成率","请求/s","请求结束时刻，含失败尝试"),
      ("logical_input","逻辑输入到达吞吐","token/s","按发送时刻计完整输入长度，包含缓存前缀；窗口内有用量未知请求时留空"),
      ("worker_prompt","实际 prefill 调度吞吐","token/s","按 worker 返回时刻计原始 prompt 位置，包含重算"),
      ("generated","新生成输出吞吐","token/s","引擎 generation_tokens_total 的窗口增量，按采样报告时刻入窗")]
    metrics=[series(key,label,unit,source,"窗口增量除以实际窗口秒数；末窗使用实际长度。",windows.rate(key),windows.period)
             for key,label,unit,source in specs]
    metrics.append(series("prefix_hit_pct","KV 前缀缓存命中率","%","引擎 token 计数",
        "同一窗口内命中 token 增量除以查询 token 增量，零查询留空。",windows.prefix(),windows.period))
    return width_metrics+metrics+engine

def to_csv(rows,fieldnames):
    file=io.StringIO(newline="")
    writer=csv.DictWriter(file,fieldnames,lineterminator="\n",extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return "\ufeff"+file.getvalue()

def build(run, obs, period):
    origin,end,tasks,summaries,calls,ids,reqs=prepare_observations(obs)
    windows=Windows(origin,end,period)
    for r,_,_,_ in reqs:
        w=windows.at(int(r["start_ns"]))
        w["arrivals"]+=1
        if r.get("input_tokens") is not None:
            w["logical_input"]+=r["input_tokens"]
        else:
            w["missing_input"]+=1
        windows.at(int(r["end_ns"]))["completions"]+=1
    catalog=worker_trace(run/"gpu-worker-steps.jsonl",tasks,reqs,ids,windows)
    engine,counters=read_engine(run,windows)
    metrics=metric_series(catalog,engine,windows)
    for task in tasks:
        task["events"].sort(key=lambda e:e["at"] if "at" in e else e["start"])
        for obj in (task,*task["events"]):
            for key in ("at","start","end"):
                if obj.get(key) is not None:
                    obj[key]-=origin
    device=json_file(run/"run-device.json")
    meta=dict(device,origin_monotonic_ns=str(origin),service_metrics_version=1,worker_batches=catalog,
              window_ns=period,engine_counter_deltas=dict(counters),task_summaries=summaries)
    origin_description = ("零点为投放计划起点。任务外框从运行器启动子进程时起算。"
                          if "schedule_origin_ns" in obs else "零点为首个任务投放。")
    full=dict(schema_version=1,title=obs.get("title") or "Agent 与 vLLM 联合时间线",time_unit="ns",
        description=origin_description+"最末窗口按实际时长换算。Agent 解题时间扣除了人为同步和测评时段。Worker 区间使用主机调用时间。相邻调度步中断时分段显示。",category_labels=CATEGORY,metadata=meta,tasks=tasks,metrics=metrics)
    if "schedule_origin_ns" in obs:
        full["observation_start"] = 0
        full["category_labels"] = {**CATEGORY, "planned": "计划投放", "submitted": "实际投放"}
    gpu=run/"gpu-samples.jsonl"
    if gpu.exists():
        full=join(full,lines(gpu),device)
    for key in ("arrivals","completions","logical_input","worker_prompt","generated"):
        for w,p in zip(windows.rows,windows.rate(key)):
            w[key+"_per_s"]=p["value"]
    for w,p in zip(windows.rows,windows.prefix()):
        w["prefix_hit_pct"]=p["value"]
    return normalize_trace(full),summaries,calls,windows.rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--observations",type=Path, help="normalized task/request JSON")
    parser.add_argument("--window-s",type=float,default=1.0)
    parser.add_argument("--outdir",type=Path)
    args=parser.parse_args()
    if not math.isfinite(args.window_s) or args.window_s<=0 or round(args.window_s*SEC)<1:
        parser.error("window must be positive")
    run=args.run
    obs=json_file(args.observations or run/"agent-observations.json")
    trace,tasks,requests,windows=build(run,obs,round(args.window_s*SEC))
    out=args.outdir or run
    out.mkdir(exist_ok=True,parents=True)
    epoch=json_file(run/"run-start.json")["wall_time_ns"]//SEC
    stamp=datetime.fromtimestamp(epoch,timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for name,rows,fields in [("tasks",tasks,list(tasks[0])),("requests",requests,list(requests[0]) if requests else ["request_id","benchmark","task_id"]),
                             ("rate-windows",windows,list(windows[0]))]:
        write_output(out/f"agent-{name}-{stamp}.csv",to_csv(rows,fields))
    mainpath=out/f"agent-metrics-{stamp}"
    write_output(mainpath.with_suffix(".json"),json.dumps(trace,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
    from service_view import template
    write_output(mainpath.with_suffix(".html"),render_html(trace,template()))
    print(mainpath.with_suffix(".html"),f"{len(tasks)} tasks; {len(requests)} calls; {len(trace['metrics'])} metrics")

if __name__=="__main__":
    main()
