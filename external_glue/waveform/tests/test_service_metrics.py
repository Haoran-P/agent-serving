"""Check counting boundaries, null semantics, overlapping waits and exact step widths."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from service_metrics import SEC, Windows, build, prepare_observations
from service_view import template


def fixture(directory):
    ns=lambda n: int(n*SEC)
    def interval(start,end):
        return dict(start_ns=ns(start),end_ns=ns(end))
    def call(benchmark,task_id,rid,start,end,inp,out):
        return dict(benchmark=benchmark,task_id=task_id,request_id=rid,role="agent",**interval(start,end),
                    input_tokens=inp,output_tokens=out,queue_time_ms=1,ttft_ms=11,
                    client_boundary="original-client")
    def write_jsonl(file,rows):
        (directory/file).write_text("".join(json.dumps(r)+"\n" for r in rows))
    tasks=[dict(benchmark="alpha",task_id="q",status="completed",score=1,**interval(0,2.5),agent_start_ns=ns(.1),agent_end_ns=ns(2.4),
                gates=[interval(.4,.6)],agent_exclusions=[dict(name="grader",**interval(.5,.7))],
                tools=[dict(name="a",**interval(.2,1.5)), dict(name="b",**interval(1,2.0)),
                       dict(name="async",blocking=False,**interval(.2,2.3))]),
           dict(benchmark="beta",task_id="q",status="completed",score=0,**interval(0,2.5),agent_start_ns=0,agent_end_ns=ns(2.5),tools=[])]
    calls=[call("alpha","q","r1",.01,1.1,6,1),call("alpha","q","r2",.02,1.2,4,1),
           call("beta","q","r3",.03,2.5,2,1)]
    calls[0]["first_token_ns"]=ns(.8)
    obs=dict(title="tiny pipeline",tasks=tasks,requests=calls)
    (directory/'agent-observations.json').write_text(json.dumps(obs))
    (directory/'run-start.json').write_text(json.dumps(dict(wall_time_ns=1_700_000_000*SEC)))
    (directory/'run-device.json').write_text('{}')
    write_jsonl("gpu-worker-steps.jsonl",[
        dict(before_ns=ns(.7),at_ns=ns(.71),step=12,tokens_by_request={"r1-aaaaaaaa":6,"r2":4,"r3":2},
             prefill_by_request={"r1-aaaaaaaa":6,"r2":4,"r3":2}),
        dict(before_ns=ns(.72),at_ns=ns(.73),step=13,tokens_by_request={"r1":1,"r2":1,"r3":1},
             prefill_by_request={"r1":0,"r2":0,"r3":0})])
    def values(gen,hits,queries):
        return dict(generation_tokens_total=gen,prefix_cache_hits_total=hits,prefix_cache_queries_total=queries,
                    num_requests_waiting=0,num_requests_running=1,num_preemptions_total=0,kv_cache_usage_perc=.2)
    write_jsonl("engine-samples.jsonl",[
        dict(at=ns(-.1),values=values(20,5,10)),dict(at=ns(.9),values=values(21,5,10)),
        dict(at=ns(1.9),values=values(21,7,14)),dict(at=ns(2.6),values=values(23,7,14))])
    return obs


class ServiceTests(unittest.TestCase):
    def test_full_counts(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            obs=fixture(path)
            trace,tasks,requests,windows=build(path,obs,SEC)
        first,next_task=tasks
        self.assertAlmostEqual(first["agent_s"],2.0)
        self.assertAlmostEqual(first["tool_wait_s"],1.5)
        self.assertAlmostEqual(first["tool_wait_ratio"],.75)
        self.assertAlmostEqual(first["total_excluded_s"],.3)
        self.assertEqual(first["tool_calls"],3)
        self.assertEqual(next_task["tool_wait_ratio"],0)
        self.assertEqual(next_task["tool_calls"],0)
        self.assertEqual(len(requests),3)
        self.assertIsNone(requests[-1]["client_ttft_ms"])
        self.assertEqual(requests[0]["client_ttft_ms"],790)
        metrics={m["id"]:[p["value"] for p in m["samples"]] for m in trace["metrics"]}
        self.assertEqual(metrics["prefix_hit_pct"],[None,50,None])
        self.assertEqual(metrics["kv_cache_usage_perc"],[20,20])
        self.assertEqual(metrics["worker_request_width"],[3,3])
        self.assertEqual(metrics["worker_tokens"],[12,3])
        self.assertEqual(metrics["worker_output_positions"],[0,3])
        self.assertEqual(metrics["logical_input"],[12,0,0])
        self.assertEqual(metrics["generated"],[1,0,4])
        self.assertEqual(metrics["completions"],[0,2,2])
        self.assertAlmostEqual(sum(w["duration_s"]*w["generated_per_s"] for w in windows),3)
        self.assertEqual(windows[-1]["completions"],1)
        self.assertEqual(trace["metadata"]["engine_counter_deltas"]["generation_tokens_total"],3)
        self.assertIn("task-summary-rows",template())
    def test_schedule_keeps_the_idle_prefix_and_original_task_durations(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            obs=fixture(path)
            obs["schedule_origin_ns"]=-50_000_000
            for task in obs["tasks"]:
                task.update(planned_ns=-10_000_000, submitted_ns=-1_000_000)
            trace,summaries,requests,windows=build(path,obs,SEC)
        self.assertEqual(trace["observation_start"],0)
        self.assertEqual(trace["tasks"][0]["start"],50_000_000)
        self.assertEqual([(e["category"],e["at"]) for e in trace["tasks"][0]["events"]
                          if e["category"] in {"planned","submitted"}],
                         [("planned",40_000_000),("submitted",49_000_000)])
        row=summaries[0]
        self.assertEqual((row["planned_s"],row["submitted_s"],row["task_start_s"],row["dispatch_lag_ms"]),
                         (.04,.049,.05,9))
        self.assertEqual((row["e2e_s"],row["agent_s"],requests[0]["start_s"]),(2.5,2.0,.06))
        self.assertEqual(windows[0]["start_ns"],0)
        self.assertEqual(trace["metadata"]["worker_batches"]["steps"][0][1],750_000_000)

    def test_partial_capture_and_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            obs=fixture(Path(d))
            obs['tasks'][1]["tools_complete"]=False
            obs["requests"][-1]["input_tokens"]=None
            _,_,_,tasks,_,_,_=prepare_observations(obs)
        self.assertIsNone(tasks[1]["tool_calls"])
        self.assertIsNone(tasks[1]["tool_wait_ratio"])
        self.assertIsNone(tasks[1]["input_tokens"])
        self.assertEqual(tasks[1]["observed_input_tokens"],0)
        self.assertEqual(tasks[1]["output_tokens"],1)
    def test_missing_counter_sample_is_blank(self):
        w=Windows(0,2*SEC,SEC)
        w.rows[0]["counter_observations"]=1
        self.assertEqual([v['value'] for v in w.rate("generated")],[0,None])
        self.assertEqual(w.at(SEC)["start_ns"],SEC)
        self.assertIsNone(w.prefix()[0]["value"])
    def test_dispatch_partial_tool_and_single_grader(self):
        with tempfile.TemporaryDirectory() as d:
            obs=fixture(Path(d))
            alpha,beta=obs["tasks"]
            alpha["events"]=[dict(label="original grader",category="grade",**{
                k:v for k,v in alpha["agent_exclusions"][0].items() if k!="name"})]
            beta["tools"]=[dict(name="candidate",dispatched=False),
                           dict(name="launched",start_ns=SEC,end_ns=None)]
            _,_,traces,tasks,_,_,_=prepare_observations(obs)
        self.assertEqual(tasks[1]["tool_calls"],1)
        self.assertIsNone(tasks[1]["tool_wait_ratio"])
        events=[e for e in traces[1]["events"] if e["category"]=="tool"]
        self.assertEqual([(e["type"],e["at"]) for e in events],[("marker",SEC)])
        self.assertEqual([e["label"] for e in traces[0]["events"] if e["category"]=="grade"],["original grader"])

if __name__=="__main__":
    unittest.main()
