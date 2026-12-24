"""Build a launch manifest from preflighted task identities."""
import argparse
import json
from pathlib import Path
import sys
from run_agent_metrics import write_json

HERE=Path(__file__).resolve().parent

def build(root, gate=False):
    tasks=[]
    for family, tid in json.loads((root/"heavy-preflight.json").read_text()).items():
        args=[sys.executable,str(HERE/"adapters/heavy.py"),"run",family,"--run-dir",str(root),"--task",str(tid)]
        tasks.append(dict(key=family,benchmark=family,task_id=str(tid),args=args,result=family+"-result.json"))
    for family, entry in json.loads((root/"light-preflight.json").read_text()).items():
        tid=entry["task_id"]
        args=[sys.executable,str(HERE/"adapters/light_benchmarks.py"),"run",family,"--run-root",str(root),"--task-id",str(tid)]
        tasks.append(dict(key=family,benchmark=family,task_id=str(tid),args=args,result=family+"-result.json"))
    write_json(root/"manifest.json",dict(title="Qwen · 六类 benchmark 并发观测",model="Qwen3.6-35B-A3B",
               endpoint="http://127.0.0.1:18120",tasks=tasks,initial_gate=len(tasks) if gate else 0))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("--initial-gate",action="store_true",
                        help="Enable a first-request rendezvous for a synchronized comparison run")
    a=parser.parse_args()
    build(a.run_dir.resolve(),a.initial_gate)
