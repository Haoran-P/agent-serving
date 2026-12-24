#!/usr/bin/env python3
"""8-GPU Autonomous Master Dispatcher for 5-Variant `JITServe` Module Ablation (`6 × 4 × 5 = 120` Runs).

Reuses the 20 already-completed `M1` & `M6` (`T01, T02`) ablation runs (`audit_passed=True`) and executes
the remaining 100 runs across `M0, M1, M2, M3, M5, M6` × `T01..T04` × 5 single-variable ablation variants
(`120` ablation runs total, paired 1:1 with existing `NoOp` & `jitserve_vanilla` `T01..T04` = `168` runs):
  1. `jit_urgent_edf` : Pure single-queue `Urgent-EDF` lower-bound anchor
  2. `jit_no_cliff`   : `Full JITServe w/o ratio^100 Cliff Abandonment & Step-50 Demotion`
  3. `jit_no_group`   : `Full JITServe w/o Algorithm 1 Length Grouping & gmax_window=32`
  4. `jit_no_qrf`     : `Full JITServe w/o QRF & SLO Tracker` (Hold-Out global mean output length)
  5. `jit_no_graph`   : `Full JITServe w/o K-Medoids Pattern-Graph` (stage-myopic `rem_future_llm_s = 0`)
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import socket
import subprocess
import time

COLD = Path("/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving")
EXP = COLD / "replays/qwen3.6/ablations/jitserve_policy_v1"
SCRIPTS = EXP / "scripts"
WORKER_SH = SCRIPTS / "run_jitserve_ablation_worker.sh"
BCTL = str(COLD / "bin/benchctl")

MAX_OUR_GPUS = 8
MAX_FAIL_PER_RUN = 2

# Put the 3 single-pod exclusive physical motherboards (`nscc2, nscc3, nscc9`) FIRST so CPU-heavy `M5` claims them cleanly!
CANDIDATE_NODES: list[tuple[str, str]] = [
    ("nscc2", "deeplearni-114342"),       # boot=99ba9874 (exclusive 1-pod host)
    ("nscc3", "deeplearni-12122927"),     # boot=f467eaed (exclusive 1-pod host)
    ("nscc9", "deeplearni-1415152"),      # boot=cc3ddeed (exclusive 1-pod host)
    ("nscc8", "deeplearni-141255089v5"),  # boot=d7b8db16 (2-pod host with nscc6, disjoint taskset cores)
    ("nscc6", "deeplearni-14144424"),     # boot=d7b8db16 (2-pod host with nscc8, disjoint taskset cores)
    ("nscc7", "deeplearni-14125335"),     # boot=e0709f2e (3-pod host, disjoint taskset cores)
    ("nscc", "deeplearni-11121657"),      # boot=e0709f2e (3-pod host, disjoint taskset cores)
    ("nscc5", "deeplearni-11121824"),     # boot=e0709f2e (3-pod host, disjoint taskset cores)
]

# Restrict CPU-saturated `M5` (`m5_real_cpu`) strictly to 1-pod exclusive physical motherboards (`zero` cross-pod CPU contention!)
M5_EXCLUSIVE_BOOT_PREFIXES: tuple[str, ...] = ("99ba9874", "f467eaed", "cc3ddeed")

ABLATION_POLICIES: tuple[str, ...] = (
    "jitserve_vanilla",
    "jit_urgent_edf",
    "jit_no_cliff",
    "jit_no_group",
    "jit_no_qrf",
    "jit_no_graph",
)

SCEN_TOP5_TABLES: list[tuple[str, list[str]]] = [
    ("M5", [f"M5V2_T{i:02d}" for i in range(1, 4)]),
    ("M3", [f"M3P_T{i:02d}" for i in range(1, 4)]),
    ("M0", [f"M0_T{i:02d}" for i in range(1, 4)]),
    ("M2", [f"M2P_T{i:02d}" for i in range(1, 4)]),
    ("M1", [f"M1D_T{i:02d}" for i in range(1, 4)]),
    ("M6", [f"M6P_T{i:02d}" for i in range(1, 4)]),
]

BATCH_UNITS: list[tuple[str, str, list[str]]] = [
    (scen, pol, vlist)
    for scen, vlist in SCEN_TOP5_TABLES
    for pol in ABLATION_POLICIES
]

TARGET_TOTAL_RUNS = sum(len(vlist) for _, _, vlist in BATCH_UNITS)  # 120


def _ssh_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}


def probe_node_boot_id(host: str) -> str:
    chk = subprocess.run(
        [
            "ssh",
            "-n",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "ConnectTimeout=5",
            host,
            "cat /proc/sys/kernel/random/boot_id 2>/dev/null | cut -d- -f1",
        ],
        capture_output=True,
        text=True,
        env=_ssh_env(),
    )
    return (chk.stdout or "").strip()


def inspect_progress() -> tuple[dict[str, dict], int, dict[str, list[str]]]:
    st: dict[str, dict] = {}
    tot_done = 0
    quarantined_all: dict[str, list[str]] = {}

    for scen, pol, vlist in BATCH_UNITS:
        ukey = f"{scen}_{pol}"
        rdir = EXP / "vllm" / scen / "runs"
        fdir = EXP / "vllm" / scen / "_aux/failed"
        pref = f"{pol}-live-vllm-"

        fail_counts: Counter = Counter()
        if fdir.is_dir():
            for p in fdir.iterdir():
                nm = p.name
                if nm.startswith(pref):
                    rest = nm[len(pref):]
                    base_vl = rest.rsplit("_", 1)[0] if "_" in rest else rest
                    fail_counts[base_vl] += 1

        done, active, quarantined = [], [], []
        for v in vlist:
            vl = v.lower()
            d = rdir / f"{pref}{vl}"
            sp = d / "multi-engine-replay-summary.json"
            cl = rdir / f"{pref}{vl}.claim_lock"
            ok = False
            if sp.is_file():
                try:
                    ok = bool(json.loads(sp.read_text()).get("audit_passed"))
                except Exception:
                    ok = False
            if ok:
                done.append(v)
            else:
                if cl.is_dir():
                    active.append(v)
                if fail_counts[vl] >= MAX_FAIL_PER_RUN:
                    quarantined.append(f"{v}(fails={fail_counts[vl]})")

        q_set = {q.split("(", 1)[0] for q in quarantined}
        rem = [v for v in vlist if v not in done and v not in q_set and v not in active]
        if quarantined:
            quarantined_all[ukey] = quarantined
        st[ukey] = {
            "scen": scen,
            "pol": pol,
            "done": done,
            "active": active,
            "quarantined": quarantined,
            "rem": rem,
            "total": len(vlist),
        }
        tot_done += len(done)
    return st, tot_done, quarantined_all


def inspect_locks() -> tuple[list[tuple[str, str]], list[str]]:
    free_n: list[tuple[str, str]] = []
    our_n: list[str] = []
    for alias, host in CANDIDATE_NODES:
        lk = COLD / "locks" / f"NODE_{alias}.lock" / "meta.env"
        if not lk.parent.exists():
            free_n.append((alias, host))
            continue
        txt = lk.read_text(errors="replace") if lk.is_file() else ""
        desc, lock_pid, lock_user = "", "", ""
        for ln in txt.splitlines():
            if ln.startswith("LOCK_DESC="):
                desc = ln.split("=", 1)[1].strip().strip('"').strip("'")
            elif ln.startswith("LOCK_PID="):
                lock_pid = ln.split("=", 1)[1].strip().strip('"').strip("'")
            elif ln.startswith("LOCK_USER="):
                lock_user = ln.split("=", 1)[1].strip().strip('"').strip("'")
        is_ours = lock_user == "hitsz_miaozhang_1" and desc.startswith("jitserve_abl_")
        if is_ours and lock_pid.isdigit():
            chk = subprocess.run(
                ["ssh", "-n", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=6", host, f"kill -0 {lock_pid} 2>/dev/null && echo ALIVE || echo DEAD"],
                capture_output=True,
                text=True,
                env=_ssh_env(),
            )
            if "DEAD" in (chk.stdout or ""):
                print(f"[jitserve-self-heal] Reaping stale lock NODE_{alias}.lock (dead pid={lock_pid})", flush=True)
                subprocess.run(["rm", "-rf", str(lk.parent)], check=False)
                free_n.append((alias, host))
                continue
        if is_ours:
            our_n.append(f"{alias}:{desc}")
    return free_n, our_n


def dispatch_one(alias: str, host: str, scen: str, pol: str, targets: list[str]) -> bool:
    probe_cmd = (
        "vt=$(df -BG /var/tmp | awk 'NR==2 {gsub(\"G\",\"\",$4); print $4}'); "
        "gp=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' | wc -l); "
        "echo \"${vt:-0} ${gp:-99}\""
    )
    chk = subprocess.run(
        ["ssh", "-n", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=8", host, probe_cmd],
        capture_output=True,
        text=True,
        env=_ssh_env(),
    )
    parts = (chk.stdout or "0 99").strip().split()
    try:
        vt_gb = int(parts[0])
        gp_cnt = int(parts[1]) if len(parts) > 1 else 99
    except ValueError:
        vt_gb, gp_cnt = 0, 99
    if vt_gb <= 76 or gp_cnt > 0:
        print(f"[jitserve-dispatch] Skip {alias} ({host}): /var/tmp={vt_gb}G, active_gpu_procs={gp_cnt}", flush=True)
        return False

    targets_str = " ".join(targets)
    desc = f"jitserve_abl_mod_{scen}_{pol}_{alias}"
    ts = time.strftime("%H%M%S", time.gmtime())
    log_dir = EXP / "_aux/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"jits_mod_{scen}_{pol}_{alias}_{ts}.log"

    remote_cmd = (
        f"nohup setsid {BCTL} run --by hitsz_miaozhang_1 --desc '{desc}' -- "
        f"bash {WORKER_SH} {scen} {pol} {targets_str} </dev/null > '{log_file}' 2>&1 & "
        f"sleep 1; echo DISPATCH_OK_$(hostname)"
    )
    p = subprocess.run(
        ["ssh", "-n", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10", host, remote_cmd],
        capture_output=True,
        text=True,
        env=_ssh_env(),
    )
    ok = p.returncode == 0 and "DISPATCH_OK_" in (p.stdout or "")
    print(f"[jitserve-dispatch] {alias} ({host}) -> {scen}/{pol} ({targets_str}): rc={p.returncode} ok={ok} log={log_file.name}", flush=True)
    return ok


def write_status(
    st: dict[str, dict],
    tot_done: int,
    our_nodes: list[str],
    quarantined_all: dict[str, list[str]],
) -> None:
    by_pol_done: Counter = Counter()
    by_scen_done: Counter = Counter()
    for v in st.values():
        by_pol_done[v["pol"]] += len(v["done"])
        by_scen_done[v["scen"]] += len(v["done"])
    doc = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "updated_epoch": time.time(),
        "master_host": socket.gethostname(),
        "master_pid": os.getpid(),
        "ablation_done_of_108": tot_done,
        "target_total_runs": TARGET_TOTAL_RUNS,
        "quarantined": quarantined_all,
        "by_policy": {p: f"{by_pol_done[p]}/{len(SCEN_TOP5_TABLES) * 3}" for p in ABLATION_POLICIES},
        "by_scenario": {s: f"{by_scen_done[s]}/{len(ABLATION_POLICIES) * 3}" for s, _ in SCEN_TOP5_TABLES},
        "our_locked_nodes": our_nodes,
    }
    tmp = EXP / "reports/JITSERVE_ABL60_LIVE_PROGRESS.json.tmp"
    dst = EXP / "reports/JITSERVE_ABL60_LIVE_PROGRESS.json"
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dst)


def main() -> None:
    print(
        f"[jitserve-abl108-8gpu-master] Armed on {socket.gethostname()} pid={os.getpid()} at "
        f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} (Target={TARGET_TOTAL_RUNS} kernel-verified runs across 6 scenarios × Top-3 tables × 6 policies on <= {MAX_OUR_GPUS} A800 GPUs)",
        flush=True,
    )
    scen_rank = {s: idx for idx, (s, _) in enumerate(SCEN_TOP5_TABLES)}
    pol_rank = {p: idx for idx, p in enumerate(ABLATION_POLICIES)}

    while True:
        st, tot_done, quarantined_all = inspect_progress()
        free_nodes, our_nodes = inspect_locks()
        write_status(st, tot_done, our_nodes, quarantined_all)

        if tot_done >= TARGET_TOTAL_RUNS:
            print(f"[jitserve-abl150-8gpu-master] ALL {TARGET_TOTAL_RUNS}/{TARGET_TOTAL_RUNS} MODULE ABLATION RUNS COMPLETED! Building replay-index...", flush=True)
            subprocess.run([BCTL, "replay-index"], check=False)
            (EXP / "reports/JITSERVE_ABL150_DONE.json").write_text(
                json.dumps({"completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ablation_runs": tot_done, "target_runs": TARGET_TOTAL_RUNS}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[jitserve-abl150-8gpu-master] Done ({tot_done}/{TARGET_TOTAL_RUNS})! Exiting cleanly and releasing all GPUs.", flush=True)
            return

        any_rem = any(bool(v["rem"]) for v in st.values())
        if not any_rem and not our_nodes and quarantined_all:
            print(f"[jitserve-abl150-8gpu-master] Non-quarantined runs done ({tot_done}/{TARGET_TOTAL_RUNS}), pausing with quarantined={quarantined_all}", flush=True)
            return

        cur_locked = len(our_nodes)
        # Lockstep wave ordering: `M5, M3, M0, M2` catch up `T01, T02` first to align with `M1, M6`, then all 6 march `T03 -> T04 -> T05`!
        cand_items: list[tuple[int, int, int, str, str, str]] = []
        for scen, pol, _ in BATCH_UNITS:
            ukey = f"{scen}_{pol}"
            base_prog = len(st[ukey]["done"]) + len(st[ukey]["active"])
            for offset_i, v in enumerate(st[ukey]["rem"]):
                cand_items.append((base_prog + offset_i, scen_rank[scen], pol_rank[pol], scen, pol, v))
        cand_items.sort(key=lambda x: (x[0], x[1], x[2]))
        single_jobs: list[tuple[str, str, str]] = [(sc, pl, vr) for _, _, _, sc, pl, vr in cand_items]

        host_by_alias = dict(CANDIDATE_NODES)
        active_m5_boots: set[str] = set()
        for item in our_nodes:
            al, dsc = item.split(":", 1)
            if "_M5_" in dsc and al in host_by_alias:
                bid = probe_node_boot_id(host_by_alias[al])
                if bid:
                    active_m5_boots.add(bid)

        remaining_jobs = list(single_jobs)
        for alias, host in free_nodes:
            if cur_locked >= MAX_OUR_GPUS or not remaining_jobs:
                break
            bid = probe_node_boot_id(host)
            picked_idx: int | None = None
            for idx, (scen, pol, v) in enumerate(remaining_jobs):
                if scen == "M5":
                    if not bid or not any(bid.startswith(pfx) for pfx in M5_EXCLUSIVE_BOOT_PREFIXES):
                        continue
                    if bid in active_m5_boots:
                        continue
                if scen == "M0" and alias in ("nscc", "nscc5"):
                    # nscc/nscc5 keep 15G in /dev/shm/hitsz_miaozhang_1 leaving <40G for 48-task M0 SWE unpacks;
                    # route M0 to the 5 /var/tmp nodes (nscc2/3/6/8/9, >=138G) + nscc7 (51G /dev/shm).
                    continue
                picked_idx = idx
                break
            if picked_idx is None:
                continue
            scen, pol, v = remaining_jobs[picked_idx]
            if dispatch_one(alias, host, scen, pol, [v]):
                remaining_jobs.pop(picked_idx)
                cur_locked += 1
                if scen == "M5" and bid:
                    active_m5_boots.add(bid)
                time.sleep(2)

        time.sleep(15)


if __name__ == "__main__":
    main()
