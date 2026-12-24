#!/usr/bin/env python3
"""Multi-GPU Dynamic Dispatcher for `/XYAIFS00/.../replays/qwen3.6/policy`.

Strictly honors `COLD/locks/NODE_<alias>.lock` and `extra_nodes.conf` (never preempts or disturbs
other running tasks!), enforces `/var/tmp > 76G` disk headroom, and restricts CPU-heavy `M5`
to single-pod physical motherboards (`zero` cross-pod CPU contention).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import socket
import subprocess
import time

COLD = Path("/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving")
POLICY_ROOT = COLD / "replays/qwen3.6/policy"
HARNESS = POLICY_ROOT / "harness"
WORKER_SH = HARNESS / "run_policy_worker.sh"
BCTL = str(COLD / "bin/benchctl")

DEFAULT_NODES: list[tuple[str, str]] = [
    ("nscc9", "deeplearni-1415152"),
    ("nscc2", "deeplearni-24121155"),
    ("nscc3", "deeplearni-24122827"),
    ("nscc8", "deeplearni-141255089v5"),
    ("nscc6", "deeplearni-14144424"),
    ("nscc", "deeplearni-11121657"),
    ("nscc5", "deeplearni-11121824"),
    ("nscc7", "deeplearni-14125335"),
]

# Shared multi-pod motherboards where CPU-saturated `M5` should NOT be scheduled
SHARED_MULTI_POD_BOOTS = frozenset(("e0709f2e", "d7b8db16"))


def _ssh_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}


def load_dynamic_nodes() -> list[tuple[str, str]]:
    """Load up-to-date `host=alias` mappings from `COLD/locks/extra_nodes.conf`."""
    conf_p = COLD / "locks/extra_nodes.conf"
    alias_to_host = {a: h for a, h in DEFAULT_NODES}
    if conf_p.is_file():
        for ln in conf_p.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            host, alias = [x.strip() for x in s.split("=", 1)]
            if host and alias:
                alias_to_host[alias] = host
    # Keep priority ordering (single-pod candidates first)
    ordered_aliases = ["nscc9", "nscc2", "nscc3", "nscc8", "nscc6", "nscc", "nscc5", "nscc7"]
    out: list[tuple[str, str]] = []
    for a in ordered_aliases:
        if a in alias_to_host:
            out.append((a, alias_to_host.pop(a)))
    for a, h in sorted(alias_to_host.items()):
        out.append((a, h))
    return out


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
    return (chk.stdout or "").strip() if chk.returncode == 0 else ""


def inspect_locks(nodes: list[tuple[str, str]], desc_prefix: str) -> tuple[list[tuple[str, str]], list[str]]:
    free_n: list[tuple[str, str]] = []
    our_n: list[str] = []
    for alias, host in nodes:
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
        is_ours = (lock_user == "hitsz_miaozhang_1") and desc.startswith(desc_prefix)
        if is_ours and lock_pid.isdigit():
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
                    f"kill -0 {lock_pid} 2>/dev/null && echo ALIVE || echo DEAD",
                ],
                capture_output=True,
                text=True,
                env=_ssh_env(),
            )
            if "DEAD" in (chk.stdout or ""):
                subprocess.run(["rm", "-rf", str(lk.parent)], check=False)
                free_n.append((alias, host))
                continue
        if is_ours:
            our_n.append(f"{alias}:{desc}")
    return free_n, our_n


def is_table_done(pol: str, scen: str, var: str) -> bool:
    vl = var.lower()
    d = POLICY_ROOT / "runs/vllm" / pol / scen / "runs" / f"{pol}-live-vllm-{vl}"
    sp = d / "multi-engine-replay-summary.json"
    kp = d / "duru-runtime-proof.json"
    if not (sp.is_file() and kp.is_file()):
        return False
    try:
        s = json.loads(sp.read_text(encoding="utf-8"))
        kd = json.loads(kp.read_text(encoding="utf-8"))
        return bool(s.get("audit_passed")) and bool(kd.get("hook_active")) and int(kd.get("schedule_steps") or 0) > 0
    except Exception:
        return False


def is_table_claimed(pol: str, scen: str, var: str) -> bool:
    vl = var.lower()
    cl = POLICY_ROOT / "runs/vllm" / pol / scen / "runs" / f"{pol}-live-vllm-{vl}.claim_lock"
    return cl.is_dir()


def count_table_fails(pol: str, scen: str, var: str) -> int:
    vl = var.lower()
    fdir = POLICY_ROOT / "_aux/failed" / pol / scen
    if not fdir.is_dir():
        return 0
    pref = f"{pol}-live-vllm-{vl}_"
    return sum(1 for p in fdir.iterdir() if p.name.startswith(pref))


def dispatch_unit(alias: str, host: str, scen: str, pol: str, var: str, desc_prefix: str) -> bool:
    probe_cmd = (
        "vt=$(df -BG /var/tmp | awk 'NR==2 {gsub(\"G\",\"\",$4); print $4}'); "
        "gp=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' | wc -l); "
        "echo \"${vt:-0} ${gp:-99}\""
    )
    chk = subprocess.run(
        ["ssh", "-n", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=6", host, probe_cmd],
        capture_output=True,
        text=True,
        env=_ssh_env(),
    )
    if chk.returncode != 0:
        return False
    parts = (chk.stdout or "0 99").strip().split()
    try:
        vt_gb = int(parts[0])
        gp_cnt = int(parts[1]) if len(parts) > 1 else 99
    except ValueError:
        return False
    if vt_gb <= 76 or gp_cnt > 0:
        return False

    desc = f"{desc_prefix}{scen}_{pol}_{var}_{alias}"
    ts = time.strftime("%H%M%S", time.gmtime())
    log_dir = POLICY_ROOT / "_aux/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"pol_{pol}_{scen}_{var}_{alias}_{ts}.log"

    remote_cmd = (
        f"nohup setsid {BCTL} run --by hitsz_miaozhang_1 --desc '{desc}' -- "
        f"bash {WORKER_SH} {scen} {pol} {var} </dev/null > '{log_file}' 2>&1 & "
        f"sleep 1; echo DISPATCH_OK_$(hostname)"
    )
    p = subprocess.run(
        ["ssh", "-n", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10", host, remote_cmd],
        capture_output=True,
        text=True,
        env=_ssh_env(),
    )
    ok = p.returncode == 0 and "DISPATCH_OK_" in (p.stdout or "")
    print(f"[policy-dispatch] {alias} ({host}) -> {scen}/{pol}/{var}: ok={ok} log={log_file.name}", flush=True)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="Autonomous multi-GPU dispatcher for replays/qwen3.6/policy.")
    ap.add_argument("--policy", default="duru")
    ap.add_argument("--scenarios", default="M1,M6,M0,M2,M3,M5")
    ap.add_argument("--num-tables", type=int, default=3)
    ap.add_argument("--max-gpus", type=int, default=8)
    ap.add_argument("--allow-shared-m5", action="store_true", default=False)
    args = ap.parse_args()

    scen_var_prefix = {
        "M0": "M0_T",
        "M1": "M1D_T",
        "M2": "M2P_T",
        "M3": "M3P_T",
        "M5": "M5V2_T",
        "M6": "M6P_T",
    }
    scens = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    units: list[tuple[str, str]] = []
    for t_idx in range(1, args.num_tables + 1):
        for sc in scens:
            units.append((sc, f"{scen_var_prefix[sc]}{t_idx:02d}"))

    desc_prefix = f"policy_{args.policy}_"
    status_file = POLICY_ROOT / "reports" / f"LIVE_PROGRESS_{args.policy.upper()}.json"
    status_file.parent.mkdir(parents=True, exist_ok=True)

    while True:
        nodes = load_dynamic_nodes()
        done_list, active_list, pend_list, fail_list = [], [], [], []
        for sc, var in units:
            if is_table_done(args.policy, sc, var):
                done_list.append(f"{sc}:{var}")
            elif is_table_claimed(args.policy, sc, var):
                active_list.append(f"{sc}:{var}")
            elif count_table_fails(args.policy, sc, var) >= 2:
                fail_list.append(f"{sc}:{var}")
            else:
                pend_list.append((sc, var))

        free_nodes, our_nodes = inspect_locks(nodes, desc_prefix)
        doc = {
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "master_host": socket.gethostname(),
            "master_pid": os.getpid(),
            "policy": args.policy,
            "target_total": len(units),
            "done_count": len(done_list),
            "active_count": len(active_list),
            "pending_count": len(pend_list),
            "quarantined_count": len(fail_list),
            "our_locked_nodes": our_nodes,
            "done": done_list,
            "active": active_list,
            "quarantined": fail_list,
        }
        status_file.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(
            f"[policy-master] {doc['updated_utc']} done={len(done_list)}/{len(units)} "
            f"active={len(active_list)} pend={len(pend_list)} free_nodes={[a for a, _ in free_nodes]} our={our_nodes}",
            flush=True,
        )

        if not pend_list and not active_list and not our_nodes:
            print(f"[policy-master] ALL {len(done_list)}/{len(units)} COMPLETED (quarantined={fail_list})!", flush=True)
            break

        slots_left = max(0, args.max_gpus - len(our_nodes))
        if slots_left > 0 and free_nodes and pend_list:
            remaining_pend = list(pend_list)
            for alias, host in free_nodes:
                if slots_left <= 0 or not remaining_pend:
                    break
                boot_id = probe_node_boot_id(host)
                if not boot_id:
                    continue
                picked_idx: int | None = None
                for idx, (sc, _var) in enumerate(remaining_pend):
                    if sc == "M5" and (not args.allow_shared_m5) and (boot_id in SHARED_MULTI_POD_BOOTS):
                        continue
                    picked_idx = idx
                    break
                if picked_idx is None:
                    continue
                sc, var = remaining_pend[picked_idx]
                if dispatch_unit(alias, host, sc, args.policy, var, desc_prefix):
                    remaining_pend.pop(picked_idx)
                    slots_left -= 1
                    time.sleep(2.0)

        time.sleep(20.0)


if __name__ == "__main__":
    main()
