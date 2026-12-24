#!/usr/bin/env python3
"""5-Policy Paired Evaluation & Report Builder for `replays/qwen3.6/ablations/jitserve_policy_v1` (v2).

Compares on identical arrival tables (`M0, M1, M3, M5, M6` × Top-3 tables = 15 tables, 75 paired runs):
  1. `noop`       : Native `vLLM` unthrottled FCFS (`max_num_seqs=48`, existing canonical baseline runs)
  2. `fcfs_gated` : `FCFSGatedPolicy` (`batch_size=16`, pure FIFO — isolates concurrency cap vs algorithm!)
  3. `edf`        : `EDFPolicy` (`batch_size=16`, Earliest-Deadline-First, `JITServe Appendix D.1.1`)
  4. `las`        : `LASPolicy` (`batch_size=16`, Least-Attained-Service, `JITServe §4.1`)
  5. `jitserve`   : `JITServePolicy` (`batch_size=16`, Hold-Out 32-Tree QRF + Pattern-Graph + Verbatim GMAX)

Includes BOTH:
  - End-to-End Task Deadline SLO Attainment & Urgent Token Goodput (`JITServe §3` Type 2/3), AND
  - Verbatim `JITServe §3 & §6.1` Type-1 (`C1`) Streaming Token Goodput (`TTFT <= 2.0s` and token `i`
    delivered within `TTFT_SLO + i * TBT_SLO` with `TBT_SLO = 100ms`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import datetime
import json
import math
from pathlib import Path
import statistics
from typing import Any

SCENARIO_SPECS: list[tuple[str, str, list[str], str]] = [
    ("M0", "stress/m0_heavy_v2",   ["M0_T01", "M0_T02", "M0_T03"],       "m0hv2-live-vllm-{vl}"),
    ("M1", "baseline/m1_pure_v4",  ["M1D_T01", "M1D_T02", "M1D_T03"],    "m1d-live-vllm-{vl}"),
    ("M3", "baseline/m3_pure_v2",  ["M3P_T01", "M3P_T02", "M3P_T03"],    "m3p-live-vllm-{vl}"),
    ("M5", "baseline/m5_real_cpu", ["M5V2_T01", "M5V2_T02", "M5V2_T03"], "m5v2-live-vllm-{vl}"),
    ("M6", "baseline/m6_pure_v2",  ["M6P_T01", "M6P_T02", "M6P_T03"],    "m6p-live-vllm-{vl}"),
]

POLICIES: tuple[str, ...] = (
    "noop",
    "fcfs_gated",
    "edf",
    "las",
    "jitserve",
    "jitserve_v2",
    "jitserve_vanilla",
    "jit_urgent_edf",
    "jit_no_qrf",
    "jit_no_graph",
    "jit_no_cliff",
    "jit_no_group",
)
TTFT_SLO_S = 2.0
TBT_SLO_S = 0.10


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def classify_urg(tag: str) -> str:
    tl = tag.lower()
    if "urgent_realtime" in tl or "urg_rt" in tl:
        return "C1"
    if "urgent_multiturn" in tl or "urg_mt" in tl:
        return "C2"
    if "urgent_heavy" in tl or "urg_heavy" in tl:
        return "C3"
    return "C2"


def effective_eval_deadline(ar: dict[str, str], urg_class: str, solo_s: float) -> float:
    raw_dl = (ar.get("deadline_s") or "").strip()
    if raw_dl:
        try:
            v = float(raw_dl)
            if v > 0:
                return v
        except ValueError:
            pass
    fam = (ar.get("benchmark") or "").strip().lower()
    if urg_class == "C1":
        if solo_s <= 1.5 and fam == "bfcl":
            return 6.0
        if solo_s <= 5.5 and fam == "hotpotqa":
            return 12.0
        return max(6.0, 2.5 * solo_s)
    if urg_class == "C2":
        return 2.5 * solo_s
    return 2.0 * solo_s


def compute_type1_streaming_goodput_tokens(ttft_s: float, e2e_s: float, out_tokens: int) -> int:
    """Verbatim `JITServe §3` Type-1 streaming token goodput under linear decode pacing:
    Token `i in {1..L_o}` counts toward goodput iff delivered by `TTFT_SLO + i * TBT_SLO`.
    """
    if out_tokens <= 0:
        return 0
    if out_tokens == 1:
        return 1 if ttft_s <= (TTFT_SLO_S + TBT_SLO_S) else 0
    tbt_obs = max(0.0, (e2e_s - ttft_s) / float(out_tokens - 1))
    on_time = 0
    for i in range(1, out_tokens + 1):
        t_i = ttft_s + (i - 1) * tbt_obs
        if t_i <= (TTFT_SLO_S + i * TBT_SLO_S):
            on_time += 1
    return on_time


def evaluate_all(
    cold_root: Path,
    ablation_root: Path,
    policies: tuple[str, ...] = POLICIES,
) -> dict[str, Any]:
    rows_out: list[dict[str, Any]] = []
    tot_runs = 0

    for s_code, base_rel, variants, noop_pat in SCENARIO_SPECS:
        base_root = cold_root / "replays/qwen3.6" / base_rel
        for pol in policies:
            serv_list: list[float] = []
            tok_s_list: list[float] = []
            goodput_tok_s_list: list[float] = []
            pre_list: list[float] = []
            urg_met = 0
            urg_tot = 0
            c1_stream_tok_met = 0
            c1_stream_tok_tot = 0
            tier_met: dict[str, int] = defaultdict(int)
            tier_tot: dict[str, int] = defaultdict(int)
            slow: dict[str, list[float]] = defaultdict(list)
            ttft_c1_s_list: list[float] = []

            for var in variants:
                vl = var.lower()
                if pol == "noop":
                    d = base_root / "vllm/runs" / noop_pat.format(vl=vl)
                else:
                    d = ablation_root / "vllm" / s_code / "runs" / f"{pol}-live-vllm-{vl}"

                sp = d / "multi-engine-replay-summary.json"
                if not sp.is_file():
                    raise FileNotFoundError(f"Missing summary: {sp}")
                s = json.loads(sp.read_text(encoding="utf-8"))
                if not s.get("audit_passed"):
                    raise RuntimeError(f"Audit not passed: {sp}")
                tot_runs += 1

                slo = json.loads((d / "slo-evaluation.json").read_text(encoding="utf-8"))
                t0_ns = int(json.loads((d / "run-start.json").read_text())["wall_time_ns"])
                t1_ns = int(json.loads((d / "run-end.json").read_text())["wall_time_ns"])
                serv_s = float(slo.get("serving_window_s") or ((t1_ns - t0_ns) / 1e9))
                serv_list.append(serv_s)

                # Per-task turn streaming metrics from gateway-requests.jsonl
                gw_turns_by_task: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
                gw_req_p = d / "gateway-requests.jsonl"
                if gw_req_p.is_file():
                    for ln in gw_req_p.read_text(errors="replace").splitlines():
                        if not ln.strip():
                            continue
                        gr = json.loads(ln)
                        rtid = str(gr.get("run_task_id") or "")
                        arr_ns = gr.get("gateway_arrival_ns")
                        fb_ns = gr.get("gateway_first_byte_ns")
                        end_ns = gr.get("gateway_end_ns")
                        ctok = int(gr.get("completion_tokens") or 0)
                        if rtid and arr_ns and end_ns and ctok > 0:
                            ttft_s = max(0.0, (int(fb_ns or end_ns) - int(arr_ns)) / 1e9)
                            e2e_turn_s = max(ttft_s, (int(end_ns) - int(arr_ns)) / 1e9)
                            gw_turns_by_task[rtid].append((ttft_s, e2e_turn_s, ctok))

                arr_by_id = {r["run_task_id"]: r for r in csv.DictReader((d / "arrivals.csv").open(encoding="utf-8"))}
                tot_out_tok = 0
                on_time_jitserve_goodput_tok = 0
                scored_window_s = float(slo.get("scored_window_s") or serv_s)

                for r in csv.DictReader((d / "benchmark-tasks.csv").open(encoding="utf-8")):
                    rtid = r.get("run_task_id") or ""
                    out_tok = int(float(r.get("output_tokens") or 0))
                    in_tok = int(float(r.get("input_tokens") or r.get("prompt_tokens") or 0))
                    tot_out_tok += out_tok

                    ar = arr_by_id.get(rtid, {})
                    if str(ar.get("is_scored", r.get("is_scored", "1"))) != "1":
                        continue

                    dur = float(r.get("wall_online_s") or r.get("e2e_online_s") or 0.0)
                    solo = float(ar.get("solo_agent_s") or r.get("solo_agent_s") or 1.0)
                    sl = dur / max(0.05, solo)
                    prio = ar.get("priority") or r.get("priority") or "normal"
                    tag = ar.get("scenario_tag") or r.get("scenario_tag") or ""

                    if prio == "urgent":
                        u_cls = classify_urg(tag)
                        dl_s = effective_eval_deadline(ar, u_cls, solo)
                        met = dur <= dl_s
                        urg_tot += 1
                        tier_tot[u_cls] += 1
                        if met:
                            urg_met += 1
                            tier_met[u_cls] += 1

                        # Verbatim JITServe §3 Goodput accounting:
                        # - Type 1 (C1): tokens delivered within TTFT_SLO + i * TBT_SLO (if turn trace exists) AND <= dl_s
                        # - Type 2/3 (C2/C3): total input + output tokens iff E2EL <= deadline_s
                        t_turns = gw_turns_by_task.get(rtid) or []
                        if u_cls == "C1" and t_turns:
                            ttft0 = t_turns[0][0]
                            ttft_c1_s_list.append(ttft0)
                            for tt_s, ee_s, ct in t_turns:
                                c1_stream_tok_tot += ct
                                ok_toks = compute_type1_streaming_goodput_tokens(tt_s, ee_s, ct)
                                c1_stream_tok_met += ok_toks
                                if met:
                                    on_time_jitserve_goodput_tok += ok_toks + (in_tok // max(1, len(t_turns)))
                        else:
                            if met:
                                on_time_jitserve_goodput_tok += (in_tok + out_tok) if in_tok > 0 else out_tok

                        slow["URG_ALL"].append(sl)
                        slow[u_cls].append(sl)
                    else:
                        slow["NORMAL"].append(sl)

                tok_s_list.append(tot_out_tok / max(1.0, serv_s))
                goodput_tok_s_list.append(on_time_jitserve_goodput_tok / max(1.0, scored_window_s))

                pres: list[float] = []
                es_p = d / "engine-samples.jsonl"
                if es_p.is_file():
                    for ln in es_p.read_text(errors="replace").splitlines():
                        if not ln.strip():
                            continue
                        o = json.loads(ln)
                        v = o.get("values") if isinstance(o.get("values"), dict) else o
                        if v and v.get("num_preemptions_total") is not None:
                            pres.append(float(v["num_preemptions_total"]))
                pre_list.append((pres[-1] - pres[0]) if pres else 0.0)

            rows_out.append(
                {
                    "scenario": s_code,
                    "tables": len(variants),
                    "policy": pol,
                    "urg_slo_attain_pct": round(100.0 * urg_met / max(1, urg_tot), 2),
                    "c1_stream_tok_slo_pct": round(100.0 * c1_stream_tok_met / max(1, c1_stream_tok_tot), 2) if c1_stream_tok_tot else None,
                    "c1_ttft_p99_s": round(pct(ttft_c1_s_list, 99), 2) if ttft_c1_s_list else None,
                    "urg_goodput_tok_s": round(statistics.mean(goodput_tok_s_list), 1),
                    "serv_mean_s": round(statistics.mean(serv_list), 2),
                    "out_tok_s": round(statistics.mean(tok_s_list), 2),
                    "preemptions": round(statistics.mean(pre_list), 1),
                    "urg_all_p50": round(pct(slow["URG_ALL"], 50), 2),
                    "urg_all_p99": round(pct(slow["URG_ALL"], 99), 2),
                    "c1_p99": round(pct(slow["C1"], 99), 2),
                    "c2_p99": round(pct(slow["C2"], 99), 2),
                    "c3_p99": round(pct(slow["C3"], 99), 2),
                    "normal_p50": round(pct(slow["NORMAL"], 50), 2),
                    "normal_p99": round(pct(slow["NORMAL"], 99), 2),
                    "urg_counts": f"{urg_met}/{urg_tot}",
                }
            )

    return {
        "generated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "policies": list(policies),
        "total_verified_runs": tot_runs,
        "rows": rows_out,
    }


def write_reports(res: dict[str, Any], rep_dir: Path, out_prefix: str = "JITSERVE_5SCEN_3TABLE") -> Path:
    rep_dir.mkdir(parents=True, exist_ok=True)
    active_pols: tuple[str, ...] = tuple(res.get("policies") or POLICIES)
    json_p = rep_dir / f"{out_prefix}_COMPARISON.json"
    csv_p = rep_dir / f"{out_prefix}_COMPARISON.csv"
    md_p = rep_dir / f"{out_prefix}_REPORT.md"

    json_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rows = res["rows"]
    if rows:
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    lines = [
        "# `Qwen3.6-35B-A3B + vLLM` 五大场景（`M0/M1/M3/M5/M6` × 前3表）纯正 `JITServePolicy` 五策略对比评测报告",
        "",
        f"> 生成时间 (UTC): `{res['generated_utc']}` | 验证通过总场次: **`{res['total_verified_runs']} / {res['total_verified_runs']}` (`100% audit_passed=True`)**  ",
        "> 严格控制变量: 后四种网关策略共享单一对称槽位容量 `batch_size = 16`（`0` VIP 预留槽），`JITServe` 采用 **Hold-Out 严格隔离 32 棵 CART 随机森林 `QRF` + `K-medoids` 模式图子截止期 + 原论文无魔改 `GMAX` 公式**",
        "",
        "## 一、 五大场景 × 五种调度策略完整配对汇总表（75 / 75 场）",
        "",
        "| 场景 | 表数 | 调度策略 | 紧急任务 SLO 达标率 | `C1` 流式 Token 达标率 (`2s+0.1s/tok`) | 有效紧急 Goodput (`tok/s`) | 场均总耗时 (`s`) | 总输出吞吐 (`tok/s`) | 场均抢占 | 全部紧急拖慢 P99 | `C1` 拖慢 P99 | `C2` 拖慢 P99 | `C3` 拖慢 P99 | 普通任务拖慢 P50 | 普通任务拖慢 P99 |",
        "|:---|:---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        pol_disp = f"**`{r['policy']}`**" if r["policy"] == "jitserve" else f"`{r['policy']}`"
        c1_str = f"{r['c1_stream_tok_slo_pct']:.1f}%" if r["c1_stream_tok_slo_pct"] is not None else "—"
        lines.append(
            f"| **`{r['scenario']}`** | `{r['tables']}` | {pol_disp} | `{r['urg_slo_attain_pct']:.1f}%` (`{r['urg_counts']}`) | `{c1_str}` | `{r['urg_goodput_tok_s']:.1f}` | `{r['serv_mean_s']:.2f}` | `{r['out_tok_s']:.2f}` | `{r['preemptions']:.1f}` | `{r['urg_all_p99']:.2f}x` | `{r['c1_p99']:.2f}x` | `{r['c2_p99']:.2f}x` | `{r['c3_p99']:.2f}x` | `{r['normal_p50']:.2f}x` | `{r['normal_p99']:.2f}x` |"
        )

    by_pol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_pol[r["policy"]].append(r)

    lines.extend(
        [
            "",
            "## 二、 跨五场景宏平均核心收益总览（剥离“网关限流效应”与“JITServe 算法净收益”）",
            "",
            "| 调度策略 | 网关槽位上限 | 五场景平均紧急 SLO 达标率 | 五场景平均 `C1` 流式 Token 达标率 | 五场景平均紧急 Goodput (`tok/s`) | 五场景平均紧急拖慢 P99 | 五场景平均总输出吞吐 (`tok/s`) | `M3` 场均 KV 抢占 |",
            "|:---|:---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pol in active_pols:
        pr = by_pol[pol]
        if not pr:
            continue
        cap_str = "无 (`48`)" if pol == "noop" else "`B = 16` (对称)"
        m3_pre = next((x["preemptions"] for x in pr if x["scenario"] == "M3"), 0.0)
        c1_vals = [x["c1_stream_tok_slo_pct"] for x in pr if x["c1_stream_tok_slo_pct"] is not None]
        c1_mean = f"{statistics.mean(c1_vals):.1f}%" if c1_vals else "—"
        lines.append(
            f"| **`{pol}`** | {cap_str} | `{statistics.mean(x['urg_slo_attain_pct'] for x in pr):.1f}%` | "
            f"`{c1_mean}` | "
            f"`{statistics.mean(x['urg_goodput_tok_s'] for x in pr):.1f}` | "
            f"`{statistics.mean(x['urg_all_p99'] for x in pr):.2f}x` | "
            f"`{statistics.mean(x['out_tok_s'] for x in pr):.2f}` | "
            f"`{m3_pre:.1f}` |"
        )

    pol_labels = [f'"{p}"' for p in active_pols if by_pol[p]]
    attain_means = [round(statistics.mean(x["urg_slo_attain_pct"] for x in by_pol[p]), 1) for p in active_pols if by_pol[p]]
    p99_means = [round(statistics.mean(x["urg_all_p99"] for x in by_pol[p]), 2) for p in active_pols if by_pol[p]]
    if len(attain_means) == len(active_pols):
        lines.extend(
            [
                "",
                "## 三、 五策略紧急任务 SLO 达标率与尾部拖慢可视化对比图",
                "",
                "```mermaid",
                "xychart-beta",
                '    title "5-Scenario Mean Urgent SLO Attainment Rate (%)"',
                f"    x-axis [{', '.join(pol_labels)}]",
                '    y-axis "SLO Attainment (%)" 0 --> 100',
                f"    bar [{', '.join(str(v) for v in attain_means)}]",
                "```",
                "",
                "```mermaid",
                "xychart-beta",
                '    title "5-Scenario Mean Urgent P99 Slowdown (Lower is Better)"',
                f"    x-axis [{', '.join(pol_labels)}]",
                f"    bar [{', '.join(str(v) for v in p99_means)}]",
                "```",
            ]
        )

    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cold-root", default="/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving")
    ap.add_argument(
        "--ablation-root",
        default="/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/replays/qwen3.6/ablations/jitserve_policy_v1",
    )
    ap.add_argument("--policies", default=None, help="Comma-separated list of policies to evaluate (default: all completed policies)")
    ap.add_argument("--out-prefix", default="JITSERVE_5SCEN_3TABLE", help="Output report filename prefix")
    args = ap.parse_args()
    ab_root = Path(args.ablation_root)
    if args.policies:
        pol_tuple = tuple(p.strip() for p in args.policies.split(",") if p.strip())
    else:
        avail: list[str] = ["noop"]
        for cand_p in ("fcfs_gated", "edf", "las", "jitserve", "jitserve_v2"):
            if any((ab_root / "vllm" / sc / "runs").glob(f"{cand_p}-live-vllm-*") for sc, _, _, _ in SCENARIO_SPECS):
                avail.append(cand_p)
        pol_tuple = tuple(avail)
    res = evaluate_all(Path(args.cold_root), ab_root, policies=pol_tuple)
    out_md = write_reports(res, ab_root / "reports", out_prefix=args.out_prefix)
    print(f"[OK] Generated {out_md} ({res['total_verified_runs']} runs verified)")


if __name__ == "__main__":
    main()
