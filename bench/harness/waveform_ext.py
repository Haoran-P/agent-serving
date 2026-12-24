"""Dual-priority, Middle-Layer Gateway & Causal Outcome waveform extension over `task-waveform`."""
from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

from bench.contracts import (
    FILE_ARRIVALS_CSV,
    FILE_ENGINE_SAMPLES_JSONL,
    FILE_GPU_SAMPLES_JSONL,
    FILE_METRICS_FINAL_PROM,
    FILE_METRICS_INITIAL_PROM,
    FILE_OBSERVATIONS_JSON,
    FILE_RUN_CONFIG_JSON,
    FILE_RUN_DEVICE_JSON,
    FILE_RUN_START_JSON,
    FILE_VLLM_WORKER_JSONL,
    WAVEFORM_LEGACY_DIR,
)
from bench.harness.engine_manager import values_from_metrics

SEC_NS = 1_000_000_000


def _ensure_legacy_waveform_imports() -> tuple[Any, Any, Any]:
    legacy_str = str(WAVEFORM_LEGACY_DIR)
    if legacy_str not in sys.path:
        sys.path.insert(0, legacy_str)
    import render_waveform  # type: ignore[import-not-found]
    import service_metrics  # type: ignore[import-not-found]
    import service_view  # type: ignore[import-not-found]

    return render_waveform, service_metrics, service_view


TRACK_SORT_ORDER: dict[str, int] = {
    "任务阶段": 10,
    "实验同步": 15,
    "模型请求": 20,
    "中间层网关": 30,
    "vLLM worker": 40,
    "工具": 50,
    "评分": 60,
    "投放": 70,
}


def _quantile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, math.ceil(len(s) * q) - 1))
    return float(s[idx])


def _merge_zones(
    flags: list[tuple[int, bool]],
    *,
    max_gap_ns: int,
    min_dur_ns: int,
) -> list[tuple[int, int]]:
    """Convert boolean `(at_rel_ns, active)` samples into merged `[start_ns, end_ns]` intervals."""
    raw_spans: list[tuple[int, int]] = []
    cur_start: int | None = None
    last_true: int | None = None
    for at_ns, active in flags:
        if active:
            if cur_start is None:
                cur_start = at_ns
            last_true = at_ns
        else:
            if cur_start is not None and last_true is not None:
                raw_spans.append((cur_start, last_true))
                cur_start = None
                last_true = None
    if cur_start is not None and last_true is not None:
        raw_spans.append((cur_start, last_true))

    merged: list[tuple[int, int]] = []
    for a, b in raw_spans:
        if merged and (a - merged[-1][1]) <= max_gap_ns:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if (b - a) >= min_dur_ns]


def _inject_causal_metrics_and_zones(
    trace: dict[str, Any],
    obs: dict[str, Any],
    root: Path,
    origin_ns: int,
) -> None:
    """Enrich `trace` with smooth causal outcome ('果') series and KV-pressure regime highlights."""
    if not trace.get("tasks"):
        return
    max_rel_ns = max(
        int(t["end"]) if t.get("end") is not None else int(t["start"])
        for t in trace["tasks"]
    )
    for m in trace.get("metrics", []):
        if m.get("samples"):
            max_rel_ns = max(max_rel_ns, int(m["samples"][-1]["at"]))
    if max_rel_ns <= 0:
        return

    duration_s = max_rel_ns / SEC_NS
    if duration_s >= 60.0:
        grid_step_ns = 2 * SEC_NS
        worker_win_ns = 12 * SEC_NS
        req_half_ns = 8 * SEC_NS
        task_half_ns = 25 * SEC_NS
    else:
        grid_step_ns = max(50_000_000, min(SEC_NS, max_rel_ns // 20))
        worker_win_ns = max(grid_step_ns * 2, min(4 * SEC_NS, max_rel_ns // 4))
        req_half_ns = max(grid_step_ns, worker_win_ns // 2)
        task_half_ns = max(req_half_ns * 2, worker_win_ns)

    grid_times: list[int] = list(range(grid_step_ns // 2, max_rel_ns, grid_step_ns))
    if not grid_times:
        grid_times = [max_rel_ns // 2]

    # 1. Enrich completed requests with calibrated Solo turn baseline (A800 + Qwen3.6-35B-A3B only)
    dev_meta_pre = trace.get("metadata") or {}
    cfg_doc_pre: dict[str, Any] = {}
    cfg_path_pre = root / FILE_RUN_CONFIG_JSON
    if cfg_path_pre.is_file():
        try:
            loaded_cfg = json.loads(cfg_path_pre.read_text(encoding="utf-8"))
            if isinstance(loaded_cfg, dict):
                cfg_doc_pre = loaded_cfg
        except Exception:
            cfg_doc_pre = {}
    model_id_str = str(
        dev_meta_pre.get("model")
        or dev_meta_pre.get("model_id")
        or cfg_doc_pre.get("model_id")
        or ""
    ).strip()
    is_qwen36_model = (
        "qwen3.6" in model_id_str.lower()
        or "qwen3_6" in model_id_str.lower()
        or (not model_id_str and str(dev_meta_pre.get("arch_family") or "") in ("", "qwen3_5_moe"))
    )
    turn_sd_baseline_note = (
        "Proxy calibrated on 1,338 Qwen3.6-35B-A3B A800 solo turns"
        if is_qwen36_model
        else f"Proxy unavailable: A800 solo-turn latency formula applies only to Qwen3.6-35B-A3B (model={model_id_str!r})"
    )

    reqs_by_task: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in obs.get("requests", []):
        reqs_by_task[(str(r["benchmark"]), str(r["task_id"]))].append(r)

    enriched_reqs: list[dict[str, float | None]] = []
    for rlist in reqs_by_task.values():
        rlist.sort(key=lambda x: int(x["start_ns"]))
        prev_ctx = 0
        for idx, r in enumerate(rlist):
            in_tok = r.get("input_tokens")
            out_tok = r.get("output_tokens")
            if r.get("status") != "completed" or not in_tok or not out_tok:
                continue
            a_rel = max(0, min(max_rel_ns, int(r["start_ns"]) - origin_ns))
            b_rel = max(a_rel, min(max_rel_ns, int(r["end_ns"]) - origin_ns))
            in_i = int(in_tok)
            out_i = int(out_tok)
            delta_in = in_i if idx == 0 else max(1, in_i - prev_ctx)
            cached_in = 0 if idx == 0 else max(0, min(in_i, prev_ctx))
            prev_ctx = in_i + out_i

            if is_qwen36_model:
                # Calibrated on 1,338 Qwen3.6-35B-A3B A800 Solo turns (p25=0.957x, p50=0.985x, p75=1.010x)
                solo_ms = 150.0 + delta_in * 0.068 + cached_in * 0.008 + max(0, out_i - 1) * 7.61
                dur_ms = max(0.1, (b_rel - a_rel) / 1e6)
                turn_sd: float | None = dur_ms / solo_ms
            else:
                turn_sd = None

            ft_ns = r.get("first_token_ns")
            ttft_raw = r.get("ttft_ms")
            if ft_ns is not None:
                ttft_s: float | None = max(0.0, (int(ft_ns) - int(r["start_ns"])) / 1e9)
            elif ttft_raw is not None and math.isfinite(float(ttft_raw)) and float(ttft_raw) >= 0:
                ttft_s = max(0.0, float(ttft_raw) / 1000.0)
            else:
                ttft_s = None

            itl_raw = r.get("mean_itl_ms")
            itl_ms = float(itl_raw) if (itl_raw is not None and math.isfinite(float(itl_raw)) and float(itl_raw) > 0) else None
            enriched_reqs.append(
                {
                    "a": float(a_rel),
                    "b": float(b_rel),
                    "mid": 0.5 * (a_rel + b_rel),
                    "sd": round(turn_sd, 4) if turn_sd is not None else None,
                    "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
                    "itl_ms": round(itl_ms, 3) if itl_ms is not None else None,
                }
            )

    # 2. Enrich passed tasks for localized Task Slowdown curve
    passed_tasks: list[dict[str, float]] = []
    for t in obs.get("tasks", []):
        if t.get("passed") and t.get("slowdown") is not None:
            sd_val = float(t["slowdown"])
            if not math.isfinite(sd_val):
                continue
            ta = max(0, min(max_rel_ns, int(t["start_ns"]) - origin_ns))
            tb = max(ta, min(max_rel_ns, int(t["end_ns"]) - origin_ns))
            passed_tasks.append(
                {
                    "a": float(ta),
                    "b": float(tb),
                    "mid": 0.5 * (ta + tb),
                    "solo_s": float(t.get("solo_agent_s") or 999.0),
                    "sd": sd_val,
                }
            )

    # 3. Read nanosecond worker steps for zero-aliasing decode, prefill & inter-step PDI metrics
    raw_worker_rows: list[tuple[int, int, int, int, int]] = []  # (b_abs, a_abs, p_sum, d_sum, n_dec)
    worker_path = root / FILE_VLLM_WORKER_JSONL
    if worker_path.is_file():
        with worker_path.open("r", encoding="utf-8", errors="replace") as wf:
            for line in wf:
                s = line.strip()
                if not s:
                    continue
                try:
                    st = json.loads(s)
                    b_abs = int(st["at_ns"])
                    a_abs = int(st.get("before_ns", b_abs))
                    t_by_r = st.get("tokens_by_request") or {}
                    p_by_r = st.get("prefill_by_request") or {}
                    p_sum = sum(int(v) for v in p_by_r.values())
                    t_sum = sum(int(v) for v in t_by_r.values())
                    d_sum = max(0, t_sum - p_sum)
                    n_dec = sum(1 for k, nv in t_by_r.items() if int(nv) - int(p_by_r.get(k, 0)) > 0)
                    raw_worker_rows.append((b_abs, a_abs, p_sum, d_sum, n_dec))
                except Exception:
                    continue
        raw_worker_rows.sort(key=lambda x: x[0])

    # (at_rel_ns, p_sum, d_sum, dt_ns, n_dec)
    worker_steps_compact: list[tuple[int, int, int, int, int]] = []
    prev_abs_at: int | None = None
    for b_abs, a_abs, p_sum, d_sum, n_dec in raw_worker_rows:
        dt_ns = (
            (b_abs - prev_abs_at)
            if (prev_abs_at is not None and 0 < (b_abs - prev_abs_at) <= SEC_NS)
            else max(1, b_abs - a_abs)
        )
        prev_abs_at = b_abs
        at_rel = b_abs - origin_ns
        if 0 <= at_rel <= max_rel_ns:
            worker_steps_compact.append((at_rel, p_sum, d_sum, dt_ns, n_dec))

    # 4. Inspect scenario config & engine KV / preemption metrics to select KV-Pressure vs PDI-Shock mode
    scen_cfg = ""
    cfg_path = root / FILE_RUN_CONFIG_JSON
    if cfg_path.is_file():
        try:
            scen_cfg = str(json.loads(cfg_path.read_text(encoding="utf-8")).get("scenario") or "").strip().upper()
        except Exception:
            scen_cfg = ""

    dev_meta = trace.get("metadata") or {}
    kv_cap_gib = dev_meta.get("kv_cache_gib")
    kv_cap_tok = dev_meta.get("kv_cache_tokens")
    kv_cap_mode = dev_meta.get("kv_cache_mode")
    kv_cap_desc_suffix = (
        f"（当前引擎 KV 池容量: {float(kv_cap_gib):.2f} GiB / {int(kv_cap_tok):,} tokens · {kv_cap_mode or 'auto'}）"
        if (kv_cap_gib is not None and kv_cap_tok is not None)
        else ""
    )
    existing_by_id: dict[str, dict[str, Any]] = {m["id"]: m for m in trace.get("metrics", [])}
    kv_metric = existing_by_id.get("kv_cache_usage_perc")
    preempt_metric = existing_by_id.get("num_preemptions_total")
    run_metric = existing_by_id.get("num_requests_running")

    kv_pts: list[tuple[int, float]] = [
        (int(p["at"]), float(p["value"]))
        for p in (kv_metric["samples"] if kv_metric else [])
        if p.get("value") is not None
    ]
    kv_max = max((v for _, v in kv_pts), default=0.0)
    dev_caps = dev_meta.get("capabilities") or {}
    dev_engine = str(dev_meta.get("engine") or "vllm")
    has_preemption_counter = bool(dev_caps.get("has_preemption_counter", dev_engine in ("vllm", "sglang")))
    preempt_delta: int | None = None
    has_valid_prom_scrape = False
    has_authoritative_init = False
    prom_deltas = dev_meta.get("engine_counter_deltas") or {}
    if prom_deltas:
        has_valid_prom_scrape = True
    if prom_deltas.get("num_preemptions_total") is not None:
        preempt_delta = int(round(float(prom_deltas["num_preemptions_total"])))
        has_authoritative_init = True
    elif (root / FILE_METRICS_INITIAL_PROM).is_file() and (root / FILE_METRICS_FINAL_PROM).is_file():
        try:
            init_m = values_from_metrics((root / FILE_METRICS_INITIAL_PROM).read_text(encoding="utf-8"), engine=dev_engine)
            final_m = values_from_metrics((root / FILE_METRICS_FINAL_PROM).read_text(encoding="utf-8"), engine=dev_engine)
            if init_m or final_m:
                has_valid_prom_scrape = True
            if "num_preemptions_total" in final_m:
                if "num_preemptions_total" in init_m:
                    has_authoritative_init = True
                val_p = int(round(final_m["num_preemptions_total"] - init_m.get("num_preemptions_total", 0.0)))
                preempt_delta = val_p if preempt_delta is None else max(preempt_delta, val_p)
        except Exception:
            pass
    has_engine_samples = any(
        p.get("value") is not None
        for m in (kv_metric, run_metric, preempt_metric)
        if m and m.get("samples")
        for p in m["samples"]
    )
    if preempt_metric and preempt_metric.get("samples"):
        p_pts = [(int(p["at"]), float(p["value"])) for p in preempt_metric["samples"] if p.get("value") is not None]
        if p_pts:
            has_valid_prom_scrape = True
            eng_first_ats = [
                int(p["at"])
                for m in (kv_metric, run_metric)
                if m and m.get("samples")
                for p in m["samples"][:1]
                if p.get("at") is not None
            ]
            # Lazy-init counters (e.g. SGLang num_retracted_requests_total) appear only after the first event.
            # Never overwrite a valid `final - init` delta when an authoritative initial snapshot was present.
            is_lazy_start = (not has_authoritative_init) and bool(eng_first_ats) and p_pts[0][0] > min(eng_first_ats)
            if is_lazy_start:
                val_p = int(round(p_pts[-1][1]))
                preempt_delta = val_p if preempt_delta is None else max(preempt_delta, val_p)
            elif len(p_pts) >= 2 and not has_authoritative_init:
                val_p = int(round(p_pts[-1][1] - p_pts[0][1]))
                preempt_delta = val_p if preempt_delta is None else max(preempt_delta, val_p)
    if preempt_delta is None and has_preemption_counter and (has_valid_prom_scrape or has_engine_samples):
        preempt_delta = 0
    preempt_short_label = f"{preempt_delta} 抢占" if preempt_delta is not None else "抢占 N/A(未采集)"
    preempt_count_label = f"抢占 {preempt_delta} 次" if preempt_delta is not None else "抢占 N/A(未采集)"

    # Running-concurrency lookup to distinguish active load vs empty-GPU tail drain
    run_pts: list[tuple[int, float]] = [
        (int(p["at"]), float(p["value"]))
        for p in (run_metric["samples"] if run_metric else [])
        if p.get("value") is not None
    ]

    def _running_at(t_ns: int) -> float:
        if not run_pts:
            return 0.0
        lo, hi = 0, len(run_pts) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if run_pts[mid][0] < t_ns:
                lo = mid + 1
            else:
                hi = mid
        return run_pts[lo][1]

    # 5. First pass over `grid_times` for worker-level sliding series (needed for PDI shock detection too)
    prefill_tps_samples: list[dict[str, Any]] = []
    prefill_duty_samples: list[dict[str, Any]] = []
    decode_tps_samples: list[dict[str, Any]] = []
    worker_itl_samples: list[dict[str, Any]] = []
    per_req_decode_tps_samples: list[dict[str, Any]] = []

    w_left = 0
    w_right = 0
    n_w = len(worker_steps_compact)
    w_pre_win = 0
    w_dec_win = 0
    w_tot_dt_ns = 0
    w_pre_dt_ns = 0
    w_ndec_dt_ns = 0

    for t_ns in grid_times:
        # Causal-leaning window [t - 0.75*W, t + 0.25*W] so transitions align tightly with onset
        wa = max(0, t_ns - (worker_win_ns * 3) // 4)
        wb = min(max_rel_ns, t_ns + worker_win_ns // 4)
        while w_right < n_w and worker_steps_compact[w_right][0] <= wb:
            _, ps, ds, dtn, nd = worker_steps_compact[w_right]
            w_pre_win += ps
            w_dec_win += ds
            w_tot_dt_ns += dtn
            if ps > 0:
                w_pre_dt_ns += dtn
            if nd > 0:
                w_ndec_dt_ns += nd * dtn
            w_right += 1
        while w_left < w_right and worker_steps_compact[w_left][0] < wa:
            _, ps, ds, dtn, nd = worker_steps_compact[w_left]
            w_pre_win -= ps
            w_dec_win -= ds
            w_tot_dt_ns -= dtn
            if ps > 0:
                w_pre_dt_ns -= dtn
            if nd > 0:
                w_ndec_dt_ns -= nd * dtn
            w_left += 1

        win_s = max(1e-6, (wb - wa) / SEC_NS)
        if n_w > 0:
            prefill_tps_samples.append({"at": t_ns, "value": round(w_pre_win / win_s, 2)})
            decode_tps_samples.append({"at": t_ns, "value": round(w_dec_win / win_s, 2)})
            duty_pct = (w_pre_dt_ns / w_tot_dt_ns * 100.0) if w_tot_dt_ns > 0 else 0.0
            prefill_duty_samples.append({"at": t_ns, "value": round(max(0.0, min(100.0, duty_pct)), 2)})
            if w_dec_win >= 5 and w_ndec_dt_ns > 0:
                w_itl_ms = (w_ndec_dt_ns / 1e6) / w_dec_win
                worker_itl_samples.append({"at": t_ns, "value": round(w_itl_ms, 2)})
                per_req_decode_tps_samples.append({"at": t_ns, "value": round(1000.0 / w_itl_ms, 2)})
            else:
                worker_itl_samples.append({"at": t_ns, "value": None})
                per_req_decode_tps_samples.append({"at": t_ns, "value": None})
        else:
            prefill_tps_samples.append({"at": t_ns, "value": None})
            decode_tps_samples.append({"at": t_ns, "value": None})
            prefill_duty_samples.append({"at": t_ns, "value": None})
            worker_itl_samples.append({"at": t_ns, "value": None})
            per_req_decode_tps_samples.append({"at": t_ns, "value": None})

    duty_peak = max((float(s["value"]) for s in prefill_duty_samples if s["value"] is not None), default=0.0)
    is_pdi_mode = (scen_cfg == "M1") or (
        scen_cfg not in ("M3", "SMOKE4", "SMOKE5")
        and kv_max < 58.0
        and preempt_delta in (None, 0)
        and duration_s >= 30.0
        and duty_peak >= 42.0
    )

    causal_zones: list[dict[str, Any]] = []
    if is_pdi_mode and duration_s >= 30.0 and n_w > 0:
        # Detect Prefill-Decode Interference (PDI) shock waves under low/un-saturated KV
        shock_arr_ns: int | None = None
        arr_path = root / FILE_ARRIVALS_CSV
        if arr_path.is_file():
            try:
                with arr_path.open("r", encoding="utf-8-sig", newline="") as af:
                    shock_offs = [
                        float(row["offset_s"])
                        for row in csv.DictReader(af)
                        if "prefill_shock" in str(row.get("scenario_tag") or "")
                    ]
                if shock_offs:
                    shock_arr_ns = int(round(min(shock_offs) * SEC_NS))
            except Exception:
                shock_arr_ns = None

        duty_pts = [(int(s["at"]), float(s["value"])) for s in prefill_duty_samples if s["value"] is not None]
        pdi_spans = _merge_zones(
            [(at, v >= 48.0) for at, v in duty_pts],
            max_gap_ns=14 * SEC_NS,
            min_dur_ns=15 * SEC_NS,
        )
        if not pdi_spans and duty_peak >= 35.0:
            fb_thresh = max(35.0, duty_peak * 0.80)
            pdi_spans = _merge_zones(
                [(at, v >= fb_thresh) for at, v in duty_pts],
                max_gap_ns=14 * SEC_NS,
                min_dur_ns=12 * SEC_NS,
            )

        ranked_spans: list[tuple[int, float, int, int, float]] = []
        for a_ns, b_ns in pdi_spans:
            snap_a = a_ns
            has_shock_tag = 0
            if shock_arr_ns is not None and (shock_arr_ns - 5 * SEC_NS) <= a_ns <= (shock_arr_ns + 15 * SEC_NS):
                snap_a = shock_arr_ns
                has_shock_tag = 1
            z_duty_pk = max((v for at, v in duty_pts if snap_a <= at <= b_ns), default=duty_peak)
            z_pref_sum = sum(
                float(s["value"])
                for s in prefill_tps_samples
                if s["value"] is not None and snap_a <= int(s["at"]) <= b_ns
            )
            ranked_spans.append((has_shock_tag, z_pref_sum, snap_a, b_ns, z_duty_pk))

        ranked_spans.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, _, a_ns, b_ns, z_duty_pk in ranked_spans[:1]:
            causal_zones.append(
                {
                    "start_ns": a_ns,
                    "end_ns": b_ns,
                    "kind": "prefill_shock",
                    "onset_label": f"⚡ 大 Prefill 涌入起点 {a_ns / SEC_NS:.1f}s",
                    "zone_label": (
                        f"大 Prefill 冲击洪峰 ({a_ns / SEC_NS:.0f}s–{b_ns / SEC_NS:.0f}s · "
                        f"Prefill 占时峰值 {z_duty_pk:.0f}% · KV 峰值仅 {kv_max:.1f}% / {preempt_short_label})"
                    ),
                }
            )
    elif kv_pts and duration_s >= 30.0:
        if kv_max >= 90.0:
            # Hard KV saturation zone (KV >= 92%, bridging brief dips <= 15s)
            hard_spans = _merge_zones(
                [(at, v >= 92.0) for at, v in kv_pts],
                max_gap_ns=15 * SEC_NS,
                min_dur_ns=10 * SEC_NS,
            )
            for a_ns, b_ns in hard_spans:
                causal_zones.append(
                    {
                        "start_ns": a_ns,
                        "end_ns": b_ns,
                        "kind": "hard_kv",
                        "onset_label": f"⚡ KV 爆满起点 {a_ns / SEC_NS:.1f}s",
                        "zone_label": f"KV 饱和震荡区 ({a_ns / SEC_NS:.0f}s–{b_ns / SEC_NS:.0f}s · 峰值 {kv_max:.1f}% · {preempt_count_label})",
                    }
                )
        elif kv_max >= 58.0:
            # Soft LRU prefix eviction hump when active batch doesn't hit 90%
            soft_thresh = max(55.0, kv_max * 0.85)
            soft_spans = _merge_zones(
                [(at, v >= soft_thresh) for at, v in kv_pts],
                max_gap_ns=20 * SEC_NS,
                min_dur_ns=15 * SEC_NS,
            )
            for a_ns, b_ns in soft_spans:
                causal_zones.append(
                    {
                        "start_ns": a_ns,
                        "end_ns": b_ns,
                        "kind": "soft_kv",
                        "onset_label": f"⚠️ KV 高水位起点 {a_ns / SEC_NS:.1f}s",
                        "zone_label": f"KV 高水位软驱逐窗 ({a_ns / SEC_NS:.0f}s–{b_ns / SEC_NS:.0f}s · 峰值 {kv_max:.1f}% · 0 抢占对照)",
                    }
                )

    # Determine healthy reference window [ref_a, ref_b] prior to causal shock/saturation
    first_zone_start = causal_zones[0]["start_ns"] if causal_zones else None
    if is_pdi_mode:
        if first_zone_start is not None and first_zone_start > 75 * SEC_NS:
            ref_a = max(60 * SEC_NS, first_zone_start - 56 * SEC_NS)
            ref_b = max(ref_a + 15 * SEC_NS, first_zone_start - 4 * SEC_NS)
        else:
            ref_a = int(0.28 * max_rel_ns)
            ref_b = int(0.42 * max_rel_ns)
    else:
        if first_zone_start is not None and first_zone_start > 60 * SEC_NS:
            ref_a = max(30 * SEC_NS, first_zone_start - 210 * SEC_NS)
            ref_b = max(ref_a + 20 * SEC_NS, first_zone_start - 20 * SEC_NS)
        else:
            ref_a = int(0.10 * max_rel_ns)
            ref_b = int(0.45 * max_rel_ns)

    # 6. Build request & task outcome series over `grid_times`
    turn_sd_samples: list[dict[str, Any]] = []
    task_sd_samples: list[dict[str, Any]] = []
    req_itl_samples: list[dict[str, Any]] = []
    ttft_samples: list[dict[str, Any]] = []
    active_load_flags: list[bool] = []
    min_active_running = 4.0 if is_pdi_mode else 8.0
    pdi_task_half_ns = min(14 * SEC_NS, task_half_ns)

    for t_ns in grid_times:
        active_load_flags.append(_running_at(t_ns) >= min_active_running)

        # Active requests overlapping [t - req_half_ns, t + req_half_ns // 2]
        ra = float(max(0, t_ns - req_half_ns))
        rb = float(min(max_rel_ns, t_ns + req_half_ns // 2))
        act_reqs = [r for r in enriched_reqs if float(r["a"] or 0) <= rb and float(r["b"] or 0) >= ra]
        mid_reqs = [r for r in enriched_reqs if ra - req_half_ns * 0.5 <= float(r["mid"] or 0) <= rb + req_half_ns * 0.5]

        sd_vals = [float(r["sd"]) for r in act_reqs if r["sd"] is not None]
        ttft_vals = [float(r["ttft_s"]) for r in act_reqs if r["ttft_s"] is not None]
        itl_pool = mid_reqs if len(mid_reqs) >= 3 else act_reqs
        itl_vals = [float(r["itl_ms"]) for r in itl_pool if r["itl_ms"] is not None]

        turn_sd_p50 = _quantile(sd_vals, 0.50)
        ttft_p90 = _quantile(ttft_vals, 0.90)
        itl_p50 = _quantile(itl_vals, 0.50)

        turn_sd_samples.append({"at": t_ns, "value": round(turn_sd_p50, 3) if turn_sd_p50 is not None else None})
        ttft_samples.append({"at": t_ns, "value": round(ttft_p90, 3) if ttft_p90 is not None else None})
        req_itl_samples.append({"at": t_ns, "value": round(itl_p50, 2) if itl_p50 is not None else None})

        if is_pdi_mode:
            # Symmetric localized midpoint window so fast M1 tasks align with zero phase lag
            tlo = float(max(0, t_ns - pdi_task_half_ns))
            thi = float(min(max_rel_ns, t_ns + pdi_task_half_ns))
            centered_tasks = [
                x["sd"] for x in passed_tasks if x["solo_s"] <= 25.0 and tlo <= x["mid"] <= thi
            ]
            if len(centered_tasks) < 2:
                centered_tasks = [
                    x["sd"] for x in passed_tasks if x["solo_s"] <= 25.0 and x["a"] <= thi and x["b"] >= tlo
                ]
            if not centered_tasks:
                centered_tasks = [x["sd"] for x in passed_tasks if x["a"] <= thi and x["b"] >= tlo]
        else:
            # Window-centered passed tasks (avoids tail distortion from 800s-long tasks finishing at the end)
            ta_lo = float(max(0, t_ns - task_half_ns * 2))
            ta_hi = float(min(max_rel_ns, t_ns + task_half_ns))
            centered_tasks = [
                x["sd"] for x in passed_tasks if ta_lo <= x["mid"] <= ta_hi
            ]
            if not centered_tasks:
                centered_tasks = [
                    x["sd"]
                    for x in passed_tasks
                    if x["solo_s"] <= 45.0 and x["a"] <= ta_hi and x["b"] >= ta_lo
                ]
        task_sd_p50 = _quantile(centered_tasks, 0.50)
        task_sd_samples.append({"at": t_ns, "value": round(task_sd_p50, 3) if task_sd_p50 is not None else None})

    itl_samples = (
        worker_itl_samples
        if (is_pdi_mode and any(s["value"] is not None for s in worker_itl_samples))
        else req_itl_samples
    )

    def _baseline_median(samples: list[dict[str, Any]], require_active: bool = False) -> float | None:
        ref_vals = [
            float(s["value"])
            for idx, s in enumerate(samples)
            if s["value"] is not None
            and ref_a <= int(s["at"]) <= ref_b
            and (not require_active or (idx < len(active_load_flags) and active_load_flags[idx]))
        ]
        if not ref_vals:
            ref_vals = [float(s["value"]) for s in samples if s["value"] is not None]
        return round(_quantile(ref_vals, 0.50) or 0.0, 3) if ref_vals else None

    def _robust_ymax(samples: list[dict[str, Any]], *, active_only: bool = False) -> float | None:
        vals = [
            float(s["value"])
            for idx, s in enumerate(samples)
            if s["value"] is not None
            and (not active_only or (idx < len(active_load_flags) and active_load_flags[idx]))
        ]
        if not vals:
            vals = [float(s["value"]) for s in samples if s["value"] is not None]
        if not vals:
            return None
        p98 = _quantile(vals, 0.98) or max(vals)
        mx = max(vals)
        # Prevent a single extreme glitch or empty-GPU drain spike from squashing active serving dynamics
        cap = mx if mx <= p98 * 1.35 else p98 * 1.18
        return round(max(1e-3, cap * 1.08), 3)

    def _zone_Callout(
        samples: list[dict[str, Any]],
        baseline: float | None,
        mode: str,
        unit_str: str,
    ) -> dict[str, Any] | None:
        if not causal_zones or baseline is None or baseline <= 0:
            return None
        z0 = causal_zones[0]
        za, zb = int(z0["start_ns"]), int(z0["end_ns"])
        in_zone = [
            (idx, int(s["at"]), float(s["value"]))
            for idx, s in enumerate(samples)
            if s["value"] is not None
            and za <= int(s["at"]) <= zb
            and (mode != "down" or (idx < len(active_load_flags) and active_load_flags[idx]))
        ]
        if not in_zone:
            return None
        if mode == "up":
            _, peak_at, peak_v = max(in_zone, key=lambda x: x[2])
            mult = peak_v / baseline
            if mult < 1.25:
                return None
            if peak_v >= 200.0 and baseline >= 100.0:
                txt_up = f"峰值 {peak_v:.0f}{unit_str} (基线 {baseline:.0f}{unit_str} 的 {mult:.1f}×)"
            else:
                txt_up = f"峰值 {peak_v:.1f}{unit_str} (基线 {baseline:.1f}{unit_str} 的 {mult:.1f}×)"
            return {
                "at": peak_at,
                "value": peak_v,
                "text": txt_up,
            }
        else:
            _, min_at, min_v = min(in_zone, key=lambda x: x[2])
            drop_pct = (1.0 - min_v / baseline) * 100.0
            if drop_pct < 15.0:
                return None
            if min_v < 60.0 and baseline < 100.0:
                txt = f"谷底 {min_v:.1f} {unit_str.strip()} (较基线 {baseline:.1f} 骤降 -{drop_pct:.0f}%)"
            else:
                txt = f"谷底 {min_v:.0f} {unit_str} (较基线 {baseline:.0f} 骤降 -{drop_pct:.0f}%)"
            return {
                "at": min_at,
                "value": min_v,
                "text": txt,
            }

    b_pref = _baseline_median(prefill_tps_samples)
    b_duty = _baseline_median(prefill_duty_samples)
    b_tsd = _baseline_median(turn_sd_samples)
    b_task = _baseline_median(task_sd_samples)
    b_itl = _baseline_median(itl_samples)
    b_ttft = _baseline_median(ttft_samples)
    b_dec = _baseline_median(decode_tps_samples, require_active=True)
    b_per_req = _baseline_median(per_req_decode_tps_samples, require_active=True)

    if is_pdi_mode:
        new_causal_series = [
            {
                "id": "causal_recompute_prefill_tps",
                "label": "【因 ↑】新算 Prefill 涌入吞吐",
                "unit": "token/s",
                "interval_ns": grid_step_ns,
                "source": "vLLM GPU worker (12s 滑窗 · 剔除缓存命中)",
                "description": "扣除 Prefix Cache 命中后真正上 GPU 执行计算的 Prefill 吞吐速率；大批长上下文请求涌入瞬间显著飙升。",
                "samples": prefill_tps_samples,
            },
            {
                "id": "causal_prefill_duty_pct",
                "label": "【因 ↑】Prefill 抢占 GPU 占时比",
                "unit": "%",
                "interval_ns": grid_step_ns,
                "source": "vLLM GPU worker 步耗分解 (12s 滑窗)",
                "description": "含 Prefill 块的调度步占 GPU 总执行时间的百分比；超过 50% 时并行 Decode 被迫频繁停顿等待。",
                "samples": prefill_duty_samples,
            },
            {
                "id": "causal_task_slowdown_p50",
                "label": "【果 ↑】窗口任务 Slowdown",
                "unit": "×",
                "interval_ns": grid_step_ns,
                "source": "任务端到端 T_load / T_solo (P50)",
                "description": "执行重心落在该时间窗内的通过任务 Slowdown (T_load / T_solo) 中位数；大 Prefill 涌入期间集体冲破 SLO(3×)。",
                "samples": task_sd_samples,
            },
            {
                "id": "causal_turn_slowdown_p50",
                "label": "【果 ↑】实时请求 Slowdown",
                "unit": "×",
                "interval_ns": grid_step_ns,
                "source": "Agent 请求相对真机 Solo 基线 (P50)",
                "description": "窗口内在途请求的实际耗时除以同输入/输出规模 Solo 基线耗时的中位数，毫秒级响应 Prefill 混批干扰。",
                "samples": turn_sd_samples,
            },
            {
                "id": "causal_decode_itl_p50",
                "label": "【果 ↑】并行解码步间延迟 ITL",
                "unit": "ms/tok",
                "interval_ns": grid_step_ns,
                "source": "vLLM GPU worker 真实步间间隔",
                "description": "在途并行 Decode 序列每吐出 1 个 token 经历的真实步间耗时（Solo 基线约 7.2 ms/tok）；混入大 Prefill 块时成倍拉长。",
                "samples": itl_samples,
            },
            {
                "id": "causal_per_req_decode_tps",
                "label": "【果 ↓】单请求有效生成速度",
                "unit": "tok/s",
                "interval_ns": grid_step_ns,
                "source": "vLLM GPU worker 单序列等效速率",
                "description": "单个在途 Decode 请求每秒实际生成的输出 token 数（剥离多请求堆叠对系统总吞吐的掩盖）；大 Prefill 涌入时断崖下跌。",
                "samples": per_req_decode_tps_samples,
            },
            {
                "id": "causal_client_ttft_p90",
                "label": "【果 ↑】首 Token 延迟 TTFT",
                "unit": "s",
                "interval_ns": grid_step_ns,
                "source": "客户端请求发送至首 token (P90)",
                "description": "窗口内在途请求的首 token 响应延迟 P90（秒）。",
                "samples": ttft_samples,
            },
            {
                "id": "causal_decode_tps",
                "label": "系统总解码吞吐 (含并发堆叠)",
                "unit": "token/s",
                "interval_ns": grid_step_ns,
                "source": "vLLM GPU worker (12s 滑窗)",
                "description": "全卡所有并发请求合计每秒输出 token 数。",
                "samples": decode_tps_samples,
            },
        ]

        orig_metrics = list(trace.get("metrics", []))
        reordered = list(new_causal_series[:6])
        if kv_metric is not None:
            kv_copy = dict(kv_metric, label="【对照】KV 池使用率 (未饱和 0 抢占)", description=(kv_metric.get("description") or "引擎定时采样。") + kv_cap_desc_suffix)
            reordered.append(kv_copy)
        reordered.extend(new_causal_series[6:])
        for m in orig_metrics:
            if m["id"] != "kv_cache_usage_perc":
                reordered.append(m)
        trace["metrics"] = reordered

        core_ids = [
            "causal_recompute_prefill_tps",
            "causal_prefill_duty_pct",
            "causal_task_slowdown_p50",
            "causal_turn_slowdown_p50",
            "causal_decode_itl_p50",
            "causal_per_req_decode_tps",
            "kv_cache_usage_perc",
        ]
        styles = {
            "causal_recompute_prefill_tps": {
                "core": True,
                "role": "cause_up",
                "color": "#f59e0b",
                "baseline": b_pref,
                "baseline_label": f"冲击前基线 {b_pref:.0f}" if b_pref else None,
                "y_max": _robust_ymax(prefill_tps_samples),
                "callout": _zone_Callout(prefill_tps_samples, b_pref, "up", " tok/s"),
            },
            "causal_prefill_duty_pct": {
                "core": True,
                "role": "cause_up",
                "color": "#f97316",
                "baseline": b_duty,
                "baseline_label": f"冲击前基线 {b_duty:.0f}%" if b_duty else None,
                "y_max": max(75.0, _robust_ymax(prefill_duty_samples) or 75.0),
                "callout": _zone_Callout(prefill_duty_samples, b_duty, "up", "%"),
            },
            "causal_task_slowdown_p50": {
                "core": True,
                "role": "effect_up",
                "color": "#fb8500",
                "baseline": b_task,
                "baseline_label": f"冲击前基线 {b_task:.1f}× (SLO≤3×)" if b_task else None,
                "y_max": _robust_ymax(task_sd_samples),
                "callout": _zone_Callout(task_sd_samples, b_task, "up", "×"),
            },
            "causal_turn_slowdown_p50": {
                "core": True,
                "role": "effect_up",
                "color": "#ff4d6d",
                "baseline": b_tsd,
                "baseline_label": f"冲击前基线 {b_tsd:.1f}×" if b_tsd else None,
                "y_max": _robust_ymax(turn_sd_samples),
                "callout": _zone_Callout(turn_sd_samples, b_tsd, "up", "×"),
            },
            "causal_decode_itl_p50": {
                "core": True,
                "role": "effect_up",
                "color": "#c084fc",
                "baseline": b_itl,
                "baseline_label": f"冲击前基线 {b_itl:.0f} ms" if b_itl else None,
                "y_max": _robust_ymax(itl_samples),
                "callout": _zone_Callout(itl_samples, b_itl, "up", " ms"),
            },
            "causal_per_req_decode_tps": {
                "core": True,
                "role": "effect_down",
                "color": "#2dd4bf",
                "baseline": b_per_req,
                "baseline_label": f"冲击前基线 {b_per_req:.1f} tok/s" if b_per_req else None,
                "y_max": _robust_ymax(per_req_decode_tps_samples, active_only=True),
                "active_flags": active_load_flags,
                "callout": _zone_Callout(per_req_decode_tps_samples, b_per_req, "down", "tok/s"),
            },
            "kv_cache_usage_perc": {
                "core": True,
                "role": "control_kv",
                "color": "#38bdf8",
                "threshold": 95.0,
                "baseline_label": f"饱和红线 95% (峰值仅 {kv_max:.1f}% · {preempt_short_label})",
                "y_max": 100.0,
            },
            "causal_client_ttft_p90": {
                "core": False,
                "role": "effect_up",
                "color": "#38bdf8",
                "baseline": b_ttft,
                "baseline_label": f"冲击前基线 {b_ttft:.2f}s" if b_ttft else None,
                "y_max": _robust_ymax(ttft_samples),
                "callout": _zone_Callout(ttft_samples, b_ttft, "up", "s"),
            },
            "causal_decode_tps": {
                "core": False,
                "role": "effect_down",
                "color": "#2dd4bf",
                "baseline": b_dec,
                "baseline_label": f"冲击前基线 {b_dec:.0f} tok/s" if b_dec else None,
                "y_max": _robust_ymax(decode_tps_samples),
                "active_flags": active_load_flags,
            },
        }
    else:
        new_causal_series = [
            {
                "id": "causal_recompute_prefill_tps",
                "label": "【因】Prefill 实际计算吞吐",
                "unit": "token/s",
                "interval_ns": grid_step_ns,
                "source": "vLLM GPU worker (12s 滑窗)",
                "description": "由 gpu-worker-steps.jsonl 精确统计的实际 prefill 计算速率；KV 驱逐或抢占发生时因历史重算而激增。",
                "samples": prefill_tps_samples,
            },
            {
                "id": "causal_turn_slowdown_p50",
                "label": "【果 ↑】实时请求 Slowdown",
                "unit": "×",
                "interval_ns": grid_step_ns,
                "source": "Agent 请求相对真机 Solo 基线 (P50)",
                "description": "窗口内在途请求的实际耗时除以同输入/输出规模 Solo 基线耗时的中位数，实时反映 KV 爆满瞬间的请求慢化跃升。",
                "samples": turn_sd_samples,
            },
            {
                "id": "causal_task_slowdown_p50",
                "label": "【果 ↑】窗口任务 Slowdown",
                "unit": "×",
                "interval_ns": grid_step_ns,
                "source": "任务端到端 T_load / T_solo (P50)",
                "description": "执行重心落在该时间窗内的通过任务 Slowdown (T_load / T_solo) 中位数，与评测报告 SLO 指标严格同口径。",
                "samples": task_sd_samples,
            },
            {
                "id": "causal_decode_itl_p50",
                "label": "【果 ↑】单步解码延迟 ITL",
                "unit": "ms/tok",
                "interval_ns": grid_step_ns,
                "source": "vLLM 流式输出间隔 (P50)",
                "description": "每生成一个输出 token 的平均间隔中位数（Solo 基线约 7.6 ms/tok）；KV 重算挤占批次时显著拉高。",
                "samples": itl_samples,
            },
            {
                "id": "causal_client_ttft_p90",
                "label": "【果 ↑】首 Token 延迟 TTFT",
                "unit": "s",
                "interval_ns": grid_step_ns,
                "source": "客户端请求发送至首 token (P90)",
                "description": "窗口内在途请求的首 token 响应延迟 P90（秒）；KV 满引发门外等待与长上下文重算时急剧飙升。",
                "samples": ttft_samples,
            },
            {
                "id": "causal_decode_tps",
                "label": "【果 ↓】系统有效解码吞吐",
                "unit": "token/s",
                "interval_ns": grid_step_ns,
                "source": "vLLM GPU worker (12s 无混叠滑窗)",
                "description": "直接由 worker 每步实际输出位置精确聚合的解码吞吐（消除 Prometheus 抓取分桶混叠伪影）；KV 爆满重算时出现显著深坑。",
                "samples": decode_tps_samples,
            },
        ]

        # Reorder `trace["metrics"]` so `kv_cache_usage_perc` + causal series sit at the very top!
        orig_metrics = list(trace.get("metrics", []))
        reordered = []
        if kv_metric is not None:
            kv_copy = dict(kv_metric, label="【因】KV 池使用率", description=(kv_metric.get("description") or "引擎定时采样。") + kv_cap_desc_suffix)
            reordered.append(kv_copy)
        reordered.extend(new_causal_series)
        for m in orig_metrics:
            if m["id"] != "kv_cache_usage_perc":
                reordered.append(m)
        trace["metrics"] = reordered

        core_ids = [
            "kv_cache_usage_perc",
            "causal_recompute_prefill_tps",
            "causal_turn_slowdown_p50",
            "causal_task_slowdown_p50",
            "causal_decode_itl_p50",
            "causal_client_ttft_p90",
            "causal_decode_tps",
        ]
        styles = {
            "kv_cache_usage_perc": {
                "core": True,
                "role": "cause_kv",
                "color": "#f97316",
                "threshold": 95.0,
                "baseline_label": "饱和线 95%",
                "y_max": 100.0,
            },
            "causal_recompute_prefill_tps": {
                "core": True,
                "role": "cause_up",
                "color": "#f59e0b",
                "baseline": b_pref,
                "baseline_label": f"饱和前基线 {b_pref:.0f}" if b_pref else None,
                "y_max": _robust_ymax(prefill_tps_samples),
                "callout": _zone_Callout(prefill_tps_samples, b_pref, "up", " tok/s"),
            },
            "causal_turn_slowdown_p50": {
                "core": True,
                "role": "effect_up",
                "color": "#ff4d6d",
                "baseline": b_tsd,
                "baseline_label": f"健康基线 {b_tsd:.1f}×" if b_tsd else None,
                "y_max": _robust_ymax(turn_sd_samples),
                "callout": _zone_Callout(turn_sd_samples, b_tsd, "up", "×"),
            },
            "causal_task_slowdown_p50": {
                "core": True,
                "role": "effect_up",
                "color": "#fb8500",
                "baseline": b_task,
                "baseline_label": f"健康基线 {b_task:.1f}×" if b_task else None,
                "y_max": _robust_ymax(task_sd_samples),
                "callout": _zone_Callout(task_sd_samples, b_task, "up", "×"),
            },
            "causal_decode_itl_p50": {
                "core": True,
                "role": "effect_up",
                "color": "#c084fc",
                "baseline": b_itl,
                "baseline_label": f"健康基线 {b_itl:.0f} ms" if b_itl else None,
                "y_max": _robust_ymax(itl_samples),
                "callout": _zone_Callout(itl_samples, b_itl, "up", " ms"),
            },
            "causal_client_ttft_p90": {
                "core": True,
                "role": "effect_up",
                "color": "#38bdf8",
                "baseline": b_ttft,
                "baseline_label": f"健康基线 {b_ttft:.2f}s" if b_ttft else None,
                "y_max": _robust_ymax(ttft_samples),
                "callout": _zone_Callout(ttft_samples, b_ttft, "up", "s"),
            },
            "causal_decode_tps": {
                "core": True,
                "role": "effect_down",
                "color": "#2dd4bf",
                "baseline": b_dec,
                "baseline_label": f"健康基线 {b_dec:.0f} tok/s" if b_dec else None,
                "y_max": _robust_ymax(decode_tps_samples),
                "active_flags": active_load_flags,
                "callout": _zone_Callout(decode_tps_samples, b_dec, "down", "tok/s"),
            },
        }

    trace.setdefault("metadata", {})["causal_view"] = {
        "mode": "pdi_shock" if is_pdi_mode else "kv_pressure",
        "default_visible_ids": core_ids,
        "zones": causal_zones,
        "styles": styles,
        "kv_max_pct": round(kv_max, 2),
        "preemptions_total": preempt_delta,
        "kv_cache_gib": kv_cap_gib,
        "kv_cache_tokens": kv_cap_tok,
        "kv_cache_mode": kv_cap_mode,
        "turn_slowdown_baseline_applied": is_qwen36_model,
        "turn_slowdown_baseline_model": model_id_str or "unknown",
        "turn_slowdown_baseline_note": turn_sd_baseline_note,
    }


def build_priority_viewer_template() -> str:
    """Extend `service_view.template()` in memory with dual-priority, gateway & causal visuals."""
    _, _, service_view = _ensure_legacy_waveform_imports()
    html: str = service_view.template()

    priority_css = """.prio-pill{display:inline-block;padding:1px 7px;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:.03em}
.prio-urgent{background:#ff6b4a2b;color:#ff8b70;border:1px solid #ff6b4a99}
.prio-normal{background:#243842;color:#9fc0c6;border:1px solid #3c5864}
.slo-pass{color:#79e0c4;font-weight:600}
.slo-fail{color:#ff7b61;font-weight:600}
.causal-bar{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-left:auto}
.causal-btn{font-size:12px;padding:3px 10px;min-height:26px;border-radius:999px;background:#1c2d35;border:1px solid #3d5864;color:#d6ece9}
.causal-btn.active{background:#234942;border-color:#5cd6b8;color:#ffffff;font-weight:600}
.causal-zone-badge{font-size:11.5px;padding:2px 9px;border-radius:999px;font-weight:600}
.causal-zone-hard{background:#ff4d6d29;color:#ff9ebb;border:1px solid #ff4d6d88}
.causal-zone-pdi{background:#ff6b4a2b;color:#ffb4a2;border:1px solid #ff6b4aa8}
.causal-zone-soft{background:#f59e0b26;color:#fcd34d;border:1px solid #f59e0b88}"""

    old_gutter_and_env = """    if (selected && selected.task===t) {c.fillStyle='#79dfc3'; c.fillRect(0,top+4,3,rowHeight-8);}
    c.font='600 13px'+ui; c.fillStyle='#eef5f4'; c.fillText(truncate(c,t.label,g.gutter-23),12,top+rowHeight*.46);
    c.font='11px'+mono; c.fillStyle='#a7bdc0'; c.fillText(truncate(c,t.id,g.gutter-23),12,top+rowHeight*.46+15);
    c.save(); c.beginPath(); c.rect(g.gutter,top,g.plotWidth+1,rowHeight); c.clip();
    const env=t.envelope;
    function addShape(e,x1,x2,y1,y2) {box.shapes.push({e,x1,x2,y1,y2});}
    const observedUntil=env.end ?? model.duration;
    if (env.start<=left+width && observedUntil>=left) {
      const a=clamp(toX(env.start),g.gutter,g.right), b=clamp(toX(observedUntil),g.gutter,g.right);
      const y=top+6,h=rowHeight-12;
      c.fillStyle='#94d9cc13'; c.fillRect(a,y,Math.max(1,b-a),h);
      c.strokeStyle=selected===env?'#ffffff':'#6f9991'; c.lineWidth=1;
      if(env.end===null) c.setLineDash([4,4]);
      c.beginPath(); c.moveTo(a,y+.5); c.lineTo(b,y+.5); c.moveTo(a,y+h-.5); c.lineTo(b,y+h-.5); c.stroke();
      c.setLineDash([]);
      for(const n of [env.start,env.end]) if(n!==null&&n>=left&&n<=left+width) {
        const x=clamp(toX(n),g.gutter,g.right-1); c.fillStyle='#88c4b6'; c.fillRect(x,y,1,h);
      }
      addShape(env,a,b,y,y+h);
    }"""

    new_gutter_and_env = """    const isUrgent=Boolean(t.metadata && t.metadata.priority==='urgent');
    const sdVal=(t.metadata && t.metadata.slowdown!=null)?Number(t.metadata.slowdown):null;
    const severeThresh=(model.causalView && model.causalView.mode==='pdi_shock')?4.0:10.0;
    const isSevereSD=sdVal!==null && sdVal>=severeThresh;
    if (isUrgent) {c.fillStyle='#ff6b4a14'; c.fillRect(0,top,g.gutter-1,rowHeight-1);}
    if (selected && selected.task===t) {c.fillStyle='#79dfc3'; c.fillRect(0,top+4,4,rowHeight-8);}
    else if (isUrgent) {c.fillStyle='#ff6b4a'; c.fillRect(0,top+3,3.5,rowHeight-6);}
    const badgeText=isUrgent?'URGENT':'NORMAL';
    c.font='700 10px'+ui;
    const badgeW=Math.ceil(c.measureText(badgeText).width)+10, badgeX=10, badgeY=top+rowHeight*.46-11;
    c.fillStyle=isUrgent?'#ff6b4a38':'#243842';
    c.fillRect(badgeX,badgeY,badgeW,14);
    c.strokeStyle=isUrgent?'#ff6b4acc':'#3e5b68'; c.lineWidth=1;
    c.strokeRect(badgeX+.5,badgeY+.5,badgeW-1,13);
    c.fillStyle=isUrgent?'#ff9880':'#9fc0c6';
    c.fillText(badgeText,badgeX+5,badgeY+10.5);
    const cleanLabel=t.label.replace(/^\\[(URGENT|NORMAL)\\]\\s*/,'');
    c.font='600 12.5px'+ui; c.fillStyle=isUrgent?'#ffe0d8':'#eef5f4';
    c.fillText(truncate(c,cleanLabel,g.gutter-badgeW-24),badgeX+badgeW+6,top+rowHeight*.46);
    const subParts=[t.id];
    if (sdVal!==null) subParts.push('SD '+sdVal.toFixed(2)+'x');
    if (t.metadata && t.metadata.slo_kappa_3) subParts.push(t.metadata.slo_kappa_3);
    c.font=(isSevereSD?'700 ':'')+'11px'+mono;
    c.fillStyle=isSevereSD?'#ff758f':(isUrgent?'#f2aba0':'#a7bdc0');
    c.fillText(truncate(c,subParts.join(' · '),g.gutter-22),10,top+rowHeight*.46+15);
    c.save(); c.beginPath(); c.rect(g.gutter,top,g.plotWidth+1,rowHeight); c.clip();
    const env=t.envelope;
    function addShape(e,x1,x2,y1,y2) {box.shapes.push({e,x1,x2,y1,y2});}
    const observedUntil=env.end ?? model.duration;
    if (env.start<=left+width && observedUntil>=left) {
      const a=clamp(toX(env.start),g.gutter,g.right), b=clamp(toX(observedUntil),g.gutter,g.right);
      const y=top+6,h=rowHeight-12;
      c.fillStyle=isUrgent?'#ff6b4a1f':(isSevereSD?'#ff4d6d18':'#94d9cc13'); c.fillRect(a,y,Math.max(1,b-a),h);
      c.strokeStyle=selected===env?'#ffffff':(isUrgent?'#ff6b4a':(isSevereSD?'#ff758f':'#6f9991')); c.lineWidth=isUrgent?1.6:1;
      if(env.end===null) c.setLineDash([4,4]);
      c.beginPath(); c.moveTo(a,y+.5); c.lineTo(b,y+.5); c.moveTo(a,y+h-.5); c.lineTo(b,y+h-.5); c.stroke();
      c.lineWidth=1; c.setLineDash([]);
      for(const n of [env.start,env.end]) if(n!==null&&n>=left&&n<=left+width) {
        const x=clamp(toX(n),g.gutter,g.right-1); c.fillStyle=isUrgent?'#ff7d60':'#88c4b6'; c.fillRect(x,y,isUrgent?1.5:1,h);
      }
      addShape(env,a,b,y,y+h);
    }"""

    old_task_columns = """const taskColumns = [
  ['benchmark','Benchmark'],['task_id','任务'],['status','状态'],['score','得分'],['llm_calls','模型调用'],
  ['input_tokens','输入 token'],['output_tokens','输出 token'],['tool_calls','工具调用'],
  ['tool_wait_s','工具阻塞 s'],['tool_wait_ratio','阻塞占比'],['agent_s','净作答 s'],['e2e_s','端到端 s']
];"""

    new_task_columns = """const taskColumns = [
  ['priority_label','优先级'],['benchmark','Benchmark'],['task_id','任务'],['case_id','原始题号'],
  ['status','状态'],['score','得分'],['solo_agent_s','Solo耗时 s'],['t_load_s','响应时间 s'],
  ['slowdown','Slowdown'],['slo_kappa_3','SLO(κ=3)'],['gateway_hold_total_ms','中间层等待 (ms)'],
  ['llm_calls','模型调用'],['input_tokens','输入 token'],['output_tokens','输出 token'],
  ['tool_calls','工具调用'],['tool_wait_s','工具阻塞 s'],['tool_wait_ratio','阻塞占比'],
  ['agent_s','净作答 s'],['e2e_s','端到端 s']
];"""

    old_table_cells = """    for (const [key] of columns) {
      const value=task[key];
      row.append(mk('td',key==='tool_wait_ratio' && value!=null ? (value*100).toFixed(2)+'%' : displayReading(value)));
    }"""

    new_table_cells = """    for (const [key] of columns) {
      const value=task[key];
      const td=mk('td');
      if (key==='priority_label') {
        const pill=mk('span',value||'NORMAL');
        pill.className='prio-pill '+(task.priority==='urgent'?'prio-urgent':'prio-normal');
        td.append(pill);
      } else if (key==='slo_kappa_3') {
        td.textContent=displayReading(value);
        if (value==='达标') td.className='slo-pass';
        else if (value==='未达标') td.className='slo-fail';
      } else {
        td.textContent=key==='tool_wait_ratio' && value!=null ? (value*100).toFixed(2)+'%' : displayReading(value);
      }
      row.append(td);
    }"""

    old_req_fields = """  if (e.category==='turn') {
    lines.push('输入 '+displayReading(m.input_tokens)+' / 输出 '+displayReading(m.output_tokens)+' tokens',
      '服务端首次排队 '+displayReading(m.queue_time_ms)+' ms · 首 token '+displayReading(m.ttft_ms)+' ms');
    if (m.client_ttft_ms!=null) lines.push('客户端首 token '+displayReading(m.client_ttft_ms)+' ms');
    if (m.client_boundary) lines.push('请求边界  '+m.client_boundary);
  }
  if (m.scheduled_tokens!=null) lines.push(m.scheduled_tokens+' tokens · step '+m.first_step+'–'+m.last_step);
  return lines;"""

    new_req_fields = """  if (e.type==='task' && m.priority) {
    lines.push('优先级  '+(m.priority==='urgent'?'[URGENT]':'[NORMAL]')+'  ·  原始题号  '+(m.case_id||'—'));
    lines.push('Solo耗时 '+displayReading(m.solo_agent_s)+' s · 响应时间 '+displayReading(m.t_load_s)+' s · Slowdown '+displayReading(m.slowdown));
    lines.push('SLO(κ=3) '+(m.slo_kappa_3||'—')+' · 中间层等待 (ms) '+displayReading(m.gateway_hold_total_ms)+' ms');
  }
  if (e.category==='gateway_queue') {
    lines.push('中间层等待 (ms)  '+displayReading(m.gateway_hold_ms)+' ms');
  }
  if (e.category==='turn') {
    lines.push('输入 '+displayReading(m.input_tokens)+' / 输出 '+displayReading(m.output_tokens)+' tokens',
      '中间层等待 (ms) '+displayReading(m.gateway_hold_ms)+' ms · 服务端首次排队 '+displayReading(m.queue_time_ms)+' ms · 首 token '+displayReading(m.ttft_ms)+' ms');
    if (m.client_ttft_ms!=null) lines.push('客户端首 token '+displayReading(m.client_ttft_ms)+' ms');
    if (m.client_boundary) lines.push('请求边界  '+m.client_boundary);
  }
  if (m.scheduled_tokens!=null) lines.push(m.scheduled_tokens+' tokens · step '+m.first_step+'–'+m.last_step);
  return lines;"""

    old_inspector = "  content.append(fields);"
    new_inspector = """  if(e.metadata) {
    const extraFields=[];
    if(e.metadata.gateway_hold_ms!=null) extraFields.push(['中间层等待 (ms)',displayReading(e.metadata.gateway_hold_ms)+' ms']);
    else if(e.type==='task' && e.metadata.gateway_hold_total_ms!=null) extraFields.push(['中间层等待 (ms)',displayReading(e.metadata.gateway_hold_total_ms)+' ms']);
    if(e.type==='task' && e.metadata.priority) {
      extraFields.push(
        ['优先级',String(e.metadata.priority_label||e.metadata.priority)],
        ['原始题号',String(e.metadata.case_id||'—')],
        ['Solo耗时 s',displayReading(e.metadata.solo_agent_s)],
        ['响应时间 s',displayReading(e.metadata.t_load_s)],
        ['Slowdown',displayReading(e.metadata.slowdown)],
        ['SLO(κ=3)',String(e.metadata.slo_kappa_3||'—')]
      );
    }
    for(const [k,v] of extraFields) {const item=mk('span');item.append(mk('b',k),document.createTextNode(v));fields.append(item);}
  }
  content.append(fields);"""

    old_metric_consts = "const metricChart = $('metric-chart'), metricRowHeight = 72, metricFooter = 21;"
    new_metric_consts = """const metricChart = $('metric-chart'), metricFooter = 21;
let metricRowHeight = 108, showCausalBands = true, causalMode = 'core';
const causalSeriesIds = new Set(['kv_cache_usage_perc','causal_recompute_prefill_tps','causal_prefill_duty_pct','causal_turn_slowdown_p50','causal_task_slowdown_p50','causal_decode_itl_p50','causal_per_req_decode_tps','causal_client_ttft_p90','causal_decode_tps']);
function setupCausalView(raw) {
  const cv = raw && raw.metadata && raw.metadata.causal_view;
  model.causalView = cv || null;
  model.causalZones = (cv && Array.isArray(cv.zones)) ? cv.zones : [];
  if (!cv) { metricRowHeight = 72; causalMode = 'all'; return; }
  const visSet = new Set(cv.default_visible_ids || []);
  const styles = cv.styles || {};
  for (const m of model.metrics) {
    const st = styles[m.id];
    if (st) {
      if (st.color) m.color = st.color;
      m.causalStyle = st;
      if (st.y_max != null && Number.isFinite(st.y_max) && st.y_max > m.min) m.max = st.y_max;
    }
    m.isCore = visSet.has(m.id);
    if (visSet.size > 0) m.visible = m.isCore;
  }
  causalMode = visSet.size > 0 ? 'core' : 'all';
  metricRowHeight = causalMode === 'core' ? 108 : 72;
}
function drawCausalZonesOnCanvas(c, g, topY, bottomY, toX, showLabels) {
  if (!showCausalBands || !model || !model.causalZones || !model.causalZones.length) return;
  c.save();
  c.beginPath(); c.rect(g.gutter, topY, g.plotWidth, Math.max(1, bottomY - topY)); c.clip();
  for (const z of model.causalZones) {
    if (z.end_ns < left || z.start_ns > left + width) continue;
    const x1 = clamp(toX(z.start_ns), g.gutter, g.right);
    const x2 = clamp(toX(z.end_ns), g.gutter, g.right);
    const isHard = z.kind === 'hard_kv';
    const isPdi = z.kind === 'prefill_shock';
    c.fillStyle = isHard ? '#ff4d6d18' : (isPdi ? '#ff6b4a1b' : '#f59e0b16');
    c.fillRect(x1, topY, Math.max(1.5, x2 - x1), bottomY - topY);
    if (z.start_ns >= left && z.start_ns <= left + width) {
      c.strokeStyle = isHard ? '#ff5d7df0' : (isPdi ? '#ff7d60f2' : '#fbbf24e8');
      c.lineWidth = 1.8; c.setLineDash([5, 4]);
      c.beginPath(); c.moveTo(x1 + 0.5, topY); c.lineTo(x1 + 0.5, bottomY); c.stroke();
      c.setLineDash([]); c.lineWidth = 1;
      if (showLabels && z.onset_label) {
        c.font = '700 11px "Segoe UI","Microsoft YaHei",sans-serif';
        const tw = Math.ceil(c.measureText(z.onset_label).width) + 12;
        const bx = clamp(x1 + 4, g.gutter + 2, Math.max(g.gutter + 2, g.right - tw - 2));
        c.fillStyle = isHard ? '#3b121de8' : (isPdi ? '#3c1912eb' : '#3b280ce8');
        c.fillRect(bx, topY + 4, tw, 18);
        c.strokeStyle = isHard ? '#ff5d7dcc' : (isPdi ? '#ff7d60d0' : '#fbbf24cc');
        c.strokeRect(bx + 0.5, topY + 4.5, tw - 1, 17);
        c.fillStyle = isHard ? '#ffb3c4' : (isPdi ? '#ffc2b4' : '#fde68a');
        c.fillText(z.onset_label, bx + 6, topY + 16.5);
      }
    }
    if (z.end_ns >= left && z.end_ns <= left + width) {
      c.strokeStyle = isHard ? '#ff5d7d80' : (isPdi ? '#ff7d6088' : '#fbbf2480');
      c.lineWidth = 1.2; c.setLineDash([2, 4]);
      c.beginPath(); c.moveTo(x2 + 0.5, topY); c.lineTo(x2 + 0.5, bottomY); c.stroke();
      c.setLineDash([]); c.lineWidth = 1;
    }
  }
  c.restore();
}"""

    old_metric_head_html = '<div class="metric-head"><h2>vLLM、请求与 GPU 指标</h2><span class="stats" id="metric-info"></span></div>'
    new_metric_head_html = (
        '<div class="metric-head"><h2>因果链路与系统遥测曲线</h2>'
        '<span id="causal-zone-pill"></span>'
        '<div class="causal-bar">'
        '<button type="button" class="causal-btn active" id="btn-causal-core">🎯 因果汇报视图 (核心7项)</button>'
        '<button type="button" class="causal-btn" id="btn-causal-all">📊 全量工程指标</button>'
        '<button type="button" class="causal-btn active" id="btn-causal-band">🖍️ 饱和区间高亮: 开</button>'
        '<span class="stats" id="metric-info"></span></div></div>'
    )

    old_metric_panel_fn = """  for(const m of ms) {
    const label=mk('label'), input=mk('input');
    input.type='checkbox'; input.checked=true; input.setAttribute('aria-label',m.label);
    label.style.setProperty('--line',m.color);
    label.title=[m.description,m.source].filter(Boolean).join(' · ');
    label.append(input,document.createTextNode(m.label+' ('+m.unit+')'));
    input.onchange=()=>{m.visible=input.checked;hideHover();sizeMetricChart();};
    toggles.append(label);
  }
  sizeMetricChart();"""

    new_metric_panel_fn = """  const inputsByMetric=new Map();
  for(const m of ms) {
    const label=mk('label'), input=mk('input');
    input.type='checkbox'; input.checked=Boolean(m.visible); input.setAttribute('aria-label',m.label);
    label.style.setProperty('--line',m.color);
    label.title=[m.description,m.source].filter(Boolean).join(' · ');
    label.append(input,document.createTextNode(m.label+' ('+m.unit+')'));
    input.onchange=()=>{m.visible=input.checked;hideHover();sizeMetricChart();};
    inputsByMetric.set(m,input);
    toggles.append(label);
  }
  const pill=$('causal-zone-pill');
  if (pill) {
    pill.replaceChildren();
    if (model.causalZones && model.causalZones.length) {
      const z0=model.causalZones[0];
      const b=mk('span',z0.zone_label);
      b.className='causal-zone-badge '+(z0.kind==='hard_kv'?'causal-zone-hard':(z0.kind==='prefill_shock'?'causal-zone-pdi':'causal-zone-soft'));
      pill.append(b);
    }
  }
  const btnCore=$('btn-causal-core'), btnAll=$('btn-causal-all'), btnBand=$('btn-causal-band');
  if (btnCore && btnAll && btnBand) {
    const syncButtons=()=>{
      btnCore.classList.toggle('active',causalMode==='core');
      btnAll.classList.toggle('active',causalMode==='all');
      btnBand.classList.toggle('active',showCausalBands);
      const bandPrefix=(model.causalView && model.causalView.mode==='pdi_shock')?'🖍️ 冲击区间高亮: ':'🖍️ 饱和区间高亮: ';
      btnBand.textContent=bandPrefix+(showCausalBands?'开':'关');
    };
    btnCore.onclick=()=>{
      causalMode='core'; metricRowHeight=108;
      for(const m of ms) { if(m.isCore!==undefined) m.visible=Boolean(m.isCore); inputsByMetric.get(m).checked=m.visible; }
      syncButtons(); sizeMetricChart();
    };
    btnAll.onclick=()=>{
      causalMode='all'; metricRowHeight=72;
      for(const m of ms) { m.visible=true; inputsByMetric.get(m).checked=true; }
      syncButtons(); sizeMetricChart();
    };
    btnBand.onclick=()=>{ showCausalBands=!showCausalBands; syncButtons(); redraw(); };
    syncButtons();
  }
  sizeMetricChart();"""

    old_draw_metrics_series = """    if (workerSeries.has(m.id) || rateSeries.has(m.id) && model.windowNs) {
      c.fillStyle=m.color;
      for(let k=start;k<end;k++) {
        const p=points[k];
        if(p.value==null) continue;
        if (workerSeries.has(m.id)) c.fillRect(toX(p.at)-1,toY(p.value)-1,2,2);
        else {
          const a=k*model.windowNs,b=Math.min(a+model.windowNs,model.duration);
          c.fillRect(toX(a),toY(p.value)-1,Math.max(1,toX(b)-toX(a)),2);
        }
      }
      c.restore();continue;
    }"""

    new_draw_metrics_series = """    if (m.causalStyle || causalSeriesIds.has(m.id)) {
      const st = m.causalStyle || {};
      const clampY = v => clamp(toY(v), top, base);
      // 1) Draw baseline / saturation reference dashed line
      const refVal = st.threshold != null ? st.threshold : st.baseline;
      if (refVal != null && Number.isFinite(refVal) && refVal >= m.min && refVal <= m.max) {
        const ry = clampY(refVal);
        const isKvCeil = st.role === 'cause_kv' || st.role === 'control_kv';
        c.strokeStyle = isKvCeil ? '#ff5d7daa' : '#94b8c280';
        c.lineWidth = 1; c.setLineDash([4, 4]);
        c.beginPath(); c.moveTo(g.gutter, ry); c.lineTo(g.right, ry); c.stroke();
        c.setLineDash([]);
        if (st.baseline_label) {
          c.font = '10.5px "Segoe UI","Microsoft YaHei",sans-serif';
          const lblW = c.measureText(st.baseline_label).width;
          c.fillStyle = '#0e181ee0';
          c.fillRect(g.right - lblW - 10, clamp(ry - 14, top, base - 13), lblW + 8, 13);
          c.fillStyle = isKvCeil ? '#ff9ebb' : '#b8d4dc';
          c.fillText(st.baseline_label, g.right - lblW - 6, clamp(ry - 4, top + 10, base - 2));
        }
      }
      // 2) Collect contiguous valid polyline segments
      const segs = []; let cur = [];
      for (let k = start; k < end; k++) {
        const p = points[k];
        if (p.value === null) { if (cur.length) { segs.push(cur); cur = []; } continue; }
        if (cur.length && m.cadence && (p.at - cur[cur.length - 1].at > 3.5 * m.cadence)) {
          segs.push(cur); cur = [];
        }
        cur.push({at: p.at, v: p.value, x: toX(p.at), y: clampY(p.value), idx: k});
      }
      if (cur.length) segs.push(cur);
      // 3) Subtle base area fill under curve
      for (const seg of segs) {
        if (seg.length < 2) continue;
        c.fillStyle = m.color + '22';
        c.beginPath(); c.moveTo(seg[0].x, base);
        for (const pt of seg) c.lineTo(pt.x, pt.y);
        c.lineTo(seg[seg.length - 1].x, base); c.closePath(); c.fill();
      }
      // 4) Highlighted causal surge / drop delta fill relative to baseline!
      if (refVal != null && Number.isFinite(refVal)) {
        const ry = clampY(refVal);
        c.save();
        if (st.role === 'effect_up' || st.role === 'cause_up' || st.role === 'cause_kv') {
          c.beginPath(); c.rect(g.gutter, top - 2, g.plotWidth + 1, Math.max(0, ry - top + 2)); c.clip();
          c.fillStyle = st.role === 'effect_up' ? (m.color + '52') : '#ff5d7d48';
          for (const seg of segs) {
            if (seg.length < 2) continue;
            c.beginPath(); c.moveTo(seg[0].x, ry);
            for (const pt of seg) c.lineTo(pt.x, pt.y);
            c.lineTo(seg[seg.length - 1].x, ry); c.closePath(); c.fill();
          }
        } else if (st.role === 'effect_down') {
          c.beginPath(); c.rect(g.gutter, ry, g.plotWidth + 1, Math.max(0, base - ry + 2)); c.clip();
          c.fillStyle = '#ff4d6d48';
          const flags = Array.isArray(st.active_flags) ? st.active_flags : null;
          for (const seg of segs) {
            let sub = [];
            for (const pt of seg) {
              const isAct = !flags || Boolean(flags[pt.idx]);
              if (isAct) sub.push(pt);
              else if (sub.length >= 2) {
                c.beginPath(); c.moveTo(sub[0].x, ry);
                for (const spt of sub) c.lineTo(spt.x, spt.y);
                c.lineTo(sub[sub.length - 1].x, ry); c.closePath(); c.fill();
                sub = [];
              } else sub = [];
            }
            if (sub.length >= 2) {
              c.beginPath(); c.moveTo(sub[0].x, ry);
              for (const spt of sub) c.lineTo(spt.x, spt.y);
              c.lineTo(sub[sub.length - 1].x, ry); c.closePath(); c.fill();
            }
          }
        }
        c.restore();
      }
      // 5) Crisp 2.2px main trend curve
      c.strokeStyle = m.color; c.lineWidth = 2.2;
      for (const seg of segs) {
        if (!seg.length) continue;
        c.beginPath(); c.moveTo(seg[0].x, seg[0].y);
        for (let q = 1; q < seg.length; q++) c.lineTo(seg[q].x, seg[q].y);
        c.stroke();
      }
      c.lineWidth = 1;
      // 6) Peak / Trough callout pill inside visible range
      if (st.callout && st.callout.at >= left && st.callout.at <= left + width) {
        const cx = toX(st.callout.at), cy = clampY(st.callout.value);
        c.fillStyle = '#ffffff'; c.beginPath(); c.arc(cx, cy, 3.2, 0, Math.PI * 2); c.fill();
        c.strokeStyle = m.color; c.lineWidth = 1.8; c.stroke(); c.lineWidth = 1;
        c.font = '700 11px "Segoe UI","Microsoft YaHei",sans-serif';
        const cw = Math.ceil(c.measureText(st.callout.text).width) + 12;
        const bx = clamp(cx + 7, g.gutter + 4, Math.max(g.gutter + 4, g.right - cw - 4));
        const by = st.role === 'effect_down' ? clamp(cy - 22, top + 2, base - 18) : clamp(cy + 5, top + 2, base - 18);
        c.fillStyle = '#091318eb'; c.fillRect(bx, by, cw, 17);
        c.strokeStyle = m.color + 'cc'; c.strokeRect(bx + 0.5, by + 0.5, cw - 1, 16);
        c.fillStyle = '#f4fbfa'; c.fillText(st.callout.text, bx + 6, by + 12);
      }
      c.restore(); continue;
    }
    if (workerSeries.has(m.id) || rateSeries.has(m.id) && model.windowNs) {
      c.fillStyle=m.color;
      for(let k=start;k<end;k++) {
        const p=points[k];
        if(p.value==null) continue;
        if (workerSeries.has(m.id)) c.fillRect(toX(p.at)-1,toY(p.value)-1,2,2);
        else {
          const a=k*model.windowNs,b=Math.min(a+model.windowNs,model.duration);
          c.fillRect(toX(a),toY(p.value)-1,Math.max(1,toX(b)-toX(a)),2);
        }
      }
      c.restore();continue;
    }"""

    patches: list[tuple[str, str]] = [
        (
            "#task-summary :is(th,td):nth-child(-n+3){text-align:left}",
            "#task-summary :is(th,td):nth-child(-n+4){text-align:left}",
        ),
        ("</style>", priority_css + "\n</style>"),
        (old_metric_head_html, new_metric_head_html),
        (old_metric_consts, new_metric_consts),
        (
            "model=next; setupService(raw); selected=null;",
            "model=next; setupService(raw); setupCausalView(raw); selected=null;",
        ),
        (
            "turn:'#eb92c6', transport:'#4bd3e7', setup:'#ee806a', queue:'#a8d55f'",
            "turn:'#eb92c6', transport:'#4bd3e7', setup:'#ee806a', snapshot:'#9b87f5', queue:'#a8d55f', gateway_queue:'#f59e42'",
        ),
        (
            "item('任务外框','#88c4b6',true);",
            "item('Normal 任务外框','#88c4b6',true);item('Urgent 任务外框','#ff6b4a',true);",
        ),
        (
            "  const topRow=Math.floor(yScroll/rowHeight),",
            "  drawCausalZonesOnCanvas(c,g,headerHeight,g.h,toX,true);\n  const topRow=Math.floor(yScroll/rowHeight),",
        ),
        (
            "  if(!visible.length) {c.fillStyle='#aabdc1';c.fillText('勾选指标以显示曲线',12,32);return;}",
            "  drawCausalZonesOnCanvas(c,g,0,bottom,toX,false);\n  if(!visible.length) {c.fillStyle='#aabdc1';c.fillText('勾选指标以显示曲线',12,32);return;}",
        ),
        (old_metric_panel_fn, new_metric_panel_fn),
        (old_draw_metrics_series, new_draw_metrics_series),
        (
            "  if(m.source) lines.push('来源  '+m.source);",
            "  if(point && point.value!==null && m.causalStyle && m.causalStyle.baseline) {\n"
            "    const b=m.causalStyle.baseline;\n"
            "    if(m.causalStyle.role==='effect_down') lines.push('对比健康基线  '+((point.value/b-1)*100).toFixed(1)+'% (基线 '+metricNumber(b)+' '+m.unit+')');\n"
            "    else lines.push('对比健康基线  '+(point.value/b).toFixed(2)+'× (基线 '+metricNumber(b)+' '+m.unit+')');\n"
            "  }\n"
            "  if(m.source) lines.push('来源  '+m.source);",
        ),
        (old_gutter_and_env, new_gutter_and_env),
        (old_task_columns, new_task_columns),
        (old_table_cells, new_table_cells),
        (old_req_fields, new_req_fields),
        (old_inspector, new_inspector),
    ]

    for target, replacement in patches:
        occurrences = html.count(target)
        if occurrences != 1:
            raise ValueError(
                f"Waveform viewer template anchor expected 1 match, got {occurrences}: {target[:80]!r}"
            )
        html = html.replace(target, replacement)
    return html


def _write_filtered_worker_steps(
    worker_path: Path,
    out_path: Path,
    *,
    origin: int,
    end: int,
    tasks: list[dict[str, Any]],
    reqs: list[tuple[dict[str, Any], int, int, str]],
    ids: dict[str, int],
) -> int:
    """Filter `gpu-worker-steps.jsonl` to owned request IDs and valid `[origin, end]` / task bounds."""
    kept_lines: list[str] = []
    prev_step_no: int | None = None
    prev_at_ns: int | None = None

    for raw_line in worker_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            step = json.loads(stripped)
            raw_a = int(step["before_ns"])
            raw_b = int(step["at_ns"])
        except (ValueError, KeyError, TypeError):
            continue

        if raw_b < origin or raw_a > end or raw_b < raw_a:
            continue
        a = max(origin, raw_a)
        b = min(end, raw_b)
        if b < a or (prev_at_ns is not None and b <= prev_at_ns):
            continue

        raw_tokens = step.get("tokens_by_request")
        raw_prefill = step.get("prefill_by_request")
        if not isinstance(raw_tokens, dict) or not isinstance(raw_prefill, dict):
            continue

        kept_tokens: dict[str, int] = {}
        kept_prefill: dict[str, int] = {}
        for internal_id, n_val in raw_tokens.items():
            if internal_id not in raw_prefill:
                continue
            rid = internal_id if internal_id in ids else re.sub(r"-[a-f0-9]{8}$", "", str(internal_id))
            if rid not in ids:
                continue
            try:
                n_int = int(n_val)
                p_int = int(raw_prefill[internal_id])
            except (ValueError, TypeError):
                continue
            if not (0 <= p_int <= n_int and n_int > 0):
                continue
            req_idx = ids[rid]
            _, task_idx, _, _ = reqs[req_idx]
            t_start = int(tasks[task_idx]["start"])
            t_end = int(tasks[task_idx]["end"])
            if not (t_start <= a <= b <= t_end):
                continue
            kept_tokens[str(internal_id)] = n_int
            kept_prefill[str(internal_id)] = p_int

        if not kept_tokens:
            continue

        try:
            raw_step_no = int(step.get("step", 1))
        except (ValueError, TypeError):
            raw_step_no = 1
        step_no = raw_step_no if (prev_step_no is None or raw_step_no > prev_step_no) else (prev_step_no + 1)
        prev_step_no = step_no
        prev_at_ns = b

        filtered_step = dict(
            step,
            step=step_no,
            before_ns=a,
            at_ns=b,
            tokens_by_request=kept_tokens,
            prefill_by_request=kept_prefill,
        )
        kept_lines.append(json.dumps(filtered_step, ensure_ascii=False, separators=(",", ":")))

    if kept_lines:
        out_path.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
    return len(kept_lines)


def _build_fallback_trace(
    run_dir: Path,
    obs: dict[str, Any],
    period_ns: int,
    service_metrics: Any,
    render_waveform: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Fallback trace builder when engine/NVML telemetry files are absent or degraded."""
    origin, end, tasks, summaries, calls, ids, reqs = service_metrics.prepare_observations(obs)
    windows = service_metrics.Windows(origin, end, period_ns)
    for r, _, _, _ in reqs:
        w = windows.at(int(r["start_ns"]))
        w["arrivals"] += 1
        if r.get("input_tokens") is not None:
            w["logical_input"] += r["input_tokens"]
        else:
            w["missing_input"] += 1
        windows.at(int(r["end_ns"]))["completions"] += 1

    default_catalog = {
        "requests": [[label, number, r["request_id"], r["benchmark"]] for r, _, number, label in reqs],
        "steps": [],
    }
    worker_path = run_dir / FILE_VLLM_WORKER_JSONL
    catalog = default_catalog
    if worker_path.is_file() and worker_path.read_text(encoding="utf-8", errors="replace").strip():
        saved_events = [list(t["events"]) for t in tasks]
        saved_windows = [dict(w) for w in windows.rows]
        with tempfile.TemporaryDirectory() as tmp_dir:
            filtered_worker_path = Path(tmp_dir) / FILE_VLLM_WORKER_JSONL
            kept_count = _write_filtered_worker_steps(
                worker_path,
                filtered_worker_path,
                origin=origin,
                end=end,
                tasks=tasks,
                reqs=reqs,
                ids=ids,
            )
            if kept_count > 0:
                try:
                    catalog = service_metrics.worker_trace(filtered_worker_path, tasks, reqs, ids, windows)
                except ValueError:
                    for t_idx, task_dict in enumerate(tasks):
                        task_dict["events"] = saved_events[t_idx]
                    windows.rows = saved_windows
                    catalog = default_catalog

    for task in tasks:
        task["events"].sort(key=lambda e: e["at"] if "at" in e else e["start"])
        for obj in (task, *task["events"]):
            for key in ("at", "start", "end"):
                if obj.get(key) is not None:
                    obj[key] -= origin

    device_path = run_dir / FILE_RUN_DEVICE_JSON
    device = json.loads(device_path.read_text(encoding="utf-8")) if device_path.is_file() else {}
    meta = {
        **device,
        "origin_monotonic_ns": str(origin),
        "service_metrics_version": 1,
        "worker_batches": catalog,
        "window_ns": period_ns,
        "engine_counter_deltas": {},
        "task_summaries": summaries,
    }
    full: dict[str, Any] = {
        "schema_version": 1,
        "title": obs.get("title") or "Agent 与 vLLM 联合时间线",
        "time_unit": "ns",
        "description": "零点为投放计划起点。包含双优先级标签、中间层网关驻留区间与因果结果曲线。",
        "category_labels": {
            **service_metrics.CATEGORY,
            "planned": "计划投放",
            "submitted": "实际投放",
            "setup": "环境准备",
            "snapshot": "状态快照",
        },
        "metadata": meta,
        "tasks": tasks,
        "metrics": [],
    }
    if "schedule_origin_ns" in obs:
        full["observation_start"] = 0
    return render_waveform.normalize_trace(full), summaries, calls, windows.rows


def build_priority_waveform_trace(
    run_dir: Path,
    *,
    observations_path: Path | None = None,
    window_s: float = 1.0,
    title: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build normalized v1 waveform trace enriched with `[URGENT]`/`[NORMAL]`, `gateway_queue` & causal curves."""
    render_waveform, service_metrics, _ = _ensure_legacy_waveform_imports()
    root = Path(run_dir).resolve()
    obs_file = Path(observations_path).resolve() if observations_path else (root / FILE_OBSERVATIONS_JSON)
    obs = render_waveform.strict_json(obs_file.read_text(encoding="utf-8"))
    if title is not None:
        obs = dict(obs, title=title)

    period_ns = max(1, round(window_s * service_metrics.SEC))
    has_full_telemetry = (
        (root / FILE_VLLM_WORKER_JSONL).is_file()
        and (root / FILE_ENGINE_SAMPLES_JSONL).is_file()
        and (root / FILE_RUN_DEVICE_JSON).is_file()
    )

    if has_full_telemetry:
        try:
            trace, summaries, calls, window_rows = service_metrics.build(root, obs, period_ns)
        except ValueError:
            # Filter unowned/out-of-window worker steps first so Prometheus & NVML series remain intact
            try:
                origin_f, end_f, tasks_f, _, _, ids_f, reqs_f = service_metrics.prepare_observations(obs)
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_view = Path(tmp_dir)
                    kept_n = _write_filtered_worker_steps(
                        root / FILE_VLLM_WORKER_JSONL,
                        tmp_view / FILE_VLLM_WORKER_JSONL,
                        origin=origin_f,
                        end=end_f,
                        tasks=tasks_f,
                        reqs=reqs_f,
                        ids=ids_f,
                    )
                    if kept_n == 0:
                        (tmp_view / FILE_VLLM_WORKER_JSONL).write_text("", encoding="utf-8")
                    for fname in (
                        FILE_ENGINE_SAMPLES_JSONL,
                        FILE_GPU_SAMPLES_JSONL,
                        FILE_RUN_DEVICE_JSON,
                        FILE_METRICS_INITIAL_PROM,
                        FILE_METRICS_FINAL_PROM,
                    ):
                        src = root / fname
                        if src.is_file():
                            (tmp_view / fname).symlink_to(src)
                    try:
                        trace, summaries, calls, window_rows = service_metrics.build(tmp_view, obs, period_ns)
                    except ValueError:
                        gpu_link = tmp_view / FILE_GPU_SAMPLES_JSONL
                        if gpu_link.is_symlink() or gpu_link.exists():
                            gpu_link.unlink()
                        trace, summaries, calls, window_rows = service_metrics.build(tmp_view, obs, period_ns)
            except ValueError:
                trace, summaries, calls, window_rows = _build_fallback_trace(
                    root, obs, period_ns, service_metrics, render_waveform
                )
    else:
        trace, summaries, calls, window_rows = _build_fallback_trace(
            root, obs, period_ns, service_metrics, render_waveform
        )

    origin_ns = int(trace.get("metadata", {}).get("origin_monotonic_ns", obs.get("schedule_origin_ns", 0)))
    obs_task_by_key: dict[tuple[str, str], dict[str, Any]] = {
        (str(t["benchmark"]), str(t["task_id"])): t for t in obs["tasks"]
    }
    obs_reqs_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    obs_req_by_id: dict[str, dict[str, Any]] = {}
    for req in obs.get("requests", []):
        key = (str(req["benchmark"]), str(req["task_id"]))
        obs_reqs_by_key.setdefault(key, []).append(req)
        obs_req_by_id[str(req["request_id"])] = req

    cat_labels = trace.setdefault("category_labels", {})
    cat_labels["gateway_queue"] = "中间层网关"
    cat_labels["setup"] = "环境准备"
    cat_labels["snapshot"] = "状态快照"

    for idx, task_obj in enumerate(trace["tasks"]):
        raw_id = task_obj["id"]
        try:
            parsed_pair = json.loads(raw_id)
            bench, run_task_id = str(parsed_pair[0]), str(parsed_pair[1])
        except Exception:
            bench = str(summaries[idx]["benchmark"])
            run_task_id = str(summaries[idx]["task_id"])

        obs_t = obs_task_by_key[(bench, run_task_id)]
        task_reqs = sorted(obs_reqs_by_key.get((bench, run_task_id), []), key=lambda r: int(r["start_ns"]))

        # Use clean globally-unique run_task_id for display & search
        task_obj["id"] = run_task_id

        t_start_rel = int(task_obj["start"])
        t_end_rel = int(task_obj["end"]) if task_obj["end"] is not None else t_start_rel

        priority = str(obs_t.get("priority", "normal"))
        priority_label = "URGENT" if priority == "urgent" else "NORMAL"
        case_id = str(obs_t.get("case_id", run_task_id))

        # Attach gateway_hold_ms to existing turn spans
        for ev in task_obj["events"]:
            if ev.get("category") == "turn":
                meta = dict(ev.get("metadata") or {})
                rid = str(meta.get("request_id", ""))
                oreq = obs_req_by_id.get(rid)
                if oreq is not None:
                    meta["gateway_hold_ms"] = oreq.get("gateway_hold_ms")
                    meta["priority"] = priority
                    meta["case_id"] = case_id
                ev["metadata"] = meta

        # Append middle-layer gateway residence spans [gateway_arrival_ns, gateway_forward_ns]
        hold_values_ms: list[float] = []
        for turn_i, oreq in enumerate(task_reqs, start=1):
            gw_arr = oreq.get("gateway_arrival_ns")
            gw_fwd = oreq.get("gateway_forward_ns")
            hold_ms = oreq.get("gateway_hold_ms")
            if hold_ms is not None:
                hold_values_ms.append(float(hold_ms))
            if gw_arr is None or gw_fwd is None:
                continue
            rel_a = max(t_start_rel, min(t_end_rel, int(gw_arr) - origin_ns))
            rel_b = max(rel_a, min(t_end_rel, int(gw_fwd) - origin_ns))
            computed_hold_ms = (
                round(float(hold_ms), 4) if hold_ms is not None else round((rel_b - rel_a) / 1e6, 4)
            )
            turn_no = int(oreq.get("turn", turn_i))
            role_str = str(oreq.get("role") or "agent")
            task_obj["events"].append(
                {
                    "type": "span",
                    "label": f"请求 {turn_no} · 网关驻留",
                    "category": "gateway_queue",
                    "start": rel_a,
                    "end": rel_b,
                    "track": "中间层网关",
                    "metadata": {
                        "request_id": str(oreq["request_id"]),
                        "turn": turn_no,
                        "role": role_str,
                        "priority": priority,
                        "case_id": case_id,
                        "gateway_hold_ms": computed_hold_ms,
                    },
                }
            )

        # Order events so track sublanes render top-to-bottom: Agent -> Request -> Gateway -> Worker -> Tool
        task_obj["events"].sort(
            key=lambda e: (
                0 if e["type"] == "span" else 1,
                TRACK_SORT_ORDER.get(str(e.get("track", "")), 45),
                int(e["at"] if e["type"] == "marker" else e["start"]),
            )
        )

        solo_agent_s = obs_t.get("solo_agent_s")
        t_load_s = obs_t.get("t_load_s")
        wall_online_s = obs_t.get("wall_online_s")
        slowdown = obs_t.get("slowdown")
        passed = bool(obs_t.get("passed", False))
        is_scored = int(obs_t.get("is_scored", 1))
        if not is_scored:
            slo_kappa_3 = "背景"
        elif passed and slowdown is not None and float(slowdown) <= 3.0:
            slo_kappa_3 = "达标"
        else:
            slo_kappa_3 = "未达标"

        gw_hold_total_ms = round(sum(hold_values_ms), 3) if hold_values_ms else 0.0
        gw_hold_max_ms = round(max(hold_values_ms), 3) if hold_values_ms else 0.0

        priority_fields = {
            "task_id": run_task_id,
            "run_task_id": run_task_id,
            "priority": priority,
            "priority_label": priority_label,
            "case_id": case_id,
            "is_scored": is_scored,
            "passed": passed,
            "solo_agent_s": solo_agent_s,
            "t_load_s": t_load_s,
            "wall_online_s": wall_online_s,
            "slowdown": slowdown,
            "slo_kappa_3": slo_kappa_3,
            "gateway_hold_total_ms": gw_hold_total_ms,
            "gateway_hold_max_ms": gw_hold_max_ms,
        }
        task_obj["metadata"] = {**dict(task_obj.get("metadata") or {}), **priority_fields}
        summaries[idx].update(priority_fields)

    trace["metadata"]["task_summaries"] = summaries
    _inject_causal_metrics_and_zones(trace, obs, root, origin_ns)

    # Strictly validate against render_waveform.normalize_trace schema whitelist!
    validated_trace = render_waveform.normalize_trace(trace)
    return validated_trace, summaries, calls, window_rows


def render_benchmark_waveform(
    run_dir: Path,
    *,
    observations_path: Path | None = None,
    output_html: Path | None = None,
    window_s: float = 1.0,
    title: str | None = None,
) -> dict[str, Path]:
    """Render self-contained dual-priority HTML waveform and CSV/JSON artifacts into `run_dir`."""
    render_waveform, service_metrics, _ = _ensure_legacy_waveform_imports()
    root = Path(run_dir).resolve()
    trace, tasks_summary, reqs_summary, window_rows = build_priority_waveform_trace(
        root,
        observations_path=observations_path,
        window_s=window_s,
        title=title,
    )
    viewer_template = build_priority_viewer_template()
    html_content = render_waveform.render_html(trace, viewer_template)

    run_start_path = root / FILE_RUN_START_JSON
    if run_start_path.is_file():
        wall_ns = int(json.loads(run_start_path.read_text(encoding="utf-8"))["wall_time_ns"])
        stamp = datetime.fromtimestamp(wall_ns // 1_000_000_000, timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    out_dir = output_html.resolve().parent if output_html else root
    out_dir.mkdir(parents=True, exist_ok=True)

    trace_json_str = json.dumps(trace, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    stamped_json = out_dir / f"agent-metrics-{stamp}.json"
    stamped_html = Path(output_html).resolve() if output_html else (out_dir / f"agent-metrics-{stamp}.html")
    canonical_html = root / "waveform.html"
    canonical_json = root / "waveform-trace.json"

    render_waveform.write_output(stamped_json, trace_json_str)
    render_waveform.write_output(stamped_html, html_content)
    if canonical_json.resolve() != stamped_json.resolve():
        render_waveform.write_output(canonical_json, trace_json_str)
    if canonical_html.resolve() != stamped_html.resolve():
        render_waveform.write_output(canonical_html, html_content)

    # Export companion CSVs matching service_metrics conventions
    if tasks_summary:
        render_waveform.write_output(
            out_dir / f"agent-tasks-{stamp}.csv",
            service_metrics.to_csv(tasks_summary, list(tasks_summary[0].keys())),
        )
    req_fields = list(reqs_summary[0].keys()) if reqs_summary else ["request_id", "benchmark", "task_id"]
    render_waveform.write_output(
        out_dir / f"agent-requests-{stamp}.csv",
        service_metrics.to_csv(reqs_summary, req_fields),
    )
    if window_rows:
        render_waveform.write_output(
            out_dir / f"agent-rate-windows-{stamp}.csv",
            service_metrics.to_csv(window_rows, list(window_rows[0].keys())),
        )

    return {
        "html": stamped_html,
        "canonical_html": canonical_html,
        "trace_json": stamped_json,
        "canonical_trace_json": canonical_json,
    }
