"""Post-serving 4-way trace auditor, observations builder, and dual-priority SLO evaluator."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
from typing import Any

from bench.contracts import (
    DEFAULT_KAPPA_THRESHOLDS,
    FILE_ARRIVALS_CSV,
    FILE_DATA_AUDIT_JSON,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_GATEWAY_TASKS_JSONL,
    FILE_METRICS_FINAL_PROM,
    FILE_METRICS_INITIAL_PROM,
    FILE_OBSERVATIONS_JSON,
    FILE_RUN_CONFIG_JSON,
    FILE_RUN_DEVICE_JSON,
    FILE_RUN_END_JSON,
    FILE_RUN_START_JSON,
    FILE_SLO_REPORT_JSON,
    FILE_VLLM_HTTP_JSONL,
    FILE_VLLM_WORKER_JSONL,
    ArrivalRow,
    atomic_write_json,
)
from bench.harness.adapters.base import compute_prometheus_deltas
from bench.harness.engine_manager import values_from_metrics
from bench.harness.scenario_builder import read_arrivals_csv

SEC_NS = 1_000_000_000
WORKER_HEX_SUFFIX_RE = re.compile(r"-[0-9a-f]{8}$")


def _read_json_optional(path: Path) -> Any | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl_optional(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSONL at {path}:{line_no}: {exc}") from exc
    return records


def nearest_rank_quantile(values: list[float], p: float) -> float | None:
    """Nearest-rank quantile `sorted[ceil(p * n) - 1]` per `SPEC.md`."""
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1))
    return float(ordered[idx])


def summarize_distribution(values: list[float]) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return {
            "count": 0,
            "mean": None,
            "min": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "count": len(clean),
        "mean": round(sum(clean) / len(clean), 6),
        "min": round(min(clean), 6),
        "p50": round(nearest_rank_quantile(clean, 0.50) or 0.0, 6),
        "p95": round(nearest_rank_quantile(clean, 0.95) or 0.0, 6),
        "p99": round(nearest_rank_quantile(clean, 0.99) or 0.0, 6),
        "max": round(max(clean), 6),
    }


def _task_offset_ns(offset_s: float) -> int:
    whole = int(offset_s)
    return whole * SEC_NS + round((offset_s - whole) * SEC_NS)


def _strip_worker_id(internal_id: str, known_ids: set[str]) -> str:
    if internal_id in known_ids:
        return internal_id
    return WORKER_HEX_SUFFIX_RE.sub("", internal_id)


def _fmt_num(val: float | int | None, digits: int = 3) -> str:
    if val is None:
        return "—"
    if isinstance(val, int):
        return str(val)
    return f"{val:.{digits}f}"


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.{digits}f}%"


def evaluate_run(
    run_dir: Path,
    *,
    kappa_thresholds: tuple[float, ...] = DEFAULT_KAPPA_THRESHOLDS,
    allow_empty_requests: bool = False,
    streaming_teardown_tolerance_ns: int = 0,
) -> dict[str, Any]:
    """Run 4-way reconciliation, write `agent-observations.json`, and compute SLO/Goodput reports."""
    teardown_tol_ns = int(streaming_teardown_tolerance_ns)
    if teardown_tol_ns < 0:
        raise ValueError(f"streaming_teardown_tolerance_ns must be >= 0, got {streaming_teardown_tolerance_ns}")
    root = Path(run_dir).resolve()
    rows: list[ArrivalRow] = read_arrivals_csv(root / FILE_ARRIVALS_CSV)
    run_config = _read_json_optional(root / FILE_RUN_CONFIG_JSON) or {}
    run_device = _read_json_optional(root / FILE_RUN_DEVICE_JSON) or {}
    kv_cap_meta = {
        k: run_device.get(k, (run_config.get('kv_capacity') or {}).get(k))
        for k in ('kv_cache_mode', 'kv_cache_gib', 'kv_cache_tokens', 'kv_cache_blocks', 'kv_cache_max_concurrency')
    }
    run_start = _read_json_optional(root / FILE_RUN_START_JSON)
    if not run_start or "monotonic_ns" not in run_start:
        raise FileNotFoundError(f"Missing monotonic_ns in {root / FILE_RUN_START_JSON}")
    origin_ns = int(run_start["monotonic_ns"])
    run_end = _read_json_optional(root / FILE_RUN_END_JSON) or {}

    dispatch_list = _read_json_optional(root / "dispatch-windows.json") or []
    dispatch_by_id: dict[str, dict[str, Any]] = {
        str(entry["run_task_id"]): entry for entry in dispatch_list if "run_task_id" in entry
    }

    # Read Layer 2 & Layer 3 traces
    gw_tasks_raw = _read_jsonl_optional(root / FILE_GATEWAY_TASKS_JSONL)
    gw_reqs_raw = _read_jsonl_optional(root / FILE_GATEWAY_REQUESTS_JSONL)
    vllm_http_raw = _read_jsonl_optional(root / FILE_VLLM_HTTP_JSONL)
    worker_steps_raw = _read_jsonl_optional(root / FILE_VLLM_WORKER_JSONL)

    # Check privacy boundary invariant across gateway-tasks.jsonl and gateway-requests.jsonl
    row_by_tid: dict[str, ArrivalRow] = {r.run_task_id: r for r in rows}
    expose_benchmark_hint = bool(run_config.get("expose_benchmark_hint", False))
    privacy_violations: list[str] = []
    for idx, rec in enumerate(gw_tasks_raw):
        payload_sub = rec.get("payload")
        for forbidden_key in ("solo_agent_s", "case_id"):
            if forbidden_key in rec and rec[forbidden_key] is not None:
                privacy_violations.append(f"gateway-tasks.jsonl[{idx}] leaked {forbidden_key}")
            if isinstance(payload_sub, dict) and forbidden_key in payload_sub and payload_sub[forbidden_key] is not None:
                privacy_violations.append(f"gateway-tasks.jsonl[{idx}].payload leaked {forbidden_key}")
        if not expose_benchmark_hint:
            if rec.get("benchmark") is not None:
                privacy_violations.append(
                    f"gateway-tasks.jsonl[{idx}] leaked benchmark={rec.get('benchmark')!r} with expose_benchmark_hint=False"
                )
            if isinstance(payload_sub, dict) and payload_sub.get("benchmark") is not None:
                privacy_violations.append(
                    f"gateway-tasks.jsonl[{idx}].payload leaked benchmark={payload_sub.get('benchmark')!r} with expose_benchmark_hint=False"
                )

    for idx, rec in enumerate(gw_reqs_raw):
        payload_sub = rec.get("payload")
        for forbidden_key in ("solo_agent_s", "case_id"):
            if forbidden_key in rec and rec[forbidden_key] is not None:
                privacy_violations.append(f"gateway-requests.jsonl[{idx}] leaked {forbidden_key}")
            if isinstance(payload_sub, dict) and forbidden_key in payload_sub and payload_sub[forbidden_key] is not None:
                privacy_violations.append(f"gateway-requests.jsonl[{idx}].payload leaked {forbidden_key}")
        rec_tid = str(rec.get("run_task_id") or "")
        matched_row = row_by_tid.get(rec_tid)
        if matched_row is not None and len(matched_row.case_id) >= 4:
            rid_val = str(rec.get("request_id") or "")
            if matched_row.case_id in rid_val:
                privacy_violations.append(
                    f"gateway-requests.jsonl[{idx}] request_id {rid_val!r} leaked case_id {matched_row.case_id!r}"
                )

    # Index Gateway task starts (for task_start_hold_ns), requests & vLLM HTTP requests
    gw_task_start_by_tid: dict[str, dict[str, Any]] = {}
    for rec in gw_tasks_raw:
        if rec.get("event") in ("task_start", "start") and rec.get("run_task_id"):
            gw_task_start_by_tid[str(rec["run_task_id"])] = rec

    gw_by_req_id: dict[str, dict[str, Any]] = {}
    gw_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    duplicate_gateway_ids: list[str] = []
    for rec in gw_reqs_raw:
        tid = str(rec.get("run_task_id", ""))
        if tid:
            gw_by_task[tid].append(rec)
        rid = rec.get("request_id")
        if rid:
            rid_str = str(rid)
            if rid_str in gw_by_req_id:
                duplicate_gateway_ids.append(rid_str)
            gw_by_req_id[rid_str] = rec

    vllm_by_req_id: dict[str, dict[str, Any]] = {}
    duplicate_vllm_ids: list[str] = []
    for rec in vllm_http_raw:
        rid = rec.get("request_id")
        if rid:
            rid_str = str(rid)
            if rid_str in vllm_by_req_id:
                duplicate_vllm_ids.append(rid_str)
            vllm_by_req_id[rid_str] = rec

    # Pre-scan client requests to build known_ids before worker trace attribution
    tasks_dir = root / "tasks"
    online_by_id: dict[str, dict[str, Any]] = {}
    grade_by_id: dict[str, dict[str, Any]] = {}
    missing_online_result_tasks: list[str] = []
    client_req_ids_all: set[str] = set()
    for row in rows:
        tdir = tasks_dir / row.run_task_id
        ores = _read_json_optional(tdir / "online-result.json")
        gres = _read_json_optional(tdir / "grade-result.json")
        if ores is not None:
            online_by_id[row.run_task_id] = ores
            for req in ores.get("requests", []):
                if req.get("request_id"):
                    client_req_ids_all.add(str(req["request_id"]))
        else:
            missing_online_result_tasks.append(row.run_task_id)
        if gres is not None:
            grade_by_id[row.run_task_id] = gres

    known_req_ids: set[str] = client_req_ids_all | set(gw_by_req_id) | set(vllm_by_req_id)

    # Parse worker steps and attribute time bounds per request_id
    worker_bounds_by_rid: dict[str, tuple[int, int]] = {}
    worker_tokens_by_rid: Counter[str] = Counter()
    worker_prefill_by_rid: Counter[str] = Counter()
    worker_first_admit: dict[str, int] = {}
    worker_all_ids: set[str] = set()
    batch_widths: Counter[int] = Counter()
    worker_anomalies: list[str] = []
    prompt_positions_total = 0
    scheduled_positions_total = 0
    resumed_obs = 0
    preempted_obs = 0
    event_steps = 0

    prev_worker_at_ns: int | None = None
    for idx, step in enumerate(worker_steps_raw, start=1):
        before_ns = int(step["before_ns"])
        at_ns = int(step["at_ns"])
        tokens_map: dict[str, int] = step.get("tokens_by_request", {})
        prefill_map: dict[str, int] = step.get("prefill_by_request", {})
        if not tokens_map:
            worker_anomalies.append(f"Step {idx} has empty tokens_by_request")
        if before_ns > at_ns:
            worker_anomalies.append(f"Step {idx} has before_ns ({before_ns}) > at_ns ({at_ns})")
        if prev_worker_at_ns is not None and at_ns <= prev_worker_at_ns:
            worker_anomalies.append(
                f"Step {idx} has non-increasing at_ns ({at_ns} <= {prev_worker_at_ns})"
            )
        prev_worker_at_ns = at_ns
        if step.get("step") != idx or set(tokens_map) != set(prefill_map):
            worker_anomalies.append(f"Step {idx} mismatch or non-sequential step id {step.get('step')}")
        for internal_id, n_tok in tokens_map.items():
            rid = _strip_worker_id(internal_id, known_req_ids)
            p_tok = int(prefill_map.get(internal_id, 0))
            if not (0 <= p_tok <= int(n_tok) and int(n_tok) > 0):
                worker_anomalies.append(f"Invalid prefill allocation at step {idx} for {rid}")
            worker_all_ids.add(rid)
            worker_tokens_by_rid[rid] += int(n_tok)
            worker_prefill_by_rid[rid] += p_tok
            prev_bounds = worker_bounds_by_rid.get(rid)
            if prev_bounds is None:
                worker_bounds_by_rid[rid] = (before_ns, at_ns)
            else:
                worker_bounds_by_rid[rid] = (min(prev_bounds[0], before_ns), max(prev_bounds[1], at_ns))
            new_info = (step.get("new_requests") or {}).get(internal_id)
            if new_info and rid not in worker_first_admit:
                worker_first_admit[rid] = int(new_info["prompt_length"]) - int(new_info["computed_before"])
        batch_widths[len(tokens_map)] += 1
        step_assigned = sum(int(v) for v in tokens_map.values())
        step_prefill = sum(int(v) for v in prefill_map.values())
        scheduled_positions_total += step_assigned
        prompt_positions_total += step_prefill
        if "resumed_request_ids" in step and "preempted_request_ids" in step:
            event_steps += 1
            resumed_obs += len(step["resumed_request_ids"])
            preempted_obs += len(step["preempted_request_ids"])

    # Reconcile per-task results, build observations, and check 4-way invariants
    obs_tasks: list[dict[str, Any]] = []
    obs_requests: list[dict[str, Any]] = []
    task_eval_rows: list[dict[str, Any]] = []

    client_ok_ids: set[str] = set()
    token_mismatches: list[str] = []
    monotonic_violations: list[str] = []
    incomplete_requests: list[dict[str, Any]] = []
    id_backfilled_requests: list[dict[str, Any]] = []
    client_id_mismatches: list[str] = []
    raw_slowdown_by_tid: dict[str, float] = {}
    owner_by_rid: dict[str, tuple[str, str]] = {}
    used_request_ids: set[str] = set()

    for row in rows:
        tid = row.run_task_id
        disp = dispatch_by_id.get(tid, {})
        ores = online_by_id.get(tid)
        gres = grade_by_id.get(tid)

        expected_planned_ns = origin_ns + _task_offset_ns(row.offset_s)
        planned_ns = int(disp.get("planned_ns", expected_planned_ns))
        submitted_ns = int(disp.get("submitted_ns", max(planned_ns, origin_ns)))

        if ores is not None:
            online_status = str(ores.get("status", "error"))
            online_start_ns = int(ores["online_start_ns"])
            agent_start_ns = int(ores["agent_start_ns"])
            agent_end_ns = int(ores["agent_end_ns"])
            online_end_ns = int(ores["online_end_ns"])
            raw_reqs = list(ores.get("requests", []))
            raw_tools = list(ores.get("tools", []))
            raw_events = list(ores.get("events", []))
            tools_complete = bool(ores.get("tools_complete", True))
            online_error = ores.get("error")
        else:
            online_status = str(disp.get("status", "error"))
            fallback_start = int(disp.get("online_start_ns", disp.get("dispatch_start_ns", submitted_ns)))
            fallback_end = int(disp.get("online_end_ns", disp.get("dispatch_end_ns", max(fallback_start + 1, submitted_ns + 1))))
            online_start_ns = max(submitted_ns, fallback_start)
            agent_start_ns = online_start_ns
            agent_end_ns = max(agent_start_ns, fallback_end)
            online_end_ns = max(agent_end_ns, fallback_end)
            raw_reqs = []
            raw_tools = []
            raw_events = []
            tools_complete = False
            online_error = disp.get("error") or "Missing online-result.json"

        if not (origin_ns <= planned_ns <= submitted_ns <= online_start_ns <= agent_start_ns <= agent_end_ns <= online_end_ns):
            monotonic_violations.append(
                f"Task {tid} envelope monotonic violation: "
                f"origin={origin_ns}, planned={planned_ns}, submitted={submitted_ns}, "
                f"online_start={online_start_ns}, agent=[{agent_start_ns}, {agent_end_ns}], online_end={online_end_ns}"
            )

        # Match requests for this task across Client, Gateway, and vLLM HTTP (two-pass matching)
        task_gw_list = sorted(gw_by_task.get(tid, []), key=lambda r: int(r.get("gateway_arrival_ns", 0)))
        matched_gw_indices: set[int] = set()
        matched_gw_by_creq: dict[int, dict[str, Any]] = {}
        task_obs_reqs: list[dict[str, Any]] = []
        gateway_hold_spans: list[dict[str, Any]] = []

        # Pass 1: Bind every client request whose request_id matches gw_by_req_id exactly
        for idx, creq in enumerate(raw_reqs):
            raw_rid = creq.get("request_id")
            rid_init = str(raw_rid).strip() if raw_rid else ""
            if rid_init and rid_init in gw_by_req_id:
                gw_rec = gw_by_req_id[rid_init]
                matched_gw_by_creq[idx] = gw_rec
                for gi, candidate in enumerate(task_gw_list):
                    if gi not in matched_gw_indices and (
                        candidate is gw_rec or str(candidate.get("request_id") or "") == rid_init
                    ):
                        matched_gw_indices.add(gi)
                        break

        # Pass 2a: Match remaining unmatched creq with overlapping unmatched same-role gateway records
        overlap_candidates: list[tuple[int, int, int, int]] = []
        for idx, creq in enumerate(raw_reqs):
            if idx in matched_gw_by_creq:
                continue
            creq_role = str(creq.get("role") or "agent")
            c_start_i = int(creq["start_ns"])
            c_end_i = max(c_start_i, int(creq["end_ns"]))
            for gi, candidate in enumerate(task_gw_list):
                if gi in matched_gw_indices:
                    continue
                if str(candidate.get("role") or "agent") != creq_role:
                    continue
                gw_arr_i = candidate.get("gateway_arrival_ns")
                gw_end_i = candidate.get("gateway_end_ns")
                if gw_arr_i is None or gw_end_i is None:
                    continue
                ga = int(gw_arr_i)
                ge = max(ga, int(gw_end_i))
                ov_start = max(c_start_i, ga)
                ov_end = min(c_end_i, ge)
                if ov_start <= ov_end:
                    overlap_ns = ov_end - ov_start
                    overlap_candidates.append((-overlap_ns, abs(ga - c_start_i), idx, gi))

        overlap_candidates.sort()
        for _, _, idx, gi in overlap_candidates:
            if idx in matched_gw_by_creq or gi in matched_gw_indices:
                continue
            matched_gw_by_creq[idx] = task_gw_list[gi]
            matched_gw_indices.add(gi)

        # Pass 2b: Earliest unmatched same-role fallback when no overlap existed (respecting turn order)
        for idx, creq in enumerate(raw_reqs):
            if idx in matched_gw_by_creq:
                continue
            creq_role = str(creq.get("role") or "agent")
            prev_end_ns = max(int(raw_reqs[idx - 1]["start_ns"]), int(raw_reqs[idx - 1]["end_ns"])) if idx > 0 else None
            next_start_ns = int(raw_reqs[idx + 1]["start_ns"]) if idx + 1 < len(raw_reqs) else None
            for gi, candidate in enumerate(task_gw_list):
                if gi in matched_gw_indices:
                    continue
                if str(candidate.get("role") or "agent") != creq_role:
                    continue
                gw_arr_i = candidate.get("gateway_arrival_ns")
                gw_end_i = candidate.get("gateway_end_ns")
                if prev_end_ns is not None and gw_end_i is not None and int(gw_end_i) <= prev_end_ns:
                    continue
                if next_start_ns is not None and gw_arr_i is not None and int(gw_arr_i) >= next_start_ns:
                    continue
                matched_gw_by_creq[idx] = candidate
                matched_gw_indices.add(gi)
                break

        for req_idx, creq in enumerate(raw_reqs, start=1):
            raw_rid = creq.get("request_id")
            orig_rid = str(raw_rid).strip() if raw_rid else ""
            rid = orig_rid
            req_status = str(creq.get("status", "completed"))
            turn_num_raw = int(creq.get("turn", req_idx))
            gw_rec = matched_gw_by_creq.get(req_idx - 1)
            gw_rid = str(gw_rec["request_id"]).strip() if (gw_rec is not None and gw_rec.get("request_id")) else ""
            if gw_rid and rid != gw_rid and rid not in vllm_by_req_id:
                if not orig_rid or req_status != "completed":
                    rid = gw_rid
                    id_backfilled_requests.append(
                        {
                            "run_task_id": tid,
                            "turn": turn_num_raw,
                            "original_client_request_id": orig_rid or None,
                            "adopted_gateway_request_id": gw_rid,
                            "client_status": req_status,
                        }
                    )
                else:
                    client_id_mismatches.append(
                        f"{tid} turn {turn_num_raw}: completed client request_id={orig_rid!r} != gateway request_id={gw_rid!r}"
                    )

            if not rid or rid in used_request_ids:
                rid = f"{tid}_turn_{req_idx}"
            used_request_ids.add(rid)
            owner_by_rid[rid] = (row.benchmark, tid)

            vllm_rec = vllm_by_req_id.get(rid)
            c_in = creq.get("input_tokens")
            c_out = creq.get("output_tokens")
            c_in_int = int(c_in) if c_in is not None and int(c_in) >= 0 else None
            c_out_int = int(c_out) if c_out is not None and int(c_out) >= 0 else None

            if req_status == "completed" and vllm_rec is not None and vllm_rec.get("http_status") == 200:
                client_ok_ids.add(rid)
                v_usage = vllm_rec.get("usage") or {}
                v_in, v_out = v_usage.get("prompt_tokens"), v_usage.get("completion_tokens")
                if (c_in_int, c_out_int) != (v_in, v_out):
                    token_mismatches.append(
                        f"{rid}: client=({c_in_int},{c_out_int}) != vllm_http=({v_in},{v_out})"
                    )
                if gw_rec is not None and gw_rec.get("http_status") == 200:
                    g_in, g_out = gw_rec.get("prompt_tokens"), gw_rec.get("completion_tokens")
                    if g_in is not None and g_out is not None and (c_in_int, c_out_int) != (int(g_in), int(g_out)):
                        token_mismatches.append(
                            f"{rid}: client=({c_in_int},{c_out_int}) != gateway=({g_in},{g_out})"
                        )
            else:
                incomplete_requests.append(
                    {
                        "run_task_id": tid,
                        "request_id": rid,
                        "client_status": req_status,
                        "gateway_http_status": gw_rec.get("http_status") if gw_rec else None,
                        "vllm_http_status": vllm_rec.get("http_status") if vllm_rec else None,
                    }
                )

            c_start = int(creq["start_ns"])
            c_end_raw = int(creq["end_ns"])
            if c_end_raw < c_start:
                monotonic_violations.append(
                    f"{rid}: client_end_ns ({c_end_raw}) < client_start_ns ({c_start})"
                )
            c_end = max(c_start, c_end_raw)
            first_tok = creq.get("first_token_ns")
            first_tok_raw = int(first_tok) if first_tok is not None else None
            first_tok_ns = first_tok_raw
            if first_tok_raw is not None and not (c_start <= first_tok_raw <= c_end_raw):
                monotonic_violations.append(
                    f"{rid}: first_token_ns ({first_tok_raw}) outside [client_start_ns={c_start}, client_end_ns={c_end_raw}]"
                )
            if first_tok_ns is not None and not (c_start <= first_tok_ns <= c_end):
                first_tok_ns = max(c_start, min(c_end, first_tok_ns))

            v_metrics = (vllm_rec.get("metrics") if vllm_rec else None) or creq.get("server_metrics") or {}
            q_ms = v_metrics.get("queue_time_ms")
            ttft_ms = v_metrics.get("time_to_first_token_ms")
            itl_ms = v_metrics.get("mean_itl_ms")
            q_ms_clean = float(q_ms) if q_ms is not None and math.isfinite(float(q_ms)) and float(q_ms) >= 0 else None
            ttft_ms_clean = (
                float(ttft_ms) if ttft_ms is not None and math.isfinite(float(ttft_ms)) and float(ttft_ms) >= 0 else None
            )
            itl_ms_clean = float(itl_ms) if itl_ms is not None and math.isfinite(float(itl_ms)) else None

            if first_tok_ns is not None:
                boundary = "客户端流式首个输出"
            elif vllm_rec and vllm_rec.get("streamed"):
                boundary = "客户端调用起止（流式首个输出未观测）"
            else:
                boundary = "客户端调用起止（非流式）"

            gw_arr_ns = int(gw_rec["gateway_arrival_ns"]) if gw_rec and gw_rec.get("gateway_arrival_ns") is not None else None
            gw_fwd_ns = int(gw_rec["gateway_forward_ns"]) if gw_rec and gw_rec.get("gateway_forward_ns") is not None else None
            gw_fb_ns = int(gw_rec["gateway_first_byte_ns"]) if gw_rec and gw_rec.get("gateway_first_byte_ns") is not None else None
            gw_end_ns = int(gw_rec["gateway_end_ns"]) if gw_rec and gw_rec.get("gateway_end_ns") is not None else None
            gw_hold_ms = (
                float(gw_rec["gateway_hold_ms"])
                if gw_rec and gw_rec.get("gateway_hold_ms") is not None
                else ((gw_fwd_ns - gw_arr_ns) / 1e6 if gw_arr_ns is not None and gw_fwd_ns is not None else None)
            )

            turn_num = turn_num_raw
            role_str = str(creq.get("role") or "agent")

            # Enforce all 8 SPEC.md Section 2 per-request timestamp inequalities BEFORE clamping
            srv_arr_raw = (
                int(vllm_rec["server_arrival_ns"])
                if vllm_rec is not None and vllm_rec.get("server_arrival_ns") is not None
                else None
            )
            srv_end_raw = (
                int(vllm_rec["server_end_ns"])
                if vllm_rec is not None and vllm_rec.get("server_end_ns") is not None
                else None
            )
            ts_chain: list[tuple[str, int | None]] = [
                ("task_online_start_ns", online_start_ns),
                ("client_start_ns", c_start),
                ("gateway_arrival_ns", gw_arr_ns),
                ("gateway_forward_ns", gw_fwd_ns),
                ("server_arrival_ns", srv_arr_raw),
                ("server_end_ns", srv_end_raw),
                ("gateway_end_ns", gw_end_ns),
                ("client_end_ns", c_end_raw),
                ("task_online_end_ns", online_end_ns),
            ]
            is_streamed_req = bool(
                (gw_rec is not None and gw_rec.get("streamed"))
                or (vllm_rec is not None and vllm_rec.get("streamed"))
            )
            prev_ts_name: str | None = None
            prev_ts_val: int | None = None
            for ts_name, ts_val in ts_chain:
                if ts_val is None:
                    continue
                if prev_ts_val is not None and ts_val < prev_ts_val:
                    edge_tol = (
                        teardown_tol_ns
                        if (
                            is_streamed_req
                            and teardown_tol_ns > 0
                            and (prev_ts_name, ts_name)
                            in (
                                ("server_end_ns", "gateway_end_ns"),
                                ("gateway_end_ns", "client_end_ns"),
                            )
                        )
                        else 0
                    )
                    if prev_ts_val - ts_val > edge_tol:
                        monotonic_violations.append(
                            f"{rid}: {ts_name} ({ts_val}) < {prev_ts_name} ({prev_ts_val})"
                        )
                prev_ts_name, prev_ts_val = ts_name, ts_val

            if gw_arr_ns is not None and gw_fwd_ns is not None:
                if gw_fwd_ns < gw_arr_ns:
                    gw_fwd_ns = gw_arr_ns
                gateway_hold_spans.append(
                    {
                        "request_id": rid,
                        "turn": turn_num,
                        "role": role_str,
                        "start_ns": gw_arr_ns,
                        "end_ns": gw_fwd_ns,
                        "gateway_hold_ms": round(max(0.0, gw_hold_ms or 0.0), 4),
                    }
                )

            task_obs_reqs.append(
                {
                    "benchmark": row.benchmark,
                    "task_id": tid,
                    "request_id": rid,
                    "turn": turn_num,
                    "role": role_str,
                    "start_ns": c_start,
                    "end_ns": c_end,
                    "first_token_ns": first_tok_ns,
                    "input_tokens": c_in_int,
                    "output_tokens": c_out_int,
                    "queue_time_ms": q_ms_clean,
                    "ttft_ms": ttft_ms_clean,
                    "mean_itl_ms": itl_ms_clean,
                    "client_boundary": boundary,
                    "status": req_status,
                    "server_arrival_ns": vllm_rec.get("server_arrival_ns") if vllm_rec else None,
                    "server_dispatch_ns": vllm_rec.get("server_dispatch_ns") if vllm_rec else None,
                    "server_end_ns": vllm_rec.get("server_end_ns") if vllm_rec else None,
                    "gateway_arrival_ns": gw_arr_ns,
                    "gateway_forward_ns": gw_fwd_ns,
                    "gateway_first_byte_ns": gw_fb_ns,
                    "gateway_end_ns": gw_end_ns,
                    "gateway_hold_ms": round(max(0.0, gw_hold_ms), 4) if gw_hold_ms is not None else None,
                }
            )

        # Recover any Gateway-observed in-flight/aborted requests missing from client online-result.json
        for gi, gw_rec in enumerate(task_gw_list):
            if gi in matched_gw_indices:
                continue
            rid = str(gw_rec.get("request_id") or f"{tid}_gw_unmatched_{gi + 1}")
            if rid in used_request_ids:
                rid = f"{rid}_{gi + 1}"
            used_request_ids.add(rid)
            owner_by_rid[rid] = (row.benchmark, tid)
            vllm_rec = vllm_by_req_id.get(rid)
            gw_arr = int(gw_rec.get("gateway_arrival_ns", online_start_ns))
            gw_fwd = max(gw_arr, int(gw_rec.get("gateway_forward_ns", gw_arr)))
            gw_end = max(gw_fwd, int(gw_rec.get("gateway_end_ns", online_end_ns)))
            gw_hold_ms = float(gw_rec.get("gateway_hold_ms", (gw_fwd - gw_arr) / 1e6))
            turn_num = len(task_obs_reqs) + 1
            role_str = str(gw_rec.get("role") or "agent")
            incomplete_requests.append(
                {
                    "run_task_id": tid,
                    "request_id": rid,
                    "client_status": "missing_on_client",
                    "gateway_http_status": gw_rec.get("http_status"),
                    "vllm_http_status": vllm_rec.get("http_status") if vllm_rec else None,
                }
            )
            gateway_hold_spans.append(
                {
                    "request_id": rid,
                    "turn": turn_num,
                    "role": role_str,
                    "start_ns": gw_arr,
                    "end_ns": gw_fwd,
                    "gateway_hold_ms": round(max(0.0, gw_hold_ms), 4),
                }
            )
            task_obs_reqs.append(
                {
                    "benchmark": row.benchmark,
                    "task_id": tid,
                    "request_id": rid,
                    "turn": turn_num,
                    "role": role_str,
                    "start_ns": gw_arr,
                    "end_ns": gw_end,
                    "first_token_ns": None,
                    "input_tokens": int(gw_rec["prompt_tokens"]) if gw_rec.get("prompt_tokens") is not None else None,
                    "output_tokens": int(gw_rec["completion_tokens"]) if gw_rec.get("completion_tokens") is not None else None,
                    "queue_time_ms": None,
                    "ttft_ms": None,
                    "mean_itl_ms": None,
                    "client_boundary": "网关恢复观测（未完成）",
                    "status": "error",
                    "server_arrival_ns": vllm_rec.get("server_arrival_ns") if vllm_rec else None,
                    "server_dispatch_ns": vllm_rec.get("server_dispatch_ns") if vllm_rec else None,
                    "server_end_ns": vllm_rec.get("server_end_ns") if vllm_rec else None,
                    "gateway_arrival_ns": gw_arr,
                    "gateway_forward_ns": gw_fwd,
                    "gateway_first_byte_ns": gw_rec.get("gateway_first_byte_ns"),
                    "gateway_end_ns": gw_end,
                    "gateway_hold_ms": round(max(0.0, gw_hold_ms), 4),
                }
            )

        # Ensure waveform task envelope safely encloses all request/gateway/worker/tool/event timestamps
        env_start_ns = max(submitted_ns, online_start_ns)
        env_end_ns = max(env_start_ns + 1, online_end_ns)
        safe_agent_start = max(env_start_ns, agent_start_ns)
        safe_agent_end = max(safe_agent_start, agent_end_ns)
        env_end_ns = max(env_end_ns, safe_agent_end)

        for r_item in task_obs_reqs:
            if r_item["start_ns"] < env_start_ns:
                env_start_ns = max(submitted_ns, r_item["start_ns"])
            env_end_ns = max(env_end_ns, r_item["end_ns"])
            if r_item.get("gateway_end_ns") is not None:
                env_end_ns = max(env_end_ns, int(r_item["gateway_end_ns"]))
            if r_item.get("server_end_ns") is not None:
                env_end_ns = max(env_end_ns, int(r_item["server_end_ns"]))
            wb = worker_bounds_by_rid.get(r_item["request_id"])
            if wb is not None:
                env_start_ns = max(submitted_ns, min(env_start_ns, wb[0]))
                env_end_ns = max(env_end_ns, wb[1])
        for g_span in gateway_hold_spans:
            env_start_ns = max(submitted_ns, min(env_start_ns, g_span["start_ns"]))
            env_end_ns = max(env_end_ns, g_span["end_ns"])

        clean_tools: list[dict[str, Any]] = []
        for tool in raw_tools:
            ts = max(env_start_ns, min(env_end_ns, int(tool["start_ns"])))
            te_raw = tool.get("end_ns")
            te = max(ts, min(env_end_ns, int(te_raw))) if te_raw is not None else None
            clean_tools.append(
                {
                    "name": str(tool.get("name") or "tool"),
                    "role": str(tool.get("role") or "agent"),
                    "start_ns": ts,
                    "end_ns": te,
                    "blocking": bool(tool.get("blocking", True)),
                    "status": str(tool.get("status", "ok")),
                    "dispatched": bool(tool.get("dispatched", True)),
                }
            )

        clean_events: list[dict[str, Any]] = []
        for ev in raw_events:
            es = max(env_start_ns, min(env_end_ns, int(ev["start_ns"])))
            ee = max(es, min(env_end_ns, int(ev["end_ns"])))
            clean_events.append(
                {
                    "label": str(ev.get("label") or "stage"),
                    "category": str(ev.get("category") or "stage"),
                    "start_ns": es,
                    "end_ns": ee,
                }
            )

        # Grading & Completion-Level SLO Calculation
        grade_status = str(gres.get("grade_status", "ungraded")) if gres else "ungraded"
        score_val = float(gres["score"]) if (gres and gres.get("score") is not None) else None
        passed = bool(gres is not None and gres.get("passed") is True and online_status == "completed")
        combined_err = online_error or (gres.get("error") if gres else None)

        # T_load = ((submitted_ns - planned_ns) + task_start_hold_ns + (agent_end_ns - agent_start_ns)) / 1e9
        gw_ts_rec = gw_task_start_by_tid.get(tid) or {}
        gw_reg_ns = gw_ts_rec.get("gateway_registered_ns")
        gw_adm_ns = gw_ts_rec.get("gateway_admitted_ns")
        task_start_hold_ns = (
            max(0, int(gw_adm_ns) - int(gw_reg_ns))
            if (gw_reg_ns is not None and gw_adm_ns is not None)
            else 0
        )
        task_start_hold_ms = task_start_hold_ns / 1e6
        dispatch_lag_ns = max(0, submitted_ns - planned_ns)
        agent_span_ns = max(0, agent_end_ns - agent_start_ns)
        # Only add task_start_hold_ns when agent_start_ns >= gateway_admitted_ns;
        # errored tasks start agent_span_ns at dispatch_start_ns, already covering the hold.
        eff_task_start_hold_ns = (
            task_start_hold_ns
            if (gw_adm_ns is not None and agent_start_ns >= int(gw_adm_ns))
            else 0
        )
        t_load_s = (dispatch_lag_ns + eff_task_start_hold_ns + agent_span_ns) / SEC_NS
        wall_online_s = max(0.0, (online_end_ns - planned_ns) / SEC_NS)
        agent_net_s = agent_span_ns / SEC_NS
        e2e_online_s = max(0.0, (online_end_ns - online_start_ns) / SEC_NS)
        dispatch_lag_ms = dispatch_lag_ns / 1e6

        slowdown = (t_load_s / row.solo_agent_s) if passed else None
        net_slowdown = (agent_net_s / row.solo_agent_s) if passed else None
        if slowdown is not None:
            raw_slowdown_by_tid[tid] = slowdown

        hold_vals_ms = [
            float(r["gateway_hold_ms"]) for r in task_obs_reqs if r.get("gateway_hold_ms") is not None
        ]
        gw_hold_total_ms = round(sum(hold_vals_ms), 4) if hold_vals_ms else 0.0
        gw_hold_max_ms = round(max(hold_vals_ms), 4) if hold_vals_ms else 0.0

        prio_badge = "URGENT" if row.priority == "urgent" else "NORMAL"
        label = f"[{prio_badge}] {row.benchmark}/{row.case_id} ({tid})"

        obs_tasks.append(
            {
                "benchmark": row.benchmark,
                "task_id": tid,
                "case_id": row.case_id,
                "priority": row.priority,
                "is_scored": row.is_scored,
                "scenario_tag": row.scenario_tag,
                "label": label,
                "start_ns": env_start_ns,
                "end_ns": env_end_ns,
                "online_start_ns": online_start_ns,
                "online_end_ns": online_end_ns,
                "agent_start_ns": safe_agent_start,
                "agent_end_ns": safe_agent_end,
                "planned_ns": planned_ns,
                "submitted_ns": submitted_ns,
                "score": score_val,
                "max_score": 1.0,
                "passed": passed,
                "grade_status": grade_status,
                "status": online_status if passed or online_status != "completed" else "failed_grade",
                "solo_agent_s": row.solo_agent_s,
                "t_load_s": round(t_load_s, 6),
                "wall_online_s": round(wall_online_s, 6),
                "task_start_hold_ms": round(task_start_hold_ms, 4),
                "slowdown": round(slowdown, 6) if slowdown is not None else None,
                "net_slowdown": round(net_slowdown, 6) if net_slowdown is not None else None,
                "tools": clean_tools,
                "tools_complete": tools_complete,
                "agent_exclusions": [],
                "gates": [],
                "events": clean_events,
                "gateway_hold_spans": gateway_hold_spans,
            }
        )
        obs_requests.extend(task_obs_reqs)

        kappa_flags = {
            f"slo_met_k{str(k).replace('.', '_')}": bool(passed and slowdown is not None and slowdown <= k)
            for k in kappa_thresholds
        }
        task_eval_rows.append(
            {
                "seq_id": row.seq_id,
                "run_task_id": tid,
                "scenario_tag": row.scenario_tag,
                "benchmark": row.benchmark,
                "case_id": row.case_id,
                "priority": row.priority,
                "is_scored": row.is_scored,
                "offset_s": row.offset_s,
                "planned_ns": planned_ns,
                "submitted_ns": submitted_ns,
                "online_start_ns": online_start_ns,
                "online_end_ns": online_end_ns,
                "solo_agent_s": row.solo_agent_s,
                "t_load_s": round(t_load_s, 6),
                "wall_online_s": round(wall_online_s, 6),
                "agent_s": round(agent_net_s, 6),
                "e2e_online_s": round(e2e_online_s, 6),
                "dispatch_lag_ms": round(dispatch_lag_ms, 4),
                "task_start_hold_ms": round(task_start_hold_ms, 4),
                "slowdown": round(slowdown, 6) if slowdown is not None else None,
                "net_slowdown": round(net_slowdown, 6) if net_slowdown is not None else None,
                "online_status": online_status,
                "grade_status": grade_status,
                "score": score_val,
                "passed": passed,
                **kappa_flags,
                "llm_calls": len(task_obs_reqs),
                "input_tokens": sum(r["input_tokens"] or 0 for r in task_obs_reqs),
                "output_tokens": sum(r["output_tokens"] or 0 for r in task_obs_reqs),
                "tool_calls": len(clean_tools),
                "gateway_hold_total_ms": gw_hold_total_ms,
                "gateway_hold_max_ms": gw_hold_max_ms,
                "error": combined_err,
            }
        )

    # Worker family/task width statistics (using resolved owner_by_rid)
    distinct_family_width: Counter[int] = Counter()
    distinct_task_width: Counter[int] = Counter()
    largest_task_step: dict[str, Any] | None = None
    largest_family_step: dict[str, Any] | None = None
    unattributed_worker_ids: set[str] = set()

    for idx, step in enumerate(worker_steps_raw, start=1):
        tokens_map = step.get("tokens_by_request", {})
        prefill_map = step.get("prefill_by_request", {})
        step_tasks: set[tuple[str, str]] = set()
        for internal_id in tokens_map:
            rid = _strip_worker_id(internal_id, known_req_ids | used_request_ids)
            owner = owner_by_rid.get(rid)
            if owner is not None:
                step_tasks.add(owner)
            else:
                unattributed_worker_ids.add(rid)
        distinct_task_width[len(step_tasks)] += 1
        families = sorted({fam for fam, _ in step_tasks})
        distinct_family_width[len(families)] += 1
        if largest_task_step is None or len(step_tasks) > largest_task_step["count"]:
            largest_task_step = {
                "step": idx,
                "count": len(step_tasks),
                "before_ns": step["before_ns"],
                "at_ns": step["at_ns"],
                "tasks": [{"benchmark": fam, "run_task_id": rtid} for fam, rtid in sorted(step_tasks)],
                "scheduled_tokens": sum(int(v) for v in tokens_map.values()),
                "original_prompt_positions": sum(int(v) for v in prefill_map.values()),
            }
        if largest_family_step is None or len(families) > len(largest_family_step["families"]):
            largest_family_step = {
                "step": idx,
                "before_ns": step["before_ns"],
                "at_ns": step["at_ns"],
                "families": families,
                "scheduled_tokens": sum(int(v) for v in tokens_map.values()),
                "original_prompt_positions": sum(int(v) for v in prefill_map.values()),
            }

    # 4-Way Reconciliation & Prometheus Counter Conservation
    gw_http200_ids = {
        str(r["request_id"])
        for r in gw_reqs_raw
        if r.get("http_status") == 200 and r.get("request_id")
    }
    vllm_http200_ids = {
        str(r["request_id"])
        for r in vllm_http_raw
        if r.get("http_status") == 200 and r.get("request_id")
    }
    http200_with_output = {
        rid
        for rid in vllm_http200_ids
        if ((vllm_by_req_id[rid].get("usage") or {}).get("completion_tokens") or 0) > 0
    }

    dev_engine = str(run_device.get("engine") or "vllm")
    dev_caps = run_device.get("capabilities") or {}
    require_worker_steps = bool(dev_caps.get("has_worker_steps", True))
    require_exact_prom = bool(dev_caps.get("has_exact_prom_counters", dev_engine == "vllm"))
    has_worker_preemption_events = bool(
        dev_caps.get("has_worker_preemption_events", dev_engine == "vllm")
    )

    three_way_id_match = (
        client_ok_ids == gw_http200_ids == vllm_http200_ids
        and not duplicate_vllm_ids
        and not duplicate_gateway_ids
        and not client_id_mismatches
    )
    if require_worker_steps:
        four_way_id_match = three_way_id_match and http200_with_output.issubset(worker_all_ids)
        exact_worker_set_match = (
            (worker_all_ids == vllm_http200_ids)
            if not incomplete_requests
            else http200_with_output.issubset(worker_all_ids)
        )
        audit_mode = "4-way"
    else:
        four_way_id_match = three_way_id_match
        exact_worker_set_match = True
        audit_mode = "3-way"

    prom_initial_path = root / FILE_METRICS_INITIAL_PROM
    prom_final_path = root / FILE_METRICS_FINAL_PROM
    counter_deltas: dict[str, float] = {}
    verified_reference: dict[str, int] = {
        "prompt_tokens_total": sum(
            int((vllm_by_req_id[rid].get("usage") or {}).get("prompt_tokens", 0))
            for rid in vllm_http200_ids
        ),
        "generation_tokens_total": sum(
            int((vllm_by_req_id[rid].get("usage") or {}).get("completion_tokens", 0))
            for rid in vllm_http200_ids
        ),
        "request_success_total": len(vllm_http200_ids),
        "prompt_tokens_local_compute_total": sum(
            worker_first_admit.get(rid, 0) for rid in vllm_http200_ids
        ),
    }
    prometheus_counter_match: bool | None = None
    if prom_initial_path.is_file() and prom_final_path.is_file():
        init_vals = values_from_metrics(prom_initial_path.read_text(encoding="utf-8"), engine=dev_engine)
        final_vals = values_from_metrics(prom_final_path.read_text(encoding="utf-8"), engine=dev_engine)
        counter_deltas = compute_prometheus_deltas(init_vals, final_vals)
        if require_exact_prom:
            prometheus_counter_match = all(
                counter_deltas.get(k) == float(v) for k, v in verified_reference.items()
            )

    non_empty_requests_ok = bool(len(rows) == 0 or allow_empty_requests or len(vllm_http200_ids) > 0)
    known_incomplete_ids: set[str] = {
        str(r["request_id"]) for r in incomplete_requests if r.get("request_id")
    }
    for rec in gw_reqs_raw:
        if rec.get("http_status") != 200 and rec.get("request_id"):
            known_incomplete_ids.add(str(rec["request_id"]))
    for rec in vllm_http_raw:
        if rec.get("http_status") != 200 and rec.get("request_id"):
            known_incomplete_ids.add(str(rec["request_id"]))
    for ores in online_by_id.values():
        for creq in ores.get("requests", []):
            if creq.get("status") != "completed" and creq.get("request_id"):
                known_incomplete_ids.add(str(creq["request_id"]))
    unexplained_worker_ids = sorted(unattributed_worker_ids - known_incomplete_ids)
    prom_ok = (prometheus_counter_match is True) if require_exact_prom else (prometheus_counter_match in (True, None))

    audit_passed = bool(
        non_empty_requests_ok
        and not missing_online_result_tasks
        and not client_id_mismatches
        and four_way_id_match
        and exact_worker_set_match
        and not token_mismatches
        and not privacy_violations
        and not monotonic_violations
        and not worker_anomalies
        and not unexplained_worker_ids
        and prom_ok
    )

    audit_report = {
        "audit_passed": audit_passed,
        "engine": dev_engine,
        "audit_mode": audit_mode,
        "three_way_id_match_http200": three_way_id_match,
        "privacy_boundary_verified": len(privacy_violations) == 0,
        "privacy_violations": privacy_violations,
        "four_way_id_match_http200": four_way_id_match,
        "exact_worker_set_match": exact_worker_set_match,
        "token_usage_match_http200": len(token_mismatches) == 0,
        "token_mismatches": token_mismatches,
        "prometheus_counter_match": prometheus_counter_match,
        "tasks_total": len(rows),
        "requests_client_http200": len(client_ok_ids),
        "requests_gateway_http200": len(gw_http200_ids),
        "requests_vllm_http200": len(vllm_http200_ids),
        "requests_worker_observed": len(worker_all_ids),
        "incomplete_or_failed_requests": incomplete_requests,
        "unattributed_worker_request_ids": sorted(unattributed_worker_ids),
        "unexplained_worker_request_ids": unexplained_worker_ids,
        "non_empty_requests_ok": non_empty_requests_ok,
        "missing_online_result_tasks": sorted(missing_online_result_tasks),
        "id_backfilled_request_count": len(id_backfilled_requests),
        "id_backfilled_requests": id_backfilled_requests,
        "client_id_mismatches": client_id_mismatches,
        "duplicate_vllm_request_ids": sorted(set(duplicate_vllm_ids)),
        "duplicate_gateway_request_ids": sorted(set(duplicate_gateway_ids)),
        "worker_steps": len(worker_steps_raw),
        "batch_width": {str(k): v for k, v in sorted(batch_widths.items())},
        "distinct_family_width": {str(k): v for k, v in sorted(distinct_family_width.items())},
        "distinct_task_width": {str(k): v for k, v in sorted(distinct_task_width.items())},
        "first_maximum_task_step": largest_task_step,
        "first_maximum_family_step": largest_family_step,
        "raw_original_prompt_positions": prompt_positions_total,
        "worker_scheduled_output_positions": scheduled_positions_total - prompt_positions_total,
        "prompt_positions_minus_first_admission_local_compute": prompt_positions_total - sum(worker_first_admit.values()),
        "worker_scheduling_events": {
            "nonempty_steps_with_flags": event_steps if has_worker_preemption_events else 0,
            "resumed_req_ids_reported": resumed_obs if (event_steps and has_worker_preemption_events) else None,
            "preempted_req_ids_reported": preempted_obs if (event_steps and has_worker_preemption_events) else None,
        },
        "counter_deltas": counter_deltas,
        "verified_counter_values": verified_reference,
        "monotonic_chain_violations": monotonic_violations,
        "worker_anomalies": worker_anomalies,
    }
    atomic_write_json(root / FILE_DATA_AUDIT_JSON, audit_report)

    # Write agent-observations.json
    title = run_config.get("title") or f"Agent Serving Benchmark — {root.name}"
    observations = {
        "title": title,
        "schedule_origin_ns": origin_ns,
        "tasks": obs_tasks,
        "requests": obs_requests,
    }
    atomic_write_json(root / FILE_OBSERVATIONS_JSON, observations)

    # Active Serving Window & 1-Second Backlog Time Series
    max_online_end_ns = max(
        (int(t["online_end_ns"]) for t in task_eval_rows),
        default=int(run_end.get("monotonic_ns", origin_ns + SEC_NS)),
    )
    serving_duration_s = max(1e-6, (max_online_end_ns - origin_ns) / SEC_NS)
    serving_duration_min = serving_duration_s / 60.0

    scored_rows = [t for t in task_eval_rows if t["is_scored"] == 1]
    if scored_rows:
        scored_start_ns = min(int(t["planned_ns"]) for t in scored_rows)
        scored_end_ns = max(int(t["online_end_ns"]) for t in scored_rows)
        scored_window_s = max(1e-6, (scored_end_ns - scored_start_ns) / SEC_NS)
    else:
        scored_window_s = serving_duration_s

    total_seconds = max(1, int(math.ceil(serving_duration_s)))
    backlog_timeline: list[dict[str, int]] = []
    normal_backlog_vals: list[float] = []
    urgent_backlog_vals: list[float] = []
    total_backlog_vals: list[float] = []

    for sec in range(total_seconds + 1):
        probe_ns = origin_ns + sec * SEC_NS
        if probe_ns > max_online_end_ns and sec > 0:
            break
        n_active = sum(
            1
            for t in scored_rows
            if t["priority"] == "normal" and int(t["planned_ns"]) <= probe_ns < int(t["online_end_ns"])
        )
        u_active = sum(
            1
            for t in scored_rows
            if t["priority"] == "urgent" and int(t["planned_ns"]) <= probe_ns < int(t["online_end_ns"])
        )
        all_active = sum(
            1 for t in task_eval_rows if int(t["planned_ns"]) <= probe_ns < int(t["online_end_ns"])
        )
        backlog_timeline.append(
            {"second": sec, "normal": n_active, "urgent": u_active, "total": all_active}
        )
        normal_backlog_vals.append(float(n_active))
        urgent_backlog_vals.append(float(u_active))
        total_backlog_vals.append(float(all_active))

    # Urgent Completion-Level SLO Metrics (is_scored == 1)
    urgent_scored = [t for t in scored_rows if t["priority"] == "urgent"]
    urgent_passed = [t for t in urgent_scored if t["passed"]]
    n_urgent = len(urgent_scored)
    n_urgent_passed = len(urgent_passed)
    n_urgent_failed = n_urgent - n_urgent_passed

    slo_attainment: dict[str, float | None] = {}
    slo_attainment_details: list[dict[str, Any]] = []
    for kappa in kappa_thresholds:
        k_key = f"{kappa:g}" if "." in f"{kappa}" else f"{kappa:.1f}"
        met_count = sum(
            1
            for t in urgent_scored
            if t["passed"]
            and raw_slowdown_by_tid.get(t["run_task_id"]) is not None
            and raw_slowdown_by_tid[t["run_task_id"]] <= kappa
        )
        rate = round(met_count / n_urgent, 6) if n_urgent > 0 else None
        slo_attainment[k_key] = rate
        slo_attainment_details.append(
            {
                "kappa": kappa,
                "met_count": met_count,
                "arrived_urgent_count": n_urgent,
                "unmet_count": n_urgent - met_count,
                "attainment_rate": rate,
            }
        )

    urgent_req_holds = [
        float(r["gateway_hold_ms"])
        for r in obs_requests
        if r.get("gateway_hold_ms") is not None
        and any(ut["run_task_id"] == r["task_id"] for ut in urgent_scored)
    ]
    normal_req_holds = [
        float(r["gateway_hold_ms"])
        for r in obs_requests
        if r.get("gateway_hold_ms") is not None
        and any(nt["run_task_id"] == r["task_id"] for nt in scored_rows if nt["priority"] == "normal")
    ]

    urgent_metrics = {
        "arrived_count": n_urgent,
        "passed_count": n_urgent_passed,
        "failed_count": n_urgent_failed,
        "failure_rate": round(n_urgent_failed / n_urgent, 6) if n_urgent > 0 else None,
        "slo_attainment_by_kappa": slo_attainment,
        "slo_attainment_details": slo_attainment_details,
        "t_load_s": summarize_distribution([float(t["t_load_s"]) for t in urgent_passed]),
        "t_load_s_all_arrived": summarize_distribution([float(t["t_load_s"]) for t in urgent_scored]),
        "wall_online_s": summarize_distribution([float(t["wall_online_s"]) for t in urgent_passed]),
        "wall_online_s_all_arrived": summarize_distribution([float(t["wall_online_s"]) for t in urgent_scored]),
        "slowdown": summarize_distribution(
            [float(t["slowdown"]) for t in urgent_passed if t["slowdown"] is not None]
        ),
        "net_agent_slowdown": summarize_distribution(
            [float(t["net_slowdown"]) for t in urgent_passed if t["net_slowdown"] is not None]
        ),
        "gateway_hold_task_total_ms": summarize_distribution(
            [float(t["gateway_hold_total_ms"]) for t in urgent_scored]
        ),
        "gateway_hold_per_request_ms": summarize_distribution(urgent_req_holds),
    }

    # Normal Goodput, Slowdown & Backlog Metrics (is_scored == 1)
    normal_scored = [t for t in scored_rows if t["priority"] == "normal"]
    normal_completed = [t for t in normal_scored if t["online_status"] == "completed"]
    normal_passed = [t for t in normal_scored if t["passed"]]
    n_normal = len(normal_scored)
    n_normal_passed = len(normal_passed)
    n_normal_failed = n_normal - n_normal_passed

    scored_window_min = max(1e-6, scored_window_s / 60.0)
    normal_metrics = {
        "arrived_count": n_normal,
        "completed_count": len(normal_completed),
        "passed_count": n_normal_passed,
        "failed_count": n_normal_failed,
        "failure_rate": round(n_normal_failed / n_normal, 6) if n_normal > 0 else None,
        "goodput_tasks_per_min": round(n_normal_passed / serving_duration_min, 6),
        "scored_goodput_tasks_per_min": round(n_normal_passed / scored_window_min, 6),
        "completion_throughput_tasks_per_min": round(len(normal_completed) / serving_duration_min, 6),
        "scored_completion_throughput_tasks_per_min": round(len(normal_completed) / scored_window_min, 6),
        "t_load_s": summarize_distribution([float(t["t_load_s"]) for t in normal_passed]),
        "wall_online_s": summarize_distribution([float(t["wall_online_s"]) for t in normal_passed]),
        "slowdown": summarize_distribution(
            [float(t["slowdown"]) for t in normal_passed if t["slowdown"] is not None]
        ),
        "net_agent_slowdown": summarize_distribution(
            [float(t["net_slowdown"]) for t in normal_passed if t["net_slowdown"] is not None]
        ),
        "gateway_hold_task_total_ms": summarize_distribution(
            [float(t["gateway_hold_total_ms"]) for t in normal_scored]
        ),
        "gateway_hold_per_request_ms": summarize_distribution(normal_req_holds),
        "backlog_1s": {
            "peak": int(max(normal_backlog_vals)) if normal_backlog_vals else 0,
            "mean": round(sum(normal_backlog_vals) / len(normal_backlog_vals), 4) if normal_backlog_vals else 0.0,
            "p95": nearest_rank_quantile(normal_backlog_vals, 0.95),
        },
    }

    # Per-benchmark breakdown & U1-U4 probe batch breakdown
    by_benchmark: dict[str, dict[str, Any]] = {}
    for fam in sorted({t["benchmark"] for t in task_eval_rows}):
        fam_rows = [t for t in task_eval_rows if t["benchmark"] == fam]
        fam_passed = [t for t in fam_rows if t["passed"]]
        by_benchmark[fam] = {
            "arrived": len(fam_rows),
            "passed": len(fam_passed),
            "pass_rate": round(len(fam_passed) / len(fam_rows), 6) if fam_rows else None,
            "slowdown_p50": nearest_rank_quantile(
                [float(t["slowdown"]) for t in fam_passed if t["slowdown"] is not None], 0.50
            ),
            "slowdown_p95": nearest_rank_quantile(
                [float(t["slowdown"]) for t in fam_passed if t["slowdown"] is not None], 0.95
            ),
        }

    probe_batch = [
        {
            "scenario_tag": t["scenario_tag"],
            "run_task_id": t["run_task_id"],
            "benchmark": t["benchmark"],
            "case_id": t["case_id"],
            "priority": t["priority"],
            "offset_s": t["offset_s"],
            "solo_agent_s": t["solo_agent_s"],
            "t_load_s": t["t_load_s"],
            "wall_online_s": t["wall_online_s"],
            "slowdown": t["slowdown"],
            "passed": t["passed"],
        }
        for t in task_eval_rows
        if any(str(t["scenario_tag"]).endswith(f":{u}") for u in ("U1", "U2", "U3", "U4", "U5"))
    ]

    slo_report = {
        "run_dir": str(root),
        "policy": run_config.get("policy_spec", "noop"),
        "scenario": run_config.get("scenario"),
        "engine_kv_capacity": kv_cap_meta,
        "batch_mode": run_config.get("batch_mode"),
        "serving_window_s": round(serving_duration_s, 6),
        "serving_window_min": round(serving_duration_min, 6),
        "scored_window_s": round(scored_window_s, 6),
        "scored_window_min": round(scored_window_min, 6),
        "audit_passed": audit_passed,
        "total_tasks": len(task_eval_rows),
        "scored_tasks": len(scored_rows),
        "total_passed_tasks": sum(1 for t in task_eval_rows if t["passed"]),
        "overall_goodput_tasks_per_min": round(
            sum(1 for t in scored_rows if t["passed"]) / serving_duration_min, 6
        ),
        "overall_scored_goodput_tasks_per_min": round(
            sum(1 for t in scored_rows if t["passed"]) / scored_window_min, 6
        ),
        "urgent": urgent_metrics,
        "normal": normal_metrics,
        "backlog_1s": {
            "normal_peak": int(max(normal_backlog_vals)) if normal_backlog_vals else 0,
            "normal_mean": round(sum(normal_backlog_vals) / len(normal_backlog_vals), 4) if normal_backlog_vals else 0.0,
            "urgent_peak": int(max(urgent_backlog_vals)) if urgent_backlog_vals else 0,
            "urgent_mean": round(sum(urgent_backlog_vals) / len(urgent_backlog_vals), 4) if urgent_backlog_vals else 0.0,
            "total_peak": int(max(total_backlog_vals)) if total_backlog_vals else 0,
            "total_mean": round(sum(total_backlog_vals) / len(total_backlog_vals), 4) if total_backlog_vals else 0.0,
            "timeline": backlog_timeline,
        },
        "by_benchmark": by_benchmark,
        "probe_batch_tasks": probe_batch,
        "tasks": task_eval_rows,
    }
    atomic_write_json(root / FILE_SLO_REPORT_JSON, slo_report)

    # Write benchmark-tasks.csv
    csv_path = root / "benchmark-tasks.csv"
    if task_eval_rows:
        fieldnames = list(task_eval_rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(task_eval_rows)

    # Write SUMMARY.md
    summary_md = _build_summary_markdown(slo_report, audit_report, kappa_thresholds)
    (root / "SUMMARY.md").write_text(summary_md, encoding="utf-8")

    return slo_report


def _build_summary_markdown(
    slo: dict[str, Any],
    audit: dict[str, Any],
    kappa_thresholds: tuple[float, ...],
) -> str:
    u = slo["urgent"]
    n = slo["normal"]
    u_sd = u["slowdown"]
    u_tl = u["t_load_s"]
    n_sd = n["slowdown"]
    n_tl = n["t_load_s"]
    bl = slo["backlog_1s"]

    lines: list[str] = [
        f"# Agent Serving Benchmark Summary — `{Path(slo['run_dir']).name}`",
        "",
        "## 1. Run Overview & 4-Way Audit",
        "",
        f"- **Policy**: `{slo.get('policy')}` | **Scenario**: `{slo.get('scenario') or 'custom'}` | **Batch Mode**: `{slo.get('batch_mode') or 'n/a'}`",
        f"- **Active Serving Window**: `{slo['serving_window_s']:.2f} s` (`{slo['serving_window_min']:.3f} min`)",
        *(
            [
                f"- **KV Cache Pool (`{slo['engine_kv_capacity'].get('kv_cache_mode') or 'auto'}`)**: "
                f"`{slo['engine_kv_capacity']['kv_cache_gib']:.2f} GiB` / "
                f"`{slo['engine_kv_capacity']['kv_cache_tokens']:,} tokens`"
            ]
            if (
                slo.get("engine_kv_capacity")
                and slo["engine_kv_capacity"].get("kv_cache_gib") is not None
                and slo["engine_kv_capacity"].get("kv_cache_tokens") is not None
            )
            else []
        ),
        f"- **Tasks**: `{slo['total_passed_tasks']} / {slo['total_tasks']}` passed (`{slo['scored_tasks']}` scored)",
        f"- **4-Way Trace Audit (`data-path-audit.json`)**: **{'PASSED' if audit['audit_passed'] else 'WARN/FAILED'}** "
        f"(HTTP-200 IDs: Client={audit['requests_client_http200']}, Gateway={audit['requests_gateway_http200']}, "
        f"vLLM={audit['requests_vllm_http200']}, WorkerSteps={audit['worker_steps']}, "
        f"PrivacyVerified={audit['privacy_boundary_verified']}, PromMatch={audit['prometheus_counter_match']})",
        "",
        "## 2. Urgent Tasks — Completion SLO Attainment & Tail Slowdown (`is_scored == 1`)",
        "",
        f"- **Arrived / Passed / Failed**: `{u['arrived_count']}` / `{u['passed_count']}` / `{u['failed_count']}` "
        f"(Failure rate: `{_fmt_pct(u['failure_rate'])}` — failed/timed-out count as **unmet** in SLO denominator)",
        "",
        "| Threshold κ | Met Tasks | Total Urgent | SLO Attainment Rate |",
        "|---:|---:|---:|---:|",
    ]
    for item in u["slo_attainment_details"]:
        lines.append(
            f"| `{item['kappa']:.1f}x` | {item['met_count']} | {item['arrived_urgent_count']} | **{_fmt_pct(item['attainment_rate'])}** |"
        )

    lines.extend(
        [
            "",
            "| Urgent Metric (Passed Tasks) | Count | Mean | P50 | P95 | **P99** | Max |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| **Online Response Time $T_{{\\text{{load}}}}$ (s)** | {u_tl['count']} | {_fmt_num(u_tl['mean'])} | {_fmt_num(u_tl['p50'])} | {_fmt_num(u_tl['p95'])} | **{_fmt_num(u_tl['p99'])}** | {_fmt_num(u_tl['max'])} |",
            f"| **Task Slowdown ($T_{{\\text{{load}}}} / T_{{\\text{{solo}}}}$)** | {u_sd['count']} | {_fmt_num(u_sd['mean'])} | {_fmt_num(u_sd['p50'])} | {_fmt_num(u_sd['p95'])} | **{_fmt_num(u_sd['p99'])}** | {_fmt_num(u_sd['max'])} |",
            f"| **Net Agent Slowdown ($T_{{\\text{{agent}}}} / T_{{\\text{{solo}}}}$)** | {u['net_agent_slowdown']['count']} | {_fmt_num(u['net_agent_slowdown']['mean'])} | {_fmt_num(u['net_agent_slowdown']['p50'])} | {_fmt_num(u['net_agent_slowdown']['p95'])} | **{_fmt_num(u['net_agent_slowdown']['p99'])}** | {_fmt_num(u['net_agent_slowdown']['max'])} |",
            "",
            "## 3. Normal Tasks — Goodput, Slowdown & In-Flight Backlog (`is_scored == 1`)",
            "",
            f"- **Task Goodput (Passed Normal)**: **`{n['goodput_tasks_per_min']:.3f} tasks/min`** (`{n['passed_count']} / {n['arrived_count']}` passed, Failure rate: `{_fmt_pct(n['failure_rate'])}`)",
            f"- **Total Completion Throughput**: `{n['completion_throughput_tasks_per_min']:.3f} tasks/min`",
            f"- **Normal Active Backlog (1s sampling)**: Peak `{bl['normal_peak']}` tasks, Mean `{bl['normal_mean']:.2f}` tasks (Total Urgent+Normal Peak `{bl['total_peak']}`, Mean `{bl['total_mean']:.2f}`)",
            "",
            "| Normal Metric (Passed Tasks) | Count | Mean | P50 | **P95** | P99 | Max |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| **Online Response Time $T_{{\\text{{load}}}}$ (s)** | {n_tl['count']} | {_fmt_num(n_tl['mean'])} | {_fmt_num(n_tl['p50'])} | **{_fmt_num(n_tl['p95'])}** | {_fmt_num(n_tl['p99'])} | {_fmt_num(n_tl['max'])} |",
            f"| **Task Slowdown ($T_{{\\text{{load}}}} / T_{{\\text{{solo}}}}$)** | {n_sd['count']} | {_fmt_num(n_sd['mean'])} | {_fmt_num(n_sd['p50'])} | **{_fmt_num(n_sd['p95'])}** | {_fmt_num(n_sd['p99'])} | {_fmt_num(n_sd['max'])} |",
            "",
        ]
    )

    if slo.get("probe_batch_tasks"):
        lines.extend(
            [
                "## 4. Common Probe Batch (`U1–U4`)",
                "",
                "| Tag | Task ID | Benchmark / Case | Priority | Offset (s) | Solo (s) | $T_{\\text{load}}$ (s) | Slowdown | Passed |",
                "|---|---|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for p in slo["probe_batch_tasks"]:
            lines.append(
                f"| `{p['scenario_tag']}` | `{p['run_task_id']}` | `{p['benchmark']}:{p['case_id']}` | `{p['priority'].upper()}` | "
                f"{p['offset_s']:.2f} | {p['solo_agent_s']:.2f} | {p['t_load_s']:.2f} | {_fmt_num(p['slowdown'])} | {'YES' if p['passed'] else 'NO'} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 5. Per-Task Breakdown",
            "",
            "| Seq | Run Task ID | Priority | Benchmark / Case | Offset (s) | Solo (s) | $T_{\\text{load}}$ (s) | Slowdown | Passed | GW Hold (ms) |",
            "|---:|---|---|---|---:|---:|---:|---:|---|---:|",
        ]
    )
    for t in slo["tasks"]:
        lines.append(
            f"| {t['seq_id']} | `{t['run_task_id']}` | `{t['priority'].upper()}` | `{t['benchmark']}:{t['case_id']}` | "
            f"{t['offset_s']:.2f} | {t['solo_agent_s']:.2f} | {t['t_load_s']:.2f} | {_fmt_num(t['slowdown'])} | "
            f"{'YES' if t['passed'] else 'NO'} | {t['gateway_hold_total_ms']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)
