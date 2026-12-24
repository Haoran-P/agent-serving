"""Full 175-Task Live Qwen Evaluation & Solo Calibration Driver for TAC (`bench.plugins.tac_plugin`).

Topology:
  - 1 Dedicated Multimodal `TACJudgeServer` (`Qwen3.6-35B-A3B` with vision encoder enabled) for offline Stage 3 grading.
  - Up to 4 Dedicated Single-GPU 3-Layer SUT Shards (`EngineManager`: Layer 2 `Gateway` + Layer 3 `vLLM` with
    `VLLM_SERVER_DEV_MODE=1` and `POST /reset_prefix_cache` before every task).
  - Shard 0 executes shared `gitlab` / `plane` tasks sequentially (`concurrency_safe=False`) and steals from the
    isolated queue once `shared_queue` is empty.
  - Shards 1..N-1 execute per-slot isolated / service-free tasks (`concurrency_safe=True`) and release their GPUs
    immediately once `isolated_queue` drains.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from bench.contracts import (
    DEFAULT_MODEL_ID,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_VLLM_HTTP_JSONL,
    ROUTE_TASK_END,
    ROUTE_TASK_START,
    TaskEndPayload,
    TaskStartPayload,
    atomic_write_json,
)
from bench.harness.engine_manager import EngineManager, query_gpus
from bench.plugins._tac_judge import build_verified_ssl_context, resolve_external_judge_proxy
from bench.plugins.tac_plugin import (
    TACJudgeServer,
    TACPlugin,
    list_tac_inventory,
    resolve_judge_config,
    stop_tac_judge_server,
    stop_tac_shared_services,
)

from bench.replay.trajectory_loader import audit_single_task_traces

SEC_NS = 1_000_000_000

# Tiny 1x1 white PNG for multimodal Judge startup canary check
_TINY_PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _http_post_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 30.0,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    hdrs = {"Content-Type": "application/json", **(extra_headers or {})}
    req = urllib.request.Request(
        url,
        data=body,
        headers=hdrs,
        method="POST",
    )
    ext_proxy = resolve_external_judge_proxy(url)
    handlers = [urllib.request.ProxyHandler({"http": ext_proxy, "https": ext_proxy} if ext_proxy else {})]
    if url.startswith("https://"):
        handlers.append(urllib.request.HTTPSHandler(context=build_verified_ssl_context()))
    opener = urllib.request.build_opener(*handlers)
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        try:
            text = exc.read().decode("utf-8", errors="replace")
            return int(exc.code), text
        finally:
            exc.close()


def _verify_judge_canary(judge_cfg: dict[str, str], out_path: Path) -> dict[str, Any]:
    """Verify both text and multimodal `image_url` inference on the configured TAC Judge endpoint."""
    base_url = judge_cfg["base_url"].rstrip("/")
    raw_model = judge_cfg["model"]
    wire_model = raw_model.split("/", 1)[1] if raw_model.startswith("openai/") else raw_model
    api_key = judge_cfg["api_key"]
    auth_hdr = {"Authorization": f"Bearer {api_key}"} if api_key and api_key != "EMPTY" else {}
    is_local = any(h in base_url for h in ("127.0.0.1", "localhost", "::1"))

    text_payload: dict[str, Any] = {
        "model": wire_model,
        "messages": [{"role": "user", "content": "Reply with the single word READY."}],
        "temperature": 0,
    }
    if is_local:
        text_payload["max_tokens"] = 16
        text_payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        text_payload["max_tokens"] = 512

    text_status, text_raw = _http_post_json(
        f"{base_url}/chat/completions",
        text_payload,
        timeout_s=60.0,
        extra_headers=auth_hdr,
    )
    if text_status != 200:
        raise RuntimeError(f"Judge text canary failed with HTTP {text_status}: {text_raw[:400]}")
    text_reply = (json.loads(text_raw)["choices"][0]["message"].get("content") or "").strip()
    if not text_reply:
        raise RuntimeError("Judge text canary returned empty message content")

    mm_payload: dict[str, Any] = {
        "model": wire_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Is an image attached? Reply YES."},
                    {"type": "image_url", "image_url": {"url": _TINY_PNG_DATA_URL}},
                ],
            }
        ],
        "temperature": 0,
    }
    if is_local:
        mm_payload["max_tokens"] = 16
        mm_payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        mm_payload["max_tokens"] = 512

    mm_status, mm_raw = _http_post_json(
        f"{base_url}/chat/completions",
        mm_payload,
        timeout_s=90.0,
        extra_headers=auth_hdr,
    )
    if mm_status != 200:
        raise RuntimeError(f"Judge multimodal image_url canary failed with HTTP {mm_status}: {mm_raw[:400]}")
    mm_reply = (json.loads(mm_raw)["choices"][0]["message"].get("content") or "").strip()
    if not mm_reply:
        raise RuntimeError("Judge multimodal image_url canary returned empty message content")

    summary = {
        "verified_at": _utc_now(),
        "base_url": base_url,
        "model": raw_model,
        "text_status": text_status,
        "text_reply": text_reply.strip(),
        "multimodal_status": mm_status,
        "multimodal_reply": mm_reply.strip(),
    }
    atomic_write_json(out_path, summary)
    return summary


def _read_jsonl_tail(path: Path, byte_offset: int = 0) -> tuple[list[dict[str, Any]], int]:
    if not path.is_file():
        return [], 0
    with path.open("rb") as f:
        f.seek(byte_offset)
        chunk = f.read()
        new_offset = f.tell()
    rows: list[dict[str, Any]] = []
    for raw_line in chunk.decode("utf-8", errors="replace").splitlines():
        s = raw_line.strip()
        if s:
            try:
                rows.append(json.loads(s))
            except ValueError:
                pass
    return rows, new_offset


def _audit_task_traces(
    run_task_id: str,
    ores_dict: dict[str, Any],
    gw_rows: list[dict[str, Any]],
    vllm_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return audit_single_task_traces(
        run_task_id,
        ores_dict,
        gw_rows,
        vllm_rows,
        allow_empty=False,
        require_worker_ids=False,
    )


def _classify_outcome(ores_dict: dict[str, Any], gres_dict: dict[str, Any], spec: dict[str, Any]) -> str:
    if spec["mode"] == "static_skip":
        return str(spec.get("static_skip_status") or "skipped_setup")
    if gres_dict.get("grade_status") == "graded" and gres_dict.get("score") is not None:
        return "scored"
    meta = ores_dict.get("metadata") or {}
    native_st = str(meta.get("tac_native_status") or "")
    if native_st.startswith("skipped_") or native_st == "excluded_task_defect":
        return native_st
    if ores_dict.get("status") == "timeout":
        return "skipped_timeout"
    err_str = str(ores_dict.get("error") or gres_dict.get("error") or "").lower()
    if "maximum context length" in err_str or "context_length" in err_str:
        return "skipped_context"
    finish = str(meta.get("finish_reason") or "")
    if finish in ("turn_limit", "length"):
        return "skipped_limit"
    return "skipped_error"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/root/phr/agent_serving_benchmark/runs/tac-175-qwen-full"),
    )
    parser.add_argument("--task-timeout-s", type=float, default=960.0)
    parser.add_argument("--max-sut-shards", type=int, default=4)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument(
        "--only-cases",
        type=str,
        default="",
        help="Optional comma-separated subset of case_ids for targeted testing.",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    records_dir = out_dir / "records"
    tasks_work_root = out_dir / "workspaces"
    shards_root = out_dir / "shards"
    records_dir.mkdir(parents=True, exist_ok=True)
    tasks_work_root.mkdir(parents=True, exist_ok=True)
    shards_root.mkdir(parents=True, exist_ok=True)

    # Enable vLLM /reset_prefix_cache across all SUT shards
    os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    os.environ["TAC_MAX_LIVE_SLOTS"] = "12"
    os.environ["TAC_IMMEDIATE_SERIAL_GRADE"] = "1"

    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_sigterm)

    inv = list_tac_inventory()
    if args.only_cases.strip():
        wanted = [c.strip() for c in args.only_cases.split(",") if c.strip()]
        selected_specs = [inv[c] for c in wanted]
    else:
        selected_specs = [inv[k] for k in sorted(inv)]

    total_target = len(selected_specs)
    completed_records: dict[str, dict[str, Any]] = {}
    if args.resume:
        for rec_file in sorted(records_dir.glob("*.json")):
            try:
                data = json.loads(rec_file.read_text(encoding="utf-8"))
                cid = str(data.get("case_id") or "")
                if cid:
                    completed_records[cid] = data
            except Exception:
                pass

    plugin = TACPlugin()
    state_lock = threading.Lock()
    progress_jsonl = out_dir / "progress.jsonl"
    live_status_path = out_dir / "live-status.json"
    sweep_start_mono = time.monotonic()
    seq_counter = len(completed_records)

    def _next_run_task_id() -> str:
        nonlocal seq_counter
        with state_lock:
            seq_counter += 1
            return f"seq_{seq_counter:04d}"

    def _record_done(rec: dict[str, Any]) -> None:
        cid = str(rec["case_id"])
        atomic_write_json(records_dir / f"{cid}.json", rec)
        with state_lock:
            completed_records[cid] = rec
            compact = {
                "utc": _utc_now(),
                "done": len(completed_records),
                "total": total_target,
                "case_id": cid,
                "mode": rec["mode"],
                "shard_gpu": rec.get("shard_gpu"),
                "outcome": rec["outcome"],
                "score": rec["score"],
                "passed": rec["passed"],
                "solo_agent_s": rec["solo_agent_s"],
                "llm_calls": rec["llm_calls"],
                "audit_passed": rec["trace_audit"]["audit_passed"],
            }
            with progress_jsonl.open("a", encoding="utf-8") as pf:
                pf.write(json.dumps(compact, ensure_ascii=False) + "\n")

            outcomes = Counter(r["outcome"] for r in completed_records.values())
            scored_list = [r for r in completed_records.values() if r["outcome"] == "scored" and r["score"] is not None]
            full_pass = sum(1 for r in scored_list if r["passed"])
            partial = sum(1 for r in scored_list if 0.0 < float(r["score"]) < 1.0)
            zero_sc = sum(1 for r in scored_list if float(r["score"]) == 0.0)
            audit_ok = sum(1 for r in completed_records.values() if r["trace_audit"].get("audit_passed") is True)
            elapsed_min = round((time.monotonic() - sweep_start_mono) / 60.0, 2)
            atomic_write_json(
                live_status_path,
                {
                    "updated_utc": _utc_now(),
                    "elapsed_minutes": elapsed_min,
                    "completed": len(completed_records),
                    "total": total_target,
                    "remaining": total_target - len(completed_records),
                    "outcome_counts": dict(outcomes),
                    "scored_count": len(scored_list),
                    "full_score_count": full_pass,
                    "partial_score_count": partial,
                    "zero_score_count": zero_sc,
                    "trace_audit_passed_count": audit_ok,
                },
            )
            print(
                f"[{compact['done']}/{total_target}] {cid} ({rec['mode']}, gpu={rec.get('shard_gpu')}) -> "
                f"outcome={rec['outcome']} score={rec['score']} passed={rec['passed']} "
                f"solo_s={rec['solo_agent_s']} calls={rec['llm_calls']} audit={rec['trace_audit']['audit_passed']}",
                flush=True,
            )

    # 1. Process static_skip tasks immediately (zero GPU required)
    for spec in selected_specs:
        cid = spec["case_id"]
        if cid in completed_records or spec["mode"] != "static_skip":
            continue
        tid = _next_run_task_id()
        wdir = tasks_work_root / tid
        p_meta = plugin.prepare(cid, wdir)
        ores = plugin.run_online(tid, cid, "normal", wdir, "http://127.0.0.1:18110", timeout_s=30.0)
        gres = plugin.grade(tid, cid, wdir)
        plugin.cleanup(cid, wdir)
        ores_d = ores.to_dict()
        gres_d = gres.to_dict()
        _record_done(
            {
                "case_id": cid,
                "run_task_id": tid,
                "category": spec["category"],
                "mode": spec["mode"],
                "services": spec["services"],
                "concurrency_safe": spec["concurrency_safe"],
                "has_npc": spec["has_npc"],
                "needs_llm_judge": spec["needs_llm_judge"],
                "needs_vision_judge": spec["needs_vision_judge"],
                "shard_gpu": None,
                "outcome": _classify_outcome(ores_d, gres_d, spec),
                "online_status": ores.status,
                "grade_status": gres.grade_status,
                "score": gres.score,
                "passed": gres.passed,
                "raw_details": gres.details,
                "solo_agent_s": 0.0,
                "wall_online_s": 0.0,
                "prepare_s": 0.0,
                "grade_s": 0.0,
                "llm_calls": 0,
                "agent_llm_calls": 0,
                "npc_llm_calls": 0,
                "tool_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "error": gres.error or ores.error or p_meta.get("reason"),
                "trace_audit": {
                    "audit_passed": None,
                    "audit_skipped": True,
                    "audit_skip_reason": "static_skip",
                    "client_http200": 0,
                    "gateway_http200": 0,
                    "vllm_http200_matched": 0,
                    "missing_in_client": [],
                    "missing_in_gateway": [],
                    "missing_in_vllm": [],
                    "token_mismatches": [],
                },
            }
        )

    pending_runnable = [
        s for s in selected_specs if s["mode"] != "static_skip" and s["case_id"] not in completed_records
    ]
    if not pending_runnable:
        print("All selected tasks already completed!", flush=True)
        return 0

    # 2. Discover idle A800 GPUs (memory_used_mib <= 500 MiB) and resolve Judge backend
    gpus = query_gpus()
    idle_gpus = sorted(idx for idx, info in gpus.items() if int(info["memory_used_mib"]) <= 500)
    print(f"Detected idle GPUs (<=500 MiB): {idle_gpus}", flush=True)

    judge_srv: TACJudgeServer | None = None
    shards: dict[int, EngineManager] = {}

    try:
        from bench.plugins._tac_judge import _load_persisted_deepseek_judge_config

        ext_url = (os.environ.get("TAC_JUDGE_BASE_URL") or "").strip()
        persisted_ds = (
            _load_persisted_deepseek_judge_config()
            if (os.environ.get("TAC_JUDGE_PROVIDER") or "").strip().lower() != "local_qwen"
            else None
        )
        use_external_judge = bool(
            (ext_url and not any(h in ext_url for h in ("127.0.0.1", "localhost", "::1")))
            or (not ext_url and persisted_ds is not None)
        )

        if use_external_judge:
            if not idle_gpus:
                raise RuntimeError("Need at least 1 idle GPU for SUT shard")
            sut_gpus = idle_gpus[: max(1, args.max_sut_shards)]
            judge_cfg = resolve_judge_config(needs_llm_judge=True)
            print(
                f"Using external TAC Judge ({judge_cfg['base_url']}, model={judge_cfg['model']}); "
                f"SUT Shards -> GPUs {sut_gpus}",
                flush=True,
            )
            canary = _verify_judge_canary(judge_cfg, out_dir / "judge-canary.json")
            print(f"External Judge canary passed: {canary}", flush=True)
        else:
            if len(idle_gpus) < 2:
                raise RuntimeError(f"Need at least 2 idle GPUs (1 Judge + >=1 SUT shard), found: {idle_gpus}")
            judge_gpu = idle_gpus[-1]
            sut_gpus = idle_gpus[:-1][: max(1, args.max_sut_shards)]
            print(f"Assigning Local Judge Server -> GPU {judge_gpu}; SUT Shards -> GPUs {sut_gpus}", flush=True)
            judge_log_dir = out_dir / f"judge_gpu_{judge_gpu}"
            judge_srv = TACJudgeServer(
                gpu_index=judge_gpu,
                port=18620,
                max_model_len=16384,
                gpu_memory_utilization=0.92,
                log_dir=judge_log_dir,
            )
            print(f"Starting multimodal Qwen Judge Server on GPU {judge_gpu}...", flush=True)
            judge_srv.start()
            os.environ["TAC_JUDGE_BASE_URL"] = judge_srv.base_url
            os.environ["TAC_JUDGE_MODEL"] = f"openai/{DEFAULT_MODEL_ID}"
            os.environ["TAC_JUDGE_API_KEY"] = "EMPTY"
            canary = _verify_judge_canary(resolve_judge_config(needs_llm_judge=True), out_dir / "judge-canary.json")
            print(f"Local Judge canary passed: {canary}", flush=True)

        # Start Dedicated Single-GPU SUT Shards (Gateway + vLLM) in parallel
        def _start_shard(slot_idx: int, gpu_id: int) -> tuple[int, EngineManager]:
            s_dir = shards_root / f"gpu_{gpu_id}_{int(time.time())}"
            mgr = EngineManager(
                s_dir,
                gpu_index=gpu_id,
                gateway_port=18210 + slot_idx * 100,
                vllm_port=18220 + slot_idx * 100,
                policy_spec="noop",
                max_model_len=32768,
                gpu_memory_utilization=None,
                max_num_seqs=48,
                max_num_batched_tokens=8192,
                allow_port_fallback=True,
            )
            with state_lock:
                shards[gpu_id] = mgr
            mgr.start_all()
            return gpu_id, mgr

        print(f"Starting {len(sut_gpus)} single-GPU 3-Layer SUT shards on GPUs {sut_gpus}...", flush=True)
        with ThreadPoolExecutor(max_workers=len(sut_gpus), thread_name_prefix="start-sut") as boot_pool:
            futs = [boot_pool.submit(_start_shard, i, g) for i, g in enumerate(sut_gpus)]
            for fut in as_completed(futs):
                g_id, mgr = fut.result()
                print(f"SUT Shard GPU {g_id} ready: gateway={mgr.gateway_url} -> vllm={mgr.vllm_url}", flush=True)

        # Build isolated_queue (service_free -> local_worker -> extended_worker) & shared_queue (plane -> gitlab -> both)
        mode_rank = {"service_free": 0, "local_worker": 1, "extended_worker": 2}
        isolated_specs = sorted(
            [s for s in pending_runnable if s["concurrency_safe"]],
            key=lambda s: (mode_rank.get(s["mode"], 9), len(s["services"]), s["case_id"]),
        )

        def _shared_sort_key(s: dict[str, Any]) -> tuple[int, str]:
            svcs = set(s["services"])
            if "plane" in svcs and "gitlab" not in svcs:
                grp = 0
            elif "gitlab" in svcs and "plane" not in svcs:
                grp = 1
            else:
                grp = 2
            return (grp, s["case_id"])

        shared_specs = sorted(
            [s for s in pending_runnable if not s["concurrency_safe"]],
            key=_shared_sort_key,
        )

        isolated_q: queue.Queue[dict[str, Any]] = queue.Queue()
        for s in isolated_specs:
            isolated_q.put(s)

        shared_q: queue.Queue[dict[str, Any]] = queue.Queue()
        for s in shared_specs:
            shared_q.put(s)

        print(
            f"Queues populated: isolated={isolated_q.qsize()} tasks, shared(gitlab/plane)={shared_q.qsize()} tasks",
            flush=True,
        )

        def _run_single_task(mgr: EngineManager, gpu_id: int, spec: dict[str, Any]) -> None:
            cid = spec["case_id"]
            tid = _next_run_task_id()
            wdir = tasks_work_root / tid
            wdir.mkdir(parents=True, exist_ok=True)

            # Reset prefix cache on this dedicated GPU before each task!
            rst_st, rst_body = _http_post_json(f"{mgr.vllm_url}/reset_prefix_cache", None, timeout_s=30.0)
            if rst_st != 200:
                raise RuntimeError(f"/reset_prefix_cache on GPU {gpu_id} returned HTTP {rst_st}: {rst_body[:200]}")

            gw_jsonl = mgr.run_dir / FILE_GATEWAY_REQUESTS_JSONL
            vllm_jsonl = mgr.run_dir / FILE_VLLM_HTTP_JSONL
            gw_offset = gw_jsonl.stat().st_size if gw_jsonl.is_file() else 0
            vllm_offset = vllm_jsonl.stat().st_size if vllm_jsonl.is_file() else 0

            prep_t0 = time.monotonic_ns()
            prep_err: str | None = None
            ores_d: dict[str, Any] | None = None
            gres_d: dict[str, Any] | None = None

            try:
                plugin.prepare(cid, wdir)
                prep_t1 = time.monotonic_ns()

                sub_ns = time.monotonic_ns()
                start_wire = TaskStartPayload(
                    run_task_id=tid,
                    priority="normal",
                    submitted_ns=sub_ns,
                    deadline_s=None,
                    benchmark=None,
                ).to_dict()
                st_start, body_start = _http_post_json(
                    f"{mgr.gateway_url}{ROUTE_TASK_START}", start_wire, timeout_s=15.0
                )
                if st_start >= 400:
                    raise RuntimeError(f"Gateway /v1/tasks/start HTTP {st_start}: {body_start[:200]}")

                end_status = "error"
                try:
                    ores = plugin.run_online(
                        tid,
                        cid,
                        "normal",
                        wdir,
                        mgr.gateway_url,
                        timeout_s=args.task_timeout_s,
                    )
                    ores_d = ores.to_dict()
                    end_status = ores.status if ores.status in ("completed", "error", "timeout") else "error"
                finally:
                    end_wire = TaskEndPayload(
                        run_task_id=tid,
                        finished_ns=time.monotonic_ns(),
                        status=end_status,
                    ).to_dict()
                    _http_post_json(f"{mgr.gateway_url}{ROUTE_TASK_END}", end_wire, timeout_s=15.0)

                grade_t0 = time.monotonic_ns()
                gres = plugin.grade(tid, cid, wdir)
                grade_t1 = time.monotonic_ns()
                gres_d = gres.to_dict()
            except Exception as exc:
                prep_t1 = time.monotonic_ns()
                grade_t0 = grade_t1 = prep_t1
                prep_err = f"{type(exc).__name__}: {exc}"
            finally:
                try:
                    plugin.cleanup(cid, wdir)
                except Exception as clean_exc:
                    print(f"WARN cleanup error on {cid}: {clean_exc}", flush=True)

            gw_new, _ = _read_jsonl_tail(gw_jsonl, gw_offset)
            vllm_new, _ = _read_jsonl_tail(vllm_jsonl, vllm_offset)

            if ores_d is None:
                now_ns = time.monotonic_ns()
                ores_d = {
                    "run_task_id": tid,
                    "benchmark": "tac",
                    "case_id": cid,
                    "priority": "normal",
                    "status": "error",
                    "online_start_ns": prep_t1,
                    "agent_start_ns": prep_t1,
                    "agent_end_ns": now_ns,
                    "online_end_ns": now_ns,
                    "requests": [],
                    "tools": [],
                    "events": [],
                    "error": prep_err,
                    "metadata": {"tac_native_status": "skipped_setup", "agent_attempted": False},
                }
            if gres_d is None:
                gres_d = {
                    "run_task_id": tid,
                    "benchmark": "tac",
                    "case_id": cid,
                    "grade_status": "ungraded",
                    "score": None,
                    "passed": False,
                    "grade_start_ns": grade_t0,
                    "grade_end_ns": grade_t1,
                    "details": {},
                    "error": prep_err,
                }

            trace_audit = _audit_task_traces(tid, ores_d, gw_new, vllm_new)
            reqs = ores_d.get("requests", [])
            ok_reqs = [r for r in reqs if r.get("status") == "completed"]
            agent_calls = sum(1 for r in ok_reqs if r.get("role") == "agent")
            npc_calls = sum(1 for r in ok_reqs if r.get("role") == "user_simulator")
            solo_agent_s = round(
                max(0.0, (int(ores_d["agent_end_ns"]) - int(ores_d["agent_start_ns"])) / SEC_NS),
                6,
            )
            wall_online_s = round(
                max(0.0, (int(ores_d["online_end_ns"]) - int(ores_d["online_start_ns"])) / SEC_NS),
                6,
            )

            _record_done(
                {
                    "case_id": cid,
                    "run_task_id": tid,
                    "category": spec["category"],
                    "mode": spec["mode"],
                    "services": spec["services"],
                    "concurrency_safe": spec["concurrency_safe"],
                    "has_npc": spec["has_npc"],
                    "needs_llm_judge": spec["needs_llm_judge"],
                    "needs_vision_judge": spec["needs_vision_judge"],
                    "shard_gpu": gpu_id,
                    "outcome": _classify_outcome(ores_d, gres_d, spec),
                    "online_status": ores_d["status"],
                    "grade_status": gres_d["grade_status"],
                    "score": gres_d["score"],
                    "passed": bool(gres_d["passed"] and ores_d["status"] == "completed"),
                    "raw_details": gres_d.get("details") or {},
                    "solo_agent_s": solo_agent_s,
                    "wall_online_s": wall_online_s,
                    "prepare_s": round(max(0.0, (prep_t1 - prep_t0) / SEC_NS), 4),
                    "grade_s": round(max(0.0, (grade_t1 - grade_t0) / SEC_NS), 4),
                    "llm_calls": len(ok_reqs),
                    "agent_llm_calls": agent_calls,
                    "npc_llm_calls": npc_calls,
                    "tool_calls": len(ores_d.get("tools", [])),
                    "input_tokens": sum(int(r.get("input_tokens") or 0) for r in ok_reqs),
                    "output_tokens": sum(int(r.get("output_tokens") or 0) for r in ok_reqs),
                    "error": prep_err or ores_d.get("error") or gres_d.get("error"),
                    "trace_audit": trace_audit,
                }
            )

        shared_owner_gpu = sut_gpus[0]
        shared_worker_lock = threading.Lock()

        def _shard_worker(gpu_id: int) -> None:
            mgr = shards[gpu_id]
            try:
                if gpu_id == shared_owner_gpu and len(sut_gpus) > 1:
                    # Primary mission: drain shared gitlab/plane queue sequentially without contention
                    with shared_worker_lock:
                        while True:
                            try:
                                spec = shared_q.get_nowait()
                            except queue.Empty:
                                break
                            _run_single_task(mgr, gpu_id, spec)
                    # Once shared queue is empty, help drain any remaining isolated tasks!
                    while True:
                        try:
                            spec = isolated_q.get_nowait()
                        except queue.Empty:
                            break
                        _run_single_task(mgr, gpu_id, spec)
                elif len(sut_gpus) == 1:
                    for q_ref in (isolated_q, shared_q):
                        while True:
                            try:
                                spec = q_ref.get_nowait()
                            except queue.Empty:
                                break
                            _run_single_task(mgr, gpu_id, spec)
                else:
                    # Dedicated isolated shard: drain isolated_q at full speed, then release GPU early!
                    while True:
                        try:
                            spec = isolated_q.get_nowait()
                        except queue.Empty:
                            break
                        _run_single_task(mgr, gpu_id, spec)
                    # If shared_owner_gpu somehow died or hadn't started, only 1 thread may take over shared_q
                    if shared_worker_lock.acquire(blocking=False):
                        try:
                            while True:
                                try:
                                    spec = shared_q.get_nowait()
                                except queue.Empty:
                                    break
                                _run_single_task(mgr, gpu_id, spec)
                        finally:
                            shared_worker_lock.release()
            finally:
                print(f"Stopping SUT Shard GPU {gpu_id} and releasing VRAM...", flush=True)
                mgr.stop_all()

        with ThreadPoolExecutor(max_workers=len(sut_gpus), thread_name_prefix="tac-shard") as shard_pool:
            shard_futs = {shard_pool.submit(_shard_worker, g): g for g in sut_gpus}
            for fut in as_completed(shard_futs):
                fut.result()

    finally:
        for mgr in shards.values():
            try:
                mgr.stop_all()
            except Exception:
                pass
        if judge_srv is not None:
            try:
                judge_srv.stop()
            except Exception:
                pass
        try:
            stop_tac_judge_server()
        except Exception:
            pass
        try:
            stop_tac_shared_services()
        except Exception:
            pass
        signal.signal(signal.SIGTERM, prev_sigterm)

    # 3. Write Final Consolidated CSV, JSON, and Markdown Summary
    all_rows = [completed_records[k] for k in sorted(completed_records)]
    csv_path = out_dir / "tac-175-results.csv"
    csv_cols = [
        "case_id",
        "category",
        "mode",
        "services",
        "concurrency_safe",
        "has_npc",
        "needs_llm_judge",
        "needs_vision_judge",
        "shard_gpu",
        "outcome",
        "online_status",
        "grade_status",
        "score",
        "passed",
        "solo_agent_s",
        "wall_online_s",
        "prepare_s",
        "grade_s",
        "llm_calls",
        "agent_llm_calls",
        "npc_llm_calls",
        "tool_calls",
        "input_tokens",
        "output_tokens",
        "audit_passed",
        "error",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=csv_cols)
        writer.writeheader()
        for r in all_rows:
            writer.writerow(
                {
                    "case_id": r["case_id"],
                    "category": r["category"],
                    "mode": r["mode"],
                    "services": "+".join(r["services"]),
                    "concurrency_safe": r["concurrency_safe"],
                    "has_npc": r["has_npc"],
                    "needs_llm_judge": r["needs_llm_judge"],
                    "needs_vision_judge": r["needs_vision_judge"],
                    "shard_gpu": r.get("shard_gpu", ""),
                    "outcome": r["outcome"],
                    "online_status": r["online_status"],
                    "grade_status": r["grade_status"],
                    "score": r["score"] if r["score"] is not None else "",
                    "passed": r["passed"],
                    "solo_agent_s": r["solo_agent_s"],
                    "wall_online_s": r["wall_online_s"],
                    "prepare_s": r["prepare_s"],
                    "grade_s": r["grade_s"],
                    "llm_calls": r["llm_calls"],
                    "agent_llm_calls": r["agent_llm_calls"],
                    "npc_llm_calls": r["npc_llm_calls"],
                    "tool_calls": r["tool_calls"],
                    "input_tokens": r["input_tokens"],
                    "output_tokens": r["output_tokens"],
                    "audit_passed": r["trace_audit"]["audit_passed"],
                    "error": (r.get("error") or "")[:300],
                }
            )

    outcomes = Counter(r["outcome"] for r in all_rows)
    scored_rows = [r for r in all_rows if r["outcome"] == "scored" and r["score"] is not None]
    full_pass_rows = [r for r in scored_rows if r["passed"]]
    partial_rows = [r for r in scored_rows if 0.0 < float(r["score"]) < 1.0]
    zero_rows = [r for r in scored_rows if float(r["score"]) == 0.0]
    concurrency_ready_passed = [
        r for r in full_pass_rows if r["concurrency_safe"] and float(r["solo_agent_s"]) > 0.0
    ]
    mean_norm_all = sum(float(r["score"]) for r in scored_rows) / max(1, len(all_rows))
    audit_pass_all = sum(1 for r in all_rows if r["trace_audit"].get("audit_passed") is True)

    summary_obj = {
        "completed_utc": _utc_now(),
        "elapsed_minutes": round((time.monotonic() - sweep_start_mono) / 60.0, 2),
        "total_tasks": len(all_rows),
        "outcome_counts": dict(outcomes),
        "scored_tasks": len(scored_rows),
        "full_score_tasks": len(full_pass_rows),
        "partial_score_tasks": len(partial_rows),
        "zero_score_tasks": len(zero_rows),
        "mean_normalized_score_over_total": round(mean_norm_all, 6),
        "concurrency_safe_full_pass_count": len(concurrency_ready_passed),
        "concurrency_safe_full_pass_cases": [r["case_id"] for r in concurrency_ready_passed],
        "trace_audit_passed_tasks": audit_pass_all,
        "gpus_after_cleanup": query_gpus(),
    }
    atomic_write_json(out_dir / "tac-175-summary.json", summary_obj)
    print(json.dumps(summary_obj, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
