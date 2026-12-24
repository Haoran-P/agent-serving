#!/usr/bin/env python3
"""High-Precision Cold-Cache Solo Calibration & Multi-GPU Sharded Master Driver (vLLM 0.34.0, 6 Families / 450 Tasks).

Supports both full single-GPU sequential runs and zero-interference multi-GPU sharded execution:
  - Full 6-family deterministic roster (450 runnable tasks = 385 isolated 6-family pool + 65 shared TAC):
      batch1_tau (24), batch2_bfcl (108), batch3_swe (16), batch4_sab (41),
      batch5_hotpotqa (108), batch6_tac_isolated (88), batch7_tac_shared (65).
  - Flexible duration-balanced sharding via `--slice-spec`, e.g.:
      * nscc  GPU0: `--slice-spec swe:0/1,tac_isolated:0/1`
      * nscc2 GPU0: `--slice-spec sab:0/1`
      * nscc3 GPU0: `--slice-spec bfcl:0/2`
      * nscc3 GPU1: `--slice-spec bfcl:1/2`
      * nscc3 GPU2: `--slice-spec hotpotqa:0/2,tau:0/2`
      * nscc3 GPU3: `--slice-spec hotpotqa:1/2,tau:1/2`
      * Phase B nscc3 GPU0: `--slice-spec tac_shared:0/1`
  - Explicit port pinning (`--gateway-port`, `--vllm-port`) + multi-worker warmup barrier (`--warmup-barrier-dir`)
    so co-located GPUs finish weight loading & 3-tier warmup before any online timing begins.
  - Multi-shard aggregation (`--merge-raw-dirs ... --finalize-only --write-repo-profiles`) producing updated
    `solo_profiles_6family_nscc_native.json`, `solo_profiles_6family_nscc_aligned.json`, 5-family subsets,
    CSV tables, and `SOLO_EQUIVALENCE_REPORT.md`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import struct
import sys
import time
import traceback
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.contracts import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_PATH,
    FILE_GATEWAY_REQUESTS_JSONL,
    FILE_VLLM_HTTP_JSONL,
    FILE_VLLM_WORKER_JSONL,
    ROUTE_TASK_END,
    ROUTE_TASK_START,
    SOLO_PROFILES_PATH,
    TaskEndPayload,
    TaskStartPayload,
    atomic_write_json,
)
from bench.harness.engine_manager import EngineManager, http_get_text, values_from_metrics, wait_for_idle_gpu
from bench.harness.evaluator import _strip_worker_id, nearest_rank_quantile
from bench.plugins import get_plugin
from bench.plugins._tac_inventory import list_tac_inventory
from bench.plugins.tac_plugin import resolve_judge_config, stop_tac_judge_server, stop_tac_shared_services

SEC_NS = 1_000_000_000
BAD_LUSTRE_OSTS = {51, 52, 53, 54, 55}
KV_CAPACITY_TOKENS_FALLBACK = 462294.0  # Overridden dynamically by run-device.json kv_cache_tokens on vLLM 0.34.0

GOLDEN_PROBE_KEYS: tuple[tuple[str, str], ...] = (
    ("bfcl", "multi_turn_miss_param_150"),
    ("bfcl", "multi_turn_base_108"),
    ("bfcl", "multi_turn_long_context_52"),
    ("hotpotqa", "5a7bbb64554299042af8f7cc"),
    ("tac", "ds-sql-exercise"),
    ("tau", "17"),
    ("sab", "58"),
    ("swe", "django__django-11049"),
    ("swe", "astropy__astropy-12907"),
)

FAMILY_TIMEOUT_S: dict[str, float] = {
    "tau": 600.0,
    "bfcl": 600.0,
    "hotpotqa": 600.0,
    "swe": 960.0,
    "sab": 1400.0,
    "tac": 1020.0,
}

NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def wait_at_barrier(
    barrier_dir: Path,
    step_name: str,
    worker_tag: str,
    expected_count: int,
    *,
    timeout_s: float = 900.0,
    poll_s: float = 0.25,
) -> float:
    """Coordinate co-located workers on a local directory barrier; returns wait seconds."""
    if expected_count <= 1:
        return 0.0
    step_dir = barrier_dir / step_name
    step_dir.mkdir(parents=True, exist_ok=True)
    tmp_flag = step_dir / f".{worker_tag}.{os.getpid()}.tmp"
    ready_flag = step_dir / f"{worker_tag}.ready"
    tmp_flag.write_text(f"{utc_now()}\n", encoding="utf-8")
    tmp_flag.replace(ready_flag)

    t0 = time.monotonic()
    deadline = t0 + timeout_s
    while time.monotonic() < deadline:
        ready_now = sorted(p.stem for p in step_dir.glob("*.ready"))
        if len(ready_now) >= expected_count:
            return round(time.monotonic() - t0, 4)
        time.sleep(poll_s)
    ready_now = sorted(p.stem for p in step_dir.glob("*.ready"))
    raise TimeoutError(
        f"Barrier '{step_name}' timed out after {timeout_s}s: "
        f"have {len(ready_now)}/{expected_count} ({ready_now})"
    )


def write_healthy_lustre_file(src_local: Path, dest_lustre: Path) -> None:
    """Write a file to Lustre (fast atomic copy on /XYAIFS00; OST 51..55 guard on /XYFS02)."""
    try:
        dest_lustre.parent.mkdir(parents=True, exist_ok=True)
        if not str(dest_lustre).startswith("/XYFS02"):
            tmp_dst = dest_lustre.parent / f".tmp_{dest_lustre.name}.{os.getpid()}"
            shutil.copyfile(src_local, tmp_dst)
            tmp_dst.replace(dest_lustre)
            return
        skipped: list[Path] = []
        chosen: Path | None = None
        try:
            for attempt in range(32):
                cand = dest_lustre.parent / f".tmp_ost_{dest_lustre.name}.{os.getpid()}.{attempt}"
                cand.unlink(missing_ok=True)
                fd = os.open(str(cand), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                os.close(fd)
                try:
                    lov = os.getxattr(str(cand), "lustre.lov", follow_symlinks=False)
                    scount = struct.unpack_from("<H", lov, 28)[0]
                    osts = [struct.unpack_from("<QQII", lov, 32 + i * 24)[3] for i in range(scount)]
                except OSError:
                    osts = []
                if set(osts) & BAD_LUSTRE_OSTS:
                    skipped.append(cand)
                    continue
                chosen = cand
                break
        finally:
            for s in skipped:
                s.unlink(missing_ok=True)
        if chosen is None:
            return
        shutil.copyfile(src_local, chosen)
        if os.path.lexists(dest_lustre):
            dest_lustre.unlink()
        chosen.replace(dest_lustre)
    except Exception as exc:
        print(f"[warn] Lustre mirror skipped for {dest_lustre.name}: {exc}", flush=True)


def http_post_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 60.0,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else b""
    headers = {"Content-Type": "application/json", **(extra_headers or {})}
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with NO_PROXY_OPENER.open(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        try:
            return int(exc.code), exc.read().decode("utf-8", errors="replace")
        finally:
            exc.close()


def read_jsonl_slice(path: Path, start_offset: int) -> tuple[list[dict[str, Any]], int]:
    if not path.is_file():
        return [], 0
    with path.open("rb") as fh:
        fh.seek(start_offset)
        raw = fh.read()
        end_offset = fh.tell()
    out: list[dict[str, Any]] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        s = line.strip()
        if s:
            try:
                out.append(json.loads(s))
            except ValueError:
                pass
    return out, end_offset


def build_full_roster(profiles_path: Path) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    """Construct the deterministic 6-family 450-task roster (Batch 1..7) plus origin lookup table."""
    raw_doc = json.loads(profiles_path.read_text(encoding="utf-8"))
    prof_list: list[dict[str, Any]] = raw_doc["profiles"] if isinstance(raw_doc, dict) else raw_doc
    origin_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for entry in prof_list:
        fam = str(entry["benchmark"]).strip()
        cid = str(entry.get("task_id") or entry.get("case_id")).strip()
        origin_by_key[(fam, cid)] = dict(entry)
        by_fam[fam].append(dict(entry))

    # Fallback: if a 5-family profiles JSON was passed, synthesize canonical HotpotQA-108 entries from dataset
    if not by_fam.get("hotpotqa"):
        from bench.plugins.hotpotqa_plugin import HOTPOT_DATASET_PATH
        if Path(HOTPOT_DATASET_PATH).is_file():
            ds_rows = json.loads(Path(HOTPOT_DATASET_PATH).read_text(encoding="utf-8"))[:108]
            for row in ds_rows:
                cid = str(row["_id"]).strip()
                synth = {
                    "benchmark": "hotpotqa",
                    "task_id": cid,
                    "pool_role": "lats_parallel_tree",
                    "pass_rate": 0.0,
                    "solo_agent_s": 10.0,
                    "scenario_tags": "hotpotqa_lats|parallel_branch",
                    "question_type": str(row.get("type") or "bridge"),
                }
                origin_by_key[("hotpotqa", cid)] = synth
                by_fam["hotpotqa"].append(synth)

    tac_inv = list_tac_inventory()
    roster: list[dict[str, Any]] = []

    # Batches 1-5: tau (24) -> bfcl (108) -> swe (16) -> sab (41) -> hotpotqa (108)
    for batch_no, fam in [(1, "tau"), (2, "bfcl"), (3, "swe"), (4, "sab"), (5, "hotpotqa")]:
        items = sorted(
            by_fam[fam],
            key=lambda x: (float(x.get("solo_agent_s") or 9999.0), str(x.get("task_id") or x.get("case_id"))),
        )
        for it in items:
            cid = str(it.get("task_id") or it.get("case_id"))
            roster.append(
                {
                    "batch_no": batch_no,
                    "batch_name": f"batch{batch_no}_{fam}",
                    "benchmark": fam,
                    "case_id": cid,
                    "in_277_pool": fam != "hotpotqa",
                    "in_385_pool": True,
                    "uses_shared_tac": False,
                    "origin_solo_s": float(it.get("solo_agent_s") or 30.0),
                    "origin_pass_rate": float(it.get("pass_rate") or 0.0),
                    "tac_spec": None,
                }
            )

    # Batch 6: TAC 88 concurrency-safe pool tasks (service_free -> local_worker -> extended_worker)
    mode_rank = {"service_free": 0, "local_worker": 1, "extended_worker": 2}
    tac_pool_items = sorted(
        by_fam["tac"],
        key=lambda x: (
            mode_rank.get(str(tac_inv.get(str(x.get("task_id")), {}).get("mode", "")), 9),
            float(x.get("solo_agent_s") or 9999.0),
            str(x.get("task_id")),
        ),
    )
    pool_tac_ids: set[str] = set()
    for it in tac_pool_items:
        cid = str(it.get("task_id") or it.get("case_id"))
        pool_tac_ids.add(cid)
        spec = tac_inv[cid]
        roster.append(
            {
                "batch_no": 6,
                "batch_name": "batch6_tac_isolated",
                "benchmark": "tac",
                "case_id": cid,
                "in_277_pool": True,
                "in_385_pool": True,
                "uses_shared_tac": any(s in ("gitlab", "plane") for s in spec.get("services", [])),
                "origin_solo_s": float(it.get("solo_agent_s") or 30.0),
                "origin_pass_rate": float(it.get("pass_rate") or 0.0),
                "tac_spec": spec,
            }
        )

    # Batch 7: Remaining 65 runnable TAC tasks (Plane / GitLab / Cross-service combinations)
    def _svc_sort_key(sp: dict[str, Any]) -> tuple[int, tuple[str, ...], str]:
        svcs = tuple(sp.get("services", []))
        if svcs == ("plane",):
            grp = 0
        elif "plane" in svcs and "gitlab" not in svcs:
            grp = 1
        elif svcs == ("gitlab",):
            grp = 2
        elif "gitlab" in svcs and "plane" not in svcs:
            grp = 3
        else:
            grp = 4
        return (grp, svcs, str(sp["case_id"]))

    extra_specs = [
        sp
        for cid, sp in tac_inv.items()
        if sp.get("runnable") and sp.get("mode") != "static_skip" and cid not in pool_tac_ids
    ]
    extra_specs.sort(key=_svc_sort_key)
    for sp in extra_specs:
        cid = str(sp["case_id"])
        roster.append(
            {
                "batch_no": 7,
                "batch_name": "batch7_tac_shared",
                "benchmark": "tac",
                "case_id": cid,
                "in_277_pool": False,
                "in_385_pool": False,
                "uses_shared_tac": True,
                "origin_solo_s": 60.0,
                "origin_pass_rate": 0.0,
                "tac_spec": sp,
            }
        )

    return roster, origin_by_key


VALID_SLICE_TARGETS = {
    "all",
    "tau",
    "bfcl",
    "swe",
    "sab",
    "hotpotqa",
    "tac",
    "tac_isolated",
    "tac_shared",
    "tac_service_free",
}


def select_roster_slice(roster: list[dict[str, Any]], slice_spec: str) -> list[dict[str, Any]]:
    """Select an ordered, deduplicated subset of `roster` via comma-separated `<target>[:<idx>/<n>]`."""
    spec_str = (slice_spec or "all").strip()
    if not spec_str or spec_str == "all":
        return list(roster)

    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    for raw_tok in spec_str.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if ":" in tok:
            target, shard_part = tok.split(":", 1)
            if "/" not in shard_part:
                raise ValueError(f"Invalid shard syntax in '{tok}'; expected '<target>:<idx>/<num>'")
            idx_s, num_s = shard_part.split("/", 1)
            shard_idx = int(idx_s)
            num_shards = int(num_s)
            if num_shards < 1 or not (0 <= shard_idx < num_shards):
                raise ValueError(f"Invalid shard bounds in '{tok}': 0 <= {shard_idx} < {num_shards} required")
        else:
            target, shard_idx, num_shards = tok, 0, 1

        target = target.strip().lower()
        if target not in VALID_SLICE_TARGETS:
            raise ValueError(f"Unknown slice target '{target}'; valid targets: {sorted(VALID_SLICE_TARGETS)}")

        if target == "all":
            group = list(roster)
        elif target == "tac_isolated":
            group = [it for it in roster if it["benchmark"] == "tac" and not it["uses_shared_tac"]]
        elif target == "tac_shared":
            group = [it for it in roster if it["benchmark"] == "tac" and it["uses_shared_tac"]]
        elif target == "tac_service_free":
            group = [
                it
                for it in roster
                if it["benchmark"] == "tac" and not ((it.get("tac_spec") or {}).get("services"))
            ]
        else:
            group = [it for it in roster if it["benchmark"] == target]

        sliced = group[shard_idx::num_shards]
        for it in sliced:
            k = (str(it["benchmark"]), str(it["case_id"]))
            if k not in seen_keys:
                seen_keys.add(k)
                selected.append(it)

    return selected


class SUTController:
    """Manages a single warm 3-Layer SUT (`NoOpPolicy Gateway` -> `vLLM 0.34.0`) with self-healing."""

    def __init__(
        self,
        out_dir: Path,
        gpu_index: int,
        *,
        gateway_port: int | None = None,
        vllm_port: int | None = None,
    ) -> None:
        self.out_dir = out_dir
        self.gpu_index = gpu_index
        self.gateway_port = gateway_port
        self.vllm_port = vllm_port
        self.mgr: EngineManager | None = None
        self.boot_count = 0

    def ensure_ready(self) -> EngineManager:
        if self.mgr is not None:
            try:
                st_g, _ = http_get_text(f"{self.mgr.gateway_url}/health", timeout=5.0)
                st_v, _ = http_get_text(f"{self.mgr.vllm_url}/health", timeout=5.0)
                if st_g == 200 and st_v == 200:
                    return self.mgr
            except Exception as exc:
                print(f"[SUT] Health check failed ({exc}); restarting SUT cleanly...", flush=True)
            self.stop()

        gpu_info = wait_for_idle_gpu(self.gpu_index, max_used_mib=600)
        chosen_gpu = int(gpu_info["gpu_index"])
        self.boot_count += 1
        eng_dir = self.out_dir / f"sut_session_{self.boot_count:02d}_{int(time.time())}"
        print(
            f"[SUT] Booting 3-Layer SUT session #{self.boot_count} on GPU {chosen_gpu} -> {eng_dir} ...",
            flush=True,
        )
        mgr_kwargs: dict[str, Any] = {
            "gpu_index": chosen_gpu,
            "policy_spec": "noop",
            "max_model_len": 32768,
            "gpu_memory_utilization": None,
            "max_num_seqs": 48,
            "max_num_batched_tokens": 8192,
            "allow_port_fallback": (self.gateway_port is None and self.vllm_port is None),
        }
        if self.gateway_port is not None:
            mgr_kwargs["gateway_port"] = int(self.gateway_port)
        if self.vllm_port is not None:
            mgr_kwargs["vllm_port"] = int(self.vllm_port)

        mgr = EngineManager(eng_dir, **mgr_kwargs)
        mgr.start_all()
        self.mgr = mgr

        # 3-Tier Warmup (256 / 4096 / 16384 tokens) to lock torch.compile, FlashInfer, Triton MoE, and P0 clocks
        for tier_label, n_repeats in [("short-256", 220), ("mid-4k", 4000), ("long-16k", 15000)]:
            filler = "hello " * n_repeats
            st_w, raw_w = http_post_json(
                f"{mgr.vllm_url}/v1/chat/completions",
                {
                    "model": DEFAULT_MODEL_ID,
                    "messages": [{"role": "user", "content": f"{filler}\nReply with OK."}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout_s=120.0,
            )
            if st_w != 200:
                raise RuntimeError(f"SUT 3-tier warmup ({tier_label}) failed HTTP {st_w}: {raw_w[:300]}")

        st_r, raw_r = http_post_json(f"{mgr.vllm_url}/reset_prefix_cache", None, timeout_s=20.0)
        if st_r != 200:
            raise RuntimeError(f"Initial /reset_prefix_cache failed HTTP {st_r}: {raw_r[:200]}")
        print(f"[SUT] Warm & ready: {mgr.gateway_url} -> {mgr.vllm_url} (/reset_prefix_cache HTTP 200)", flush=True)
        return mgr

    def wait_engine_idle_and_reset_cache(self) -> dict[str, float]:
        mgr = self.ensure_ready()
        deadline = time.monotonic() + 30.0
        metrics: dict[str, float] = {}
        while time.monotonic() < deadline:
            st_m, body_m = http_get_text(f"{mgr.vllm_url}/metrics", timeout=10.0)
            if st_m == 200:
                eng_name = getattr(mgr, "engine", None)
                metrics = values_from_metrics(
                    body_m,
                    engine=(eng_name if isinstance(eng_name, str) and eng_name.strip() else "vllm"),
                )
                running = metrics.get("num_requests_running")
                waiting = metrics.get("num_requests_waiting")
                if running is not None and waiting is not None and running == 0.0 and waiting == 0.0:
                    break
            time.sleep(0.25)
        else:
            raise RuntimeError(f"vLLM did not return to idle before task: {metrics}")

        st_rst, raw_rst = http_post_json(f"{mgr.vllm_url}/reset_prefix_cache", None, timeout_s=20.0)
        if st_rst != 200:
            raise RuntimeError(f"POST /reset_prefix_cache returned HTTP {st_rst}: {raw_rst[:200]}")
        return metrics

    def read_metrics(self) -> dict[str, float]:
        if self.mgr is None:
            return {}
        st_m, body_m = http_get_text(f"{self.mgr.vllm_url}/metrics", timeout=10.0)
        eng_name = getattr(self.mgr, "engine", None)
        return (
            values_from_metrics(
                body_m,
                engine=(eng_name if isinstance(eng_name, str) and eng_name.strip() else "vllm"),
            )
            if st_m == 200
            else {}
        )

    def stop(self) -> None:
        if self.mgr is not None:
            try:
                self.mgr.stop_all()
            except Exception as exc:
                print(f"[warn] mgr.stop_all() raised: {exc}", flush=True)
            self.mgr = None


def audit_single_task_4way(
    run_task_id: str,
    ores_dict: dict[str, Any],
    gw_rows: list[dict[str, Any]],
    vllm_rows: list[dict[str, Any]],
    worker_steps: list[dict[str, Any]],
    *,
    allow_empty: bool = False,
) -> dict[str, Any]:
    from bench.replay.trajectory_loader import audit_single_task_traces

    return audit_single_task_traces(
        run_task_id,
        ores_dict,
        gw_rows,
        vllm_rows,
        worker_steps,
        allow_empty=allow_empty,
        require_worker_ids=not allow_empty,
    )


def grade_with_retry(plugin: Any, run_task_id: str, case_id: str, wdir: Path) -> Any:
    last_res = None
    for attempt in range(1, 4):
        try:
            res = plugin.grade(run_task_id, case_id, wdir)
            last_res = res
            if res.grade_status == "graded" or attempt == 3:
                return res
            err_s = str(res.error or "").lower()
            if any(k in err_s for k in ("timeout", "timed out", "connection", "502", "503", "504", "429", "proxy", "eof")):
                print(f"  [grade-retry {attempt}/3] transient error on {plugin.family}:{case_id}: {res.error}", flush=True)
                time.sleep(4.0 * attempt)
                continue
            return res
        except Exception as exc:
            if attempt == 3:
                raise
            print(f"  [grade-retry {attempt}/3] exception on {plugin.family}:{case_id}: {exc}", flush=True)
            time.sleep(4.0 * attempt)
    return last_res


def run_one_item(
    item: dict[str, Any],
    pass_idx: int,
    seq_id: int,
    sut: SUTController,
    workspaces_dir: Path,
    *,
    pre_online_hook: Any | None = None,
) -> dict[str, Any]:
    fam = str(item["benchmark"])
    cid = str(item["case_id"])
    plugin = get_plugin(fam)
    run_task_id = f"seq_{seq_id:05d}"
    wdir = workspaces_dir / run_task_id
    if wdir.exists():
        try:
            plugin.cleanup(cid, wdir)
        except Exception:
            pass
        shutil.rmtree(wdir, ignore_errors=True)
    wdir.mkdir(parents=True, exist_ok=True)

    mgr = sut.ensure_ready()
    eng_dir = mgr.run_dir
    gw_path = eng_dir / FILE_GATEWAY_REQUESTS_JSONL
    vllm_path = eng_dir / FILE_VLLM_HTTP_JSONL
    worker_path = eng_dir / FILE_VLLM_WORKER_JSONL

    prep_s = 0.0
    grade_s = 0.0
    try:
        # 1. Stage 1 Prepare (strictly outside online timing window)
        t_p0 = time.monotonic_ns()
        prep_meta = plugin.prepare(cid, wdir)
        t_p1 = time.monotonic_ns()
        prep_s = round((t_p1 - t_p0) / SEC_NS, 4)

        # 2. Settle 0.5s, verify vLLM 100% idle, snapshot trace offsets & counters, reset prefix cache
        time.sleep(0.5)
        m_before = sut.wait_engine_idle_and_reset_cache()
        gw_off = gw_path.stat().st_size if gw_path.is_file() else 0
        vllm_off = vllm_path.stat().st_size if vllm_path.is_file() else 0
        worker_off = worker_path.stat().st_size if worker_path.is_file() else 0

        if pre_online_hook is not None:
            pre_online_hook(item, pass_idx, seq_id)

        # 3. Stage 2 Pure Exclusive Online Solo Execution
        e2e_t0 = time.monotonic_ns()
        sub_ns = e2e_t0
        st_start, _ = http_post_json(
            f"{mgr.gateway_url}{ROUTE_TASK_START}",
            TaskStartPayload(run_task_id=run_task_id, priority="normal", submitted_ns=sub_ns).to_dict(),
            timeout_s=15.0,
        )
        if st_start >= 400:
            raise RuntimeError(f"TaskStart failed HTTP {st_start}")

        on_res = plugin.run_online(
            run_task_id=run_task_id,
            case_id=cid,
            priority="normal",
            workdir=wdir,
            gateway_url=mgr.gateway_url,
            timeout_s=FAMILY_TIMEOUT_S.get(fam, 960.0),
        )
        e2e_t1 = time.monotonic_ns()
        end_status = on_res.status if on_res.status in ("completed", "error", "timeout") else "completed"
        http_post_json(
            f"{mgr.gateway_url}{ROUTE_TASK_END}",
            TaskEndPayload(run_task_id=run_task_id, finished_ns=e2e_t1, status=end_status).to_dict(),
            timeout_s=15.0,
        )

        m_after = sut.read_metrics()
        preemptions_delta = max(
            0,
            int(round(m_after.get("num_preemptions_total", 0.0) - m_before.get("num_preemptions_total", 0.0))),
        )
        gw_slice, _ = read_jsonl_slice(gw_path, gw_off)
        vllm_slice, _ = read_jsonl_slice(vllm_path, vllm_off)
        worker_slice, _ = read_jsonl_slice(worker_path, worker_off)

        ores_dict = on_res.to_dict()
        audit = audit_single_task_4way(run_task_id, ores_dict, gw_slice, vllm_slice, worker_slice)

        # 4. Stage 3 Offline Grading (SUT idle; DeepSeek external API or local deterministic CPU)
        t_g0 = time.monotonic_ns()
        try:
            gr_res = grade_with_retry(plugin, run_task_id, cid, wdir)
        except Exception as g_exc:
            from bench.contracts import GradeResult
            gr_res = GradeResult(
                run_task_id=run_task_id,
                benchmark=fam,
                case_id=cid,
                grade_status="error",
                score=None,
                passed=False,
                grade_start_ns=t_g0,
                grade_end_ns=time.monotonic_ns(),
                error=f"{type(g_exc).__name__}: {g_exc}",
            )
        t_g1 = time.monotonic_ns()
        grade_s = round((t_g1 - t_g0) / SEC_NS, 4)

        all_reqs = list(on_res.requests)
        stat_reqs = all_reqs
        ins = [int(r.input_tokens) for r in stat_reqs]
        outs = [int(r.output_tokens) for r in stat_reqs]
        jumps = [ins[0]] + [max(0, ins[i] - ins[i - 1]) for i in range(1, len(ins))] if ins else [0]

        solo_agent_s = max(1e-6, (on_res.agent_end_ns - on_res.agent_start_ns) / SEC_NS)
        wall_online_s = max(solo_agent_s, (e2e_t1 - e2e_t0) / SEC_NS)
        solo_e2e_s = round(prep_s + wall_online_s + grade_s, 6)
        tool_wait_s = sum(max(0, (t.end_ns or t.start_ns) - t.start_ns) for t in on_res.tools) / SEC_NS
        tool_wait_ratio = min(1.0, tool_wait_s / solo_agent_s) if solo_agent_s > 0 else 0.0
        max_in = max(ins) if ins else 0
        dev_json = mgr.run_dir / "run-device.json"
        dyn_kv_tok = (
            float((json.loads(dev_json.read_text(encoding="utf-8")).get("kv_cache_tokens")) or KV_CAPACITY_TOKENS_FALLBACK)
            if dev_json.is_file()
            else KV_CAPACITY_TOKENS_FALLBACK
        )
        peak_kv_pct = round((max_in / dyn_kv_tok) * 100.0, 4) if max_in > 0 else 0.0

        passed_bool = bool(on_res.status == "completed" and gr_res.grade_status == "graded" and gr_res.passed is True)
        return {
            "utc": utc_now(),
            "pass_idx": pass_idx,
            "seq_id": seq_id,
            "run_task_id": run_task_id,
            "batch_name": item["batch_name"],
            "benchmark": fam,
            "case_id": cid,
            "in_277_pool": bool(item.get("in_277_pool", fam != "hotpotqa")),
            "in_385_pool": bool(item.get("in_385_pool", True)),
            "online_status": on_res.status,
            "grade_status": gr_res.grade_status,
            "score": gr_res.score,
            "passed": passed_bool,
            "solo_agent_s": round(solo_agent_s, 6),
            "wall_online_s": round(wall_online_s, 6),
            "solo_e2e_s": solo_e2e_s,
            "prepare_s": prep_s,
            "grade_s": grade_s,
            "llm_calls": len(stat_reqs),
            "total_requests_all_roles": len(all_reqs),
            "tool_calls": len(on_res.tools),
            "first_turn_prompt_tokens": ins[0] if ins else 0,
            "max_prompt_tokens": max_in,
            "max_prompt_jump_tokens": max(jumps) if jumps else 0,
            "total_input_tokens": sum(ins),
            "total_output_tokens": sum(outs),
            "tool_wait_s": round(tool_wait_s, 6),
            "tool_wait_ratio": round(tool_wait_ratio, 6),
            "peak_kv_cache_pct": peak_kv_pct,
            "solo_preemptions": preemptions_delta,
            "trace_audit": audit,
            "online_metadata": on_res.metadata,
            "prepare_mode": prep_meta.get("mode") if isinstance(prep_meta, dict) else None,
            "error": on_res.error or gr_res.error,
        }
    except Exception as exc:
        tb = traceback.format_exc(limit=8)
        return {
            "utc": utc_now(),
            "pass_idx": pass_idx,
            "seq_id": seq_id,
            "run_task_id": run_task_id,
            "batch_name": item["batch_name"],
            "benchmark": fam,
            "case_id": cid,
            "in_277_pool": bool(item.get("in_277_pool", fam != "hotpotqa")),
            "in_385_pool": bool(item.get("in_385_pool", True)),
            "online_status": "error",
            "grade_status": "ungraded",
            "score": None,
            "passed": False,
            "solo_agent_s": 0.0,
            "wall_online_s": 0.0,
            "solo_e2e_s": prep_s,
            "prepare_s": prep_s,
            "grade_s": grade_s,
            "llm_calls": 0,
            "total_requests_all_roles": 0,
            "tool_calls": 0,
            "first_turn_prompt_tokens": 0,
            "max_prompt_tokens": 0,
            "max_prompt_jump_tokens": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "tool_wait_s": 0.0,
            "tool_wait_ratio": 0.0,
            "peak_kv_cache_pct": 0.0,
            "solo_preemptions": 0,
            "trace_audit": {"audit_passed": False, "error": str(exc)},
            "online_metadata": {},
            "prepare_mode": None,
            "error": f"{type(exc).__name__}: {exc}\n{tb}",
        }
    finally:
        try:
            plugin.cleanup(cid, wdir)
        except Exception as c_exc:
            print(f"[warn] cleanup raised for {fam}:{cid}: {c_exc}", flush=True)
        shutil.rmtree(wdir, ignore_errors=True)


def aggregate_task_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    valid_runs = [r for r in runs if r.get("online_status") == "completed" and float(r.get("solo_agent_s") or 0) > 0]
    passed_runs = [r for r in valid_runs if r.get("passed") is True]
    ref_runs = passed_runs if passed_runs else valid_runs
    if not ref_runs:
        ref_runs = runs

    agent_vals = [float(r.get("solo_agent_s") or 0.0) for r in ref_runs if float(r.get("solo_agent_s") or 0.0) > 0]
    e2e_vals = [float(r.get("solo_e2e_s") or 0.0) for r in ref_runs if float(r.get("solo_e2e_s") or 0.0) > 0]
    med_agent = statistics.median(agent_vals) if agent_vals else 0.0
    med_e2e = statistics.median(e2e_vals) if e2e_vals else med_agent
    min_ag = min(agent_vals) if agent_vals else 0.0
    max_ag = max(agent_vals) if agent_vals else 0.0
    cv_ag = (
        (statistics.stdev(agent_vals) / statistics.mean(agent_vals))
        if len(agent_vals) >= 2 and statistics.mean(agent_vals) > 0
        else 0.0
    )

    scores = [float(r["score"]) for r in valid_runs if r.get("score") is not None]
    tier = "short" if med_agent < 15.0 else ("medium" if med_agent < 150.0 else "long")
    n_runs = len(valid_runs) if valid_runs else len(runs)
    n_pass = len(passed_runs)

    return {
        "num_runs": n_runs,
        "num_passed": n_pass,
        "raw_pass_rate": round(n_pass / n_runs, 4) if n_runs > 0 else 0.0,
        "any_passed": n_pass > 0,
        "majority_passed": n_pass >= max(1, (n_runs + 1) // 2) if n_runs > 0 else False,
        "mean_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
        "solo_agent_s": round(med_agent, 6),
        "solo_e2e_s": round(med_e2e, 6),
        "agent_s_min": round(min_ag, 6),
        "agent_s_max": round(max_ag, 6),
        "agent_s_cv": round(cv_ag, 6),
        "duration_tier": tier,
        "llm_calls_median": round(statistics.median([int(r.get("llm_calls") or 0) for r in ref_runs]), 2),
        "tool_calls_median": round(statistics.median([int(r.get("tool_calls") or 0) for r in ref_runs]), 2),
        "first_turn_prompt_tokens": int(round(statistics.median([int(r.get("first_turn_prompt_tokens") or 0) for r in ref_runs]))),
        "max_prompt_tokens": int(round(statistics.median([int(r.get("max_prompt_tokens") or 0) for r in ref_runs]))),
        "max_prompt_jump_tokens": int(round(statistics.median([int(r.get("max_prompt_jump_tokens") or 0) for r in ref_runs]))),
        "total_input_tokens_median": int(round(statistics.median([int(r.get("total_input_tokens") or 0) for r in ref_runs]))),
        "total_output_tokens_median": int(round(statistics.median([int(r.get("total_output_tokens") or 0) for r in ref_runs]))),
        "tool_wait_s_median": round(statistics.median([float(r.get("tool_wait_s") or 0.0) for r in ref_runs]), 6),
        "tool_wait_ratio_median": round(statistics.median([float(r.get("tool_wait_ratio") or 0.0) for r in ref_runs]), 6),
        "peak_kv_cache_pct": round(max(float(r.get("peak_kv_cache_pct") or 0.0) for r in ref_runs), 4),
        "max_solo_preemptions": max(int(r.get("solo_preemptions") or 0) for r in runs),
        "all_audits_passed": all(bool((r.get("trace_audit") or {}).get("audit_passed")) for r in valid_runs),
        "median_ttft_ms": round(
            statistics.median(
                [float(r["trace_audit"]["median_ttft_ms"]) for r in ref_runs if (r.get("trace_audit") or {}).get("median_ttft_ms") is not None]
            ),
            4,
        )
        if any((r.get("trace_audit") or {}).get("median_ttft_ms") is not None for r in ref_runs)
        else None,
        "median_itl_ms": round(
            statistics.median(
                [float(r["trace_audit"]["median_itl_ms"]) for r in ref_runs if (r.get("trace_audit") or {}).get("median_itl_ms") is not None]
            ),
            4,
        )
        if any((r.get("trace_audit") or {}).get("median_itl_ms") is not None for r in ref_runs)
        else None,
    }


def load_merged_raw_runs(
    raw_dirs: list[Path],
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], set[tuple[str, str, int]], int]:
    by_run3: dict[tuple[str, str, int], dict[str, Any]] = {}
    seq_counter = 0
    for rdir in raw_dirs:
        if not rdir.is_dir():
            continue
        for rf in sorted(rdir.glob("*.json")):
            try:
                rec = json.loads(rf.read_text(encoding="utf-8"))
                rk = (str(rec["benchmark"]), str(rec["case_id"]), int(rec["pass_idx"]))
                seq_counter = max(seq_counter, int(rec.get("seq_id") or 0))
                prev = by_run3.get(rk)
                if prev is None:
                    by_run3[rk] = rec
                else:
                    # Prefer completed runs over error runs, then newer UTC timestamp
                    prev_ok = prev.get("online_status") == "completed"
                    cur_ok = rec.get("online_status") == "completed"
                    if (cur_ok and not prev_ok) or (cur_ok == prev_ok and str(rec.get("utc", "")) >= str(prev.get("utc", ""))):
                        by_run3[rk] = rec
            except Exception:
                pass

    raw_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    done_run_keys: set[tuple[str, str, int]] = set()
    for rk, rec in sorted(by_run3.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        done_run_keys.add(rk)
        raw_by_key[(rk[0], rk[1])].append(rec)
    return raw_by_key, done_run_keys, seq_counter


def finalize_outputs(
    out_dir: Path,
    cold_export_dir: Path,
    roster: list[dict[str, Any]],
    origin_by_key: dict[tuple[str, str], dict[str, Any]],
    raw_by_key: dict[tuple[str, str], list[dict[str, Any]]],
    profiles_path: Path,
    *,
    write_repo_profiles: bool = False,
) -> dict[str, Any]:
    raw_doc = json.loads(profiles_path.read_text(encoding="utf-8"))
    orig_list: list[dict[str, Any]] = list(raw_doc["profiles"] if isinstance(raw_doc, dict) else raw_doc)
    orig_keys_present = {(str(o["benchmark"]).strip(), str(o.get("task_id") or o.get("case_id")).strip()) for o in orig_list}
    for it in roster:
        if it.get("in_385_pool") and (it["benchmark"], it["case_id"]) not in orig_keys_present:
            orig_entry = origin_by_key.get((it["benchmark"], it["case_id"]))
            if orig_entry:
                orig_list.append(dict(orig_entry))
                orig_keys_present.add((it["benchmark"], it["case_id"]))

    aligned_6fam: list[dict[str, Any]] = []
    native_6fam: list[dict[str, Any]] = []
    ratios_by_fam: dict[str, list[float]] = defaultdict(list)
    cvs_multi: list[float] = []
    itl_all: list[float] = []

    for orig in orig_list:
        fam = str(orig["benchmark"]).strip()
        cid = str(orig.get("task_id") or orig.get("case_id")).strip()
        key = (fam, cid)
        runs = sorted(raw_by_key.get(key, []), key=lambda r: int(r["pass_idx"]))
        if not runs or all(float(r.get("solo_agent_s") or 0) <= 0 for r in runs):
            aligned_6fam.append(dict(orig))
            native_6fam.append(dict(orig))
            continue

        agg = aggregate_task_runs(runs)
        orig_solo = float(orig.get("solo_agent_s") or 0.0)
        ratio = round(agg["solo_agent_s"] / orig_solo, 4) if orig_solo > 0 and agg["solo_agent_s"] > 0 else None
        if ratio is not None and float(orig.get("pass_rate") or 0.0) == 1.0 and agg["any_passed"]:
            ratios_by_fam[fam].append(ratio)
        if agg["num_runs"] >= 2 and agg["any_passed"]:
            cvs_multi.append(agg["agent_s_cv"])
        if agg["median_itl_ms"] is not None:
            itl_all.append(agg["median_itl_ms"])

        base_updated = dict(orig)
        base_updated.update(
            {
                "num_runs": agg["num_runs"],
                "num_passed": agg["num_passed"],
                "solo_agent_s": agg["solo_agent_s"],
                "solo_e2e_s": agg["solo_e2e_s"],
                "agent_s_min": agg["agent_s_min"],
                "agent_s_max": agg["agent_s_max"],
                "agent_s_cv": agg["agent_s_cv"],
                "duration_tier": agg["duration_tier"],
                "first_turn_prompt_tokens": agg["first_turn_prompt_tokens"],
                "max_prompt_tokens": agg["max_prompt_tokens"],
                "max_prompt_jump_tokens": agg["max_prompt_jump_tokens"],
                "tool_wait_s_median": agg["tool_wait_s_median"],
                "tool_wait_ratio_median": agg["tool_wait_ratio_median"],
                "peak_kv_cache_pct": agg["peak_kv_cache_pct"],
                "max_solo_preemptions": agg["max_solo_preemptions"],
                "origin_solo_agent_s": orig_solo,
                "nscc_vs_origin_ratio": ratio,
                "nscc_raw_pass_rate": agg["raw_pass_rate"],
            }
        )
        if fam == "tac":
            base_updated["llm_calls"] = int(round(agg["llm_calls_median"]))
            base_updated["tool_calls"] = int(round(agg["tool_calls_median"]))
            base_updated["input_tokens"] = agg["total_input_tokens_median"]
            base_updated["output_tokens"] = agg["total_output_tokens_median"]
            base_updated["mean_score"] = agg["mean_score"]
        else:
            base_updated["llm_calls_median"] = agg["llm_calls_median"]
            base_updated["total_input_tokens_median"] = agg["total_input_tokens_median"]
            base_updated["total_output_tokens_median"] = agg["total_output_tokens_median"]

        p_aligned = dict(base_updated)
        p_aligned["pass_rate"] = float(orig.get("pass_rate") or 0.0)
        aligned_6fam.append(p_aligned)

        p_native = dict(base_updated)
        p_native["pass_rate"] = float(agg["raw_pass_rate"])
        native_6fam.append(p_native)

    now_iso = utc_now()
    fams_present = sorted({str(p["benchmark"]) for p in native_6fam})
    calibrated_label = "NSCC-GZ 6x A800 80GB PCIe (vLLM 0.34.0)"

    def _make_doc(profs: list[dict[str, Any]], mode_str: str) -> dict[str, Any]:
        fams = sorted({str(p["benchmark"]) for p in profs})
        return {
            **(raw_doc if isinstance(raw_doc, dict) else {}),
            "model": DEFAULT_MODEL_ID,
            "families": fams,
            "calibrated_on": calibrated_label,
            "mode": mode_str,
            "updated_utc": now_iso,
            "num_profiles": len(profs),
            "total_profiles": len(profs),
            "profiles": profs,
        }

    doc_6_aligned = _make_doc(aligned_6fam, "v034_6family_origin_solvable_aligned")
    doc_6_native = _make_doc(native_6fam, "nscc_native_strict_100pct_pass_rate")
    aligned_5fam = [p for p in aligned_6fam if p["benchmark"] != "hotpotqa"]
    native_5fam = [p for p in native_6fam if p["benchmark"] != "hotpotqa"]
    doc_5_aligned = _make_doc(aligned_5fam, "v034_5family_origin_solvable_aligned")
    doc_5_native = _make_doc(native_5fam, "nscc_native_strict_100pct_pass_rate")

    out_dir.mkdir(parents=True, exist_ok=True)
    local_6_native = out_dir / "solo_profiles_6family_nscc_native.json"
    local_6_aligned = out_dir / "solo_profiles_6family_nscc_aligned.json"
    local_5_native = out_dir / "solo_profiles_5family_nscc_native.json"
    local_5_aligned = out_dir / "solo_profiles_5family_nscc_aligned.json"
    atomic_write_json(local_6_native, doc_6_native)
    atomic_write_json(local_6_aligned, doc_6_aligned)
    atomic_write_json(local_5_native, doc_5_native)
    atomic_write_json(local_5_aligned, doc_5_aligned)

    if write_repo_profiles:
        repo_data_dir = profiles_path.parent
        atomic_write_json(repo_data_dir / "solo_profiles_6family_nscc_native.json", doc_6_native)
        atomic_write_json(repo_data_dir / "solo_profiles_6family_nscc_aligned.json", doc_6_aligned)
        atomic_write_json(repo_data_dir / "solo_profiles_5family_nscc_native.json", doc_5_native)
        atomic_write_json(repo_data_dir / "solo_profiles_5family_nscc_aligned.json", doc_5_aligned)

    all_csv_path = out_dir / "all_450_nscc_v034_solo_summary.csv"
    tac_csv_path = out_dir / "tac_153_nscc_v034_results.csv"
    csv_cols = [
        "batch_name", "benchmark", "case_id", "in_385_pool", "services",
        "origin_pass_rate", "origin_solo_s", "num_runs", "num_passed", "raw_pass_rate",
        "mean_score", "solo_agent_s", "agent_s_min", "agent_s_max", "agent_s_cv",
        "nscc_vs_origin_ratio", "llm_calls_median", "total_input_tokens_median",
        "total_output_tokens_median", "tool_wait_s_median", "median_ttft_ms", "median_itl_ms",
        "max_solo_preemptions", "all_audits_passed", "last_online_status", "last_grade_status", "last_error",
    ]
    all_rows_out: list[dict[str, Any]] = []
    for item in roster:
        fam = item["benchmark"]
        cid = item["case_id"]
        runs = sorted(raw_by_key.get((fam, cid), []), key=lambda r: int(r["pass_idx"]))
        if not runs:
            continue
        agg = aggregate_task_runs(runs)
        last = runs[-1]
        in_pool = bool(item.get("in_385_pool", True))
        orig_s = float(item["origin_solo_s"]) if in_pool else None
        ratio = round(agg["solo_agent_s"] / orig_s, 4) if (orig_s and orig_s > 0 and agg["solo_agent_s"] > 0) else ""
        svcs = "+".join((item.get("tac_spec") or {}).get("services", []))
        row_d = {
            "batch_name": item["batch_name"],
            "benchmark": fam,
            "case_id": cid,
            "in_385_pool": in_pool,
            "services": svcs,
            "origin_pass_rate": item["origin_pass_rate"] if in_pool else "",
            "origin_solo_s": orig_s if orig_s is not None else "",
            "num_runs": agg["num_runs"],
            "num_passed": agg["num_passed"],
            "raw_pass_rate": agg["raw_pass_rate"],
            "mean_score": agg["mean_score"],
            "solo_agent_s": agg["solo_agent_s"],
            "agent_s_min": agg["agent_s_min"],
            "agent_s_max": agg["agent_s_max"],
            "agent_s_cv": agg["agent_s_cv"],
            "nscc_vs_origin_ratio": ratio,
            "llm_calls_median": agg["llm_calls_median"],
            "total_input_tokens_median": agg["total_input_tokens_median"],
            "total_output_tokens_median": agg["total_output_tokens_median"],
            "tool_wait_s_median": agg["tool_wait_s_median"],
            "median_ttft_ms": agg["median_ttft_ms"] or "",
            "median_itl_ms": agg["median_itl_ms"] or "",
            "max_solo_preemptions": agg["max_solo_preemptions"],
            "all_audits_passed": agg["all_audits_passed"],
            "last_online_status": last.get("online_status"),
            "last_grade_status": last.get("grade_status"),
            "last_error": (str(last.get("error") or "")[:200]).replace("\n", " "),
        }
        all_rows_out.append(row_d)

    for target_csv, subset in [
        (all_csv_path, all_rows_out),
        (tac_csv_path, [r for r in all_rows_out if r["benchmark"] == "tac"]),
    ]:
        with target_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=csv_cols)
            w.writeheader()
            w.writerows(subset)

    all_raw = [r for arr in raw_by_key.values() for r in arr]
    completed_raw = [r for r in all_raw if r.get("online_status") == "completed"]
    audit_ok_raw = [r for r in completed_raw if (r.get("trace_audit") or {}).get("audit_passed")]
    preempt_raw = [r for r in completed_raw if int(r.get("solo_preemptions") or 0) > 0]

    tier1_keys = [k for k, o in origin_by_key.items() if float(o.get("pass_rate") or 0.0) == 1.0]
    tier1_done = [k for k in tier1_keys if k in raw_by_key]
    tier1_pass_any = [k for k in tier1_done if any(r.get("passed") for r in raw_by_key[k])]
    tier1_strict = [
        k
        for k in tier1_done
        if aggregate_task_runs(raw_by_key[k])["raw_pass_rate"] == 1.0
    ]

    all_ratios = [x for arr in ratios_by_fam.values() for x in arr]
    lines_md = [
        "# 广州超算（NSCC 6×A800, vLLM 0.34.0）全六家族 Solo 标定验收报告",
        "",
        f"- **生成时间（UTC）**：`{now_iso}`",
        f"- **覆盖家族**：`{', '.join(fams_present)}`",
        f"- **覆盖独立可运行题目数**：`{len(raw_by_key)} / {len(roster)}` 题 | **累计执行独立冷缓存 Solo 轮次**：`{len(all_raw)}` 轮",
        f"- **在线正常完成轮次**：`{len(completed_raw)} / {len(all_raw)}` | **四方数据通路 100% 守恒轮次**：`{len(audit_ok_raw)} / {len(completed_raw)}`",
        f"- **单任务自抢占异常轮次（`preemptions > 0`）**：`{len(preempt_raw)}` 轮",
        f"- **历史可解题在 vLLM 0.34.0 复现通过**：Pass@K `{len(tier1_pass_any)} / {len(tier1_done)}`，Strict 100% `{len(tier1_strict)} / {len(tier1_done)}`",
        f"- **多轮重复标定（`N >= 2`）题目中位变异系数 `median(CV)`**：`{statistics.median(cvs_multi):.4f}`（共 `{len(cvs_multi)}` 题）"
        if cvs_multi
        else "- **多轮重复标定**：待完成",
        f"- **全任务单步 Decode 中位延迟 `median(ITL)`**：`{statistics.median(itl_all):.3f} ms/tok`" if itl_all else "",
        "",
        "## 1. vLLM 0.34.0 vs 旧版基线耗时比值（`v0.34 solo_agent_s / Prior solo_agent_s`）",
        "",
        "| 家族 | 对齐可解题数 | 比值 P10 | **比值中位数 (P50)** | 比值 P90 | 均值 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fam in sorted(ratios_by_fam):
        arr = ratios_by_fam[fam]
        if arr:
            lines_md.append(
                f"| `{fam}` | {len(arr)} | {nearest_rank_quantile(arr, 0.10):.3f}× | **{nearest_rank_quantile(arr, 0.50):.3f}×** | {nearest_rank_quantile(arr, 0.90):.3f}× | {statistics.mean(arr):.3f}× |"
            )
    if all_ratios:
        lines_md.append(
            f"| **全家族总计** | **{len(all_ratios)}** | **{nearest_rank_quantile(all_ratios, 0.10):.3f}×** | **{nearest_rank_quantile(all_ratios, 0.50):.3f}×** | **{nearest_rank_quantile(all_ratios, 0.90):.3f}×** | **{statistics.mean(all_ratios):.3f}×** |"
        )

    lines_md.extend(
        [
            "",
            "## 2. 七大批次逐项完成与通过统计",
            "",
            "| 批次 | 总题数 | 已测题数 | Strict 100% 通过题数 | 至少 1 轮通过题数 | 累计运行轮次 | 四方审计通过轮次 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    by_batch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in roster:
        by_batch[it["batch_name"]].append(it)
    for bname, items in by_batch.items():
        done_items = [it for it in items if (it["benchmark"], it["case_id"]) in raw_by_key]
        strict_items = [
            it
            for it in done_items
            if aggregate_task_runs(raw_by_key[(it["benchmark"], it["case_id"])])["raw_pass_rate"] == 1.0
        ]
        pass_items = [
            it
            for it in done_items
            if any(r.get("passed") for r in raw_by_key[(it["benchmark"], it["case_id"])])
        ]
        b_runs = [r for it in done_items for r in raw_by_key[(it["benchmark"], it["case_id"])]]
        b_aud_ok = [r for r in b_runs if (r.get("trace_audit") or {}).get("audit_passed")]
        lines_md.append(
            f"| `{bname}` | {len(items)} | {len(done_items)} | {len(strict_items)} | {len(pass_items)} | {len(b_runs)} | {len(b_aud_ok)} / {len(b_runs)} |"
        )

    report_path = out_dir / "SOLO_EQUIVALENCE_REPORT.md"
    report_path.write_text("\n".join(lines_md) + "\n", encoding="utf-8")

    for src_f in (local_6_native, local_6_aligned, local_5_native, local_5_aligned, all_csv_path, tac_csv_path, report_path):
        write_healthy_lustre_file(src_f, cold_export_dir / src_f.name)

    strict_solvable_6fam = sum(1 for p in native_6fam if float(p.get("pass_rate") or 0.0) == 1.0)
    return {
        "updated_utc": now_iso,
        "unique_tasks_calibrated": len(raw_by_key),
        "total_runs": len(all_raw),
        "audit_passed_runs": len(audit_ok_raw),
        "strict_solvable_6fam": strict_solvable_6fam,
        "tier1_reproduced_any": f"{len(tier1_pass_any)}/{len(tier1_done)}",
        "tier1_reproduced_strict": f"{len(tier1_strict)}/{len(tier1_done)}",
        "overall_median_ratio": round(nearest_rank_quantile(all_ratios, 0.50) or 1.0, 4) if all_ratios else None,
        "native_6family_profiles_path": str(
            (profiles_path.parent / "solo_profiles_6family_nscc_native.json") if write_repo_profiles else local_6_native
        ),
        "aligned_6family_profiles_path": str(
            (profiles_path.parent / "solo_profiles_6family_nscc_aligned.json") if write_repo_profiles else local_6_aligned
        ),
        "report_path": str(report_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("BENCH_RUNTIME_ROOT", "/var/tmp/hitsz_miaozhang_1/agent_serving_rt"))
        / "runs/nscc-solo-v034",
    )
    ap.add_argument(
        "--cold-export-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "BENCH_COLD_ROOT",
                "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving",
            )
        )
        / "exports/nscc_solo_v034",
    )
    ap.add_argument("--profiles-path", type=Path, default=SOLO_PROFILES_PATH)
    ap.add_argument(
        "--slice-spec",
        type=str,
        default="all",
        help="Comma-separated <target>[:<idx>/<num>] slice (e.g. 'bfcl:0/2' or 'hotpotqa:0/2,tau:0/2')",
    )
    ap.add_argument("--worker-tag", type=str, default="", help="Identifier for multi-GPU barrier & status files")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gateway-port", type=int, default=None)
    ap.add_argument("--vllm-port", type=int, default=None)
    ap.add_argument("--warmup-barrier-dir", type=Path, default=None)
    ap.add_argument("--warmup-barrier-count", type=int, default=1)
    ap.add_argument("--warmup-barrier-timeout-s", type=float, default=900.0)
    ap.add_argument(
        "--merge-raw-dirs",
        type=str,
        default="",
        help="Comma-separated extra raw_runs directories to aggregate in --finalize-only mode",
    )
    ap.add_argument(
        "--write-repo-profiles",
        action="store_true",
        help="Write aggregated solo_profiles_{6,5}family_nscc_{native,aligned}.json into data/",
    )
    ap.add_argument("--skip-golden-probes", action="store_true", help="Skip N=4,5 extra passes on GOLDEN_PROBE_KEYS")
    ap.add_argument("--max-hours", type=float, default=13.6)
    ap.add_argument("--roster-check", action="store_true", help="Validate 450-task roster & slice selection then exit")
    ap.add_argument("--finalize-only", action="store_true", help="Aggregate existing raw_runs and write reports")
    args = ap.parse_args()

    os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    os.environ["BENCH_WAIT_FOR_IDLE_GPU"] = "1"
    os.environ["TAC_IMMEDIATE_SERIAL_GRADE"] = "1"

    full_roster, origin_by_key = build_full_roster(args.profiles_path)
    roster = select_roster_slice(full_roster, args.slice_spec)
    worker_tag = args.worker_tag or f"gpu{args.gpu}_{safe_slug(args.slice_spec)}"

    has_tac = any(it["benchmark"] == "tac" for it in roster)
    has_shared_tac = any(it["uses_shared_tac"] for it in roster)
    needs_ext_judge = any(it["benchmark"] in ("tau", "tac") for it in roster)
    judge_cfg = resolve_judge_config(needs_llm_judge=needs_ext_judge) if needs_ext_judge else {"base_url": "N/A", "model": "N/A"}

    if args.roster_check:
        batch_counts = Counter(it["batch_name"] for it in roster)
        print(f"Full 6-family roster: {len(full_roster)} tasks | Selected slice ('{args.slice_spec}'): {len(roster)} tasks")
        for bname, cnt in batch_counts.items():
            print(f"  {bname:24s}: {cnt:3d}")
        print(f"External Judge config: base_url={judge_cfg['base_url']} model={judge_cfg['model']}")
        print(f"Local model dir symlinks: {sum(1 for p in Path(DEFAULT_MODEL_PATH).iterdir() if p.is_symlink())}")
        return 0

    out_dir = args.out_dir.resolve()
    raw_dir = out_dir / "raw_runs"
    workspaces_dir = out_dir / "workspaces"
    raw_dir.mkdir(parents=True, exist_ok=True)
    workspaces_dir.mkdir(parents=True, exist_ok=True)

    extra_raw_dirs = [Path(p.strip()).resolve() for p in args.merge_raw_dirs.split(",") if p.strip()]
    raw_by_key, done_run_keys, seq_counter = load_merged_raw_runs([raw_dir, *extra_raw_dirs])

    if args.finalize_only:
        summary = finalize_outputs(
            out_dir,
            args.cold_export_dir,
            full_roster if extra_raw_dirs or args.slice_spec == "all" else roster,
            origin_by_key,
            raw_by_key,
            args.profiles_path,
            write_repo_profiles=args.write_repo_profiles,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    stop_requested = False

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        print(f"[signal] Received signal {signum}; will stop cleanly after current task...", flush=True)
        stop_requested = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    start_mono = time.monotonic()
    deadline_mono = start_mono + args.max_hours * 3600.0
    sut = SUTController(out_dir, args.gpu, gateway_port=args.gateway_port, vllm_port=args.vllm_port)
    progress_jsonl = out_dir / "progress.jsonl"
    live_status_path = out_dir / "live-status.json"
    cold_status_name = f"live-status-{safe_slug(worker_tag)}.json"
    runs_executed_this_session = 0

    def _save_run_and_checkpoint(rec: dict[str, Any], phase_label: str) -> None:
        nonlocal runs_executed_this_session
        fam = str(rec["benchmark"])
        cid = str(rec["case_id"])
        pidx = int(rec["pass_idx"])
        fname = f"{fam}__{safe_slug(cid)}__pass{pidx}.json"
        fpath = raw_dir / fname
        atomic_write_json(fpath, rec)
        done_run_keys.add((fam, cid, pidx))
        raw_by_key[(fam, cid)] = [r for r in raw_by_key[(fam, cid)] if int(r["pass_idx"]) != pidx] + [rec]
        runs_executed_this_session += 1

        compact = {
            "utc": rec["utc"],
            "worker_tag": worker_tag,
            "phase": phase_label,
            "pass_idx": pidx,
            "seq_id": rec["seq_id"],
            "benchmark": fam,
            "case_id": cid,
            "online_status": rec["online_status"],
            "grade_status": rec["grade_status"],
            "passed": rec["passed"],
            "score": rec["score"],
            "solo_agent_s": rec["solo_agent_s"],
            "llm_calls": rec["llm_calls"],
            "audit_passed": (rec.get("trace_audit") or {}).get("audit_passed"),
        }
        with progress_jsonl.open("a", encoding="utf-8") as pf:
            pf.write(json.dumps(compact, ensure_ascii=False) + "\n")

        slice_keys = {(it["benchmark"], it["case_id"]) for it in roster}
        slice_recs = [r for k, arr in raw_by_key.items() if k in slice_keys for r in arr]
        elapsed_h = round((time.monotonic() - start_mono) / 3600.0, 3)
        status_doc = {
            "updated_utc": utc_now(),
            "worker_tag": worker_tag,
            "slice_spec": args.slice_spec,
            "gpu": args.gpu,
            "current_phase": phase_label,
            "elapsed_hours": elapsed_h,
            "max_hours": args.max_hours,
            "unique_tasks_touched": sum(1 for k in slice_keys if k in raw_by_key),
            "total_slice_tasks": len(roster),
            "total_completed_runs": len(slice_recs),
            "pass1_done": sum(1 for it in roster if (it["benchmark"], it["case_id"], 1) in done_run_keys),
            "pass2_done": sum(1 for it in roster if (it["benchmark"], it["case_id"], 2) in done_run_keys),
            "pass3_done": sum(1 for it in roster if (it["benchmark"], it["case_id"], 3) in done_run_keys),
            "pass4_5_probes_done": sum(
                1 for it in roster for p in (4, 5) if (it["benchmark"], it["case_id"], p) in done_run_keys
            ),
            "audit_passed_runs": sum(1 for r in slice_recs if (r.get("trace_audit") or {}).get("audit_passed")),
            "passed_runs": sum(1 for r in slice_recs if r.get("passed")),
            "last_task": f"{fam}:{cid} (pass {pidx}, solo={rec['solo_agent_s']}s, passed={rec['passed']})",
        }
        atomic_write_json(live_status_path, status_doc)
        print(
            f"[{worker_tag} | {phase_label} | seq={rec['seq_id']:04d} | {elapsed_h:5.2f}h] "
            f"{fam}:{cid} (pass={pidx}) -> status={rec['online_status']}/{rec['grade_status']} "
            f"passed={rec['passed']} score={rec['score']} solo={rec['solo_agent_s']:.2f}s "
            f"calls={rec['llm_calls']} audit={(rec.get('trace_audit') or {}).get('audit_passed')}",
            flush=True,
        )

        write_healthy_lustre_file(fpath, args.cold_export_dir / "raw_runs" / fname)
        if runs_executed_this_session % 10 == 0:
            write_healthy_lustre_file(live_status_path, args.cold_export_dir / cold_status_name)

    def _should_continue() -> bool:
        if stop_requested:
            return False
        if time.monotonic() >= deadline_mono:
            print(f"[budget] Reached max_hours={args.max_hours}h wall-clock budget; wrapping up cleanly.", flush=True)
            return False
        return True

    def _run_queue(items: list[dict[str, Any]], pass_idx: int, phase_label: str, *, retry_origin_solvable_on_err: bool = False) -> None:
        nonlocal seq_counter
        for item in items:
            if not _should_continue():
                break
            key3 = (item["benchmark"], item["case_id"], pass_idx)
            if key3 in done_run_keys:
                continue
            seq_counter += 1
            rec = run_one_item(item, pass_idx, seq_counter, sut, workspaces_dir)
            if retry_origin_solvable_on_err and rec["online_status"] == "error" and item.get("origin_pass_rate", 0.0) == 1.0:
                print(f"  [self-heal] Retrying unexpected error on origin-solvable task {item['benchmark']}:{item['case_id']}...", flush=True)
                seq_counter += 1
                rec = run_one_item(item, pass_idx, seq_counter, sut, workspaces_dir)
            _save_run_and_checkpoint(rec, phase_label)

    roster_by_key = {(it["benchmark"], it["case_id"]): it for it in roster}

    try:
        # Boot & warm up SUT up front, then synchronize on optional host warmup barrier before timing any task
        if roster:
            sut.ensure_ready()
            if args.warmup_barrier_dir is not None and args.warmup_barrier_count > 1:
                waited_s = wait_at_barrier(
                    args.warmup_barrier_dir.resolve(),
                    "sut_warmup_ready",
                    safe_slug(worker_tag),
                    args.warmup_barrier_count,
                    timeout_s=args.warmup_barrier_timeout_s,
                )
                print(
                    f"[barrier] All {args.warmup_barrier_count} co-located SUTs warm & ready "
                    f"(barrier wait {waited_s:.2f}s); starting online Solo calibration.",
                    flush=True,
                )

        isolated_all = [it for it in roster if not it["uses_shared_tac"]]
        shared_all = [it for it in roster if it["uses_shared_tac"]]

        _run_queue(isolated_all, 1, "Pass1-Isolated", retry_origin_solvable_on_err=True)
        if _should_continue() and shared_all:
            _run_queue(shared_all, 1, "Pass1-TACShared", retry_origin_solvable_on_err=False)
            print("[Pass 1] Stopping shared GitLab/Plane daemons before isolated multi-run passes...", flush=True)
            stop_tac_shared_services()
            stop_tac_judge_server()

        solvable_isolated = [
            it
            for it in isolated_all
            if it["origin_pass_rate"] == 1.0
            or any(r.get("passed") for r in raw_by_key.get((it["benchmark"], it["case_id"]), []))
        ]
        for p_idx in (2, 3):
            if not _should_continue():
                break
            _run_queue(solvable_isolated, p_idx, f"Pass{p_idx}-CorePoolN3", retry_origin_solvable_on_err=True)

        if not args.skip_golden_probes:
            probe_items = [roster_by_key[k] for k in GOLDEN_PROBE_KEYS if k in roster_by_key]
            for p_idx in (4, 5):
                if not _should_continue():
                    break
                _run_queue(probe_items, p_idx, f"Pass{p_idx}-GoldenProbesN5", retry_origin_solvable_on_err=True)

        solvable_shared = [
            it
            for it in shared_all
            if any(r.get("passed") for r in raw_by_key.get((it["benchmark"], it["case_id"]), []))
        ]
        for p_idx in (2, 3):
            if not _should_continue():
                break
            if solvable_shared:
                _run_queue(solvable_shared, p_idx, f"Pass{p_idx}-TACSharedN3", retry_origin_solvable_on_err=False)
        if solvable_shared:
            stop_tac_shared_services()
            stop_tac_judge_server()

    finally:
        print(f"[teardown:{worker_tag}] Stopping SUT...", flush=True)
        sut.stop()
        if has_shared_tac:
            try:
                stop_tac_shared_services()
            except Exception:
                pass
        if has_tac:
            try:
                stop_tac_judge_server()
            except Exception:
                pass

    final_summary = finalize_outputs(
        out_dir,
        args.cold_export_dir,
        roster,
        origin_by_key,
        raw_by_key,
        args.profiles_path,
        write_repo_profiles=args.write_repo_profiles,
    )
    if live_status_path.is_file():
        write_healthy_lustre_file(live_status_path, args.cold_export_dir / cold_status_name)
    print(f"=== SOLO SLICE SUMMARY ({worker_tag}) ===", flush=True)
    print(json.dumps(final_summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
