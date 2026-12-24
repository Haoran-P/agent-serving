"""Duru Runtime Worker Scheduler Hook (`arXiv:2611.23558 §5.4, Algorithm 1 ScheduleWaiting(Q)`).

Loaded at `PYTHONPATH[0]` inside the `vLLM 0.34.0` subprocess via `VllmEngineAdapter`:
  1. Fail-fast chaining of L1 `bench/probes/vllm_shim/sitecustomize.py` (`replay_moe` zero-drift probe)
     and `m3p_sitecustomize/sitecustomize.py` (NO silent `except Exception: pass`!).
  2. Live `float64` `U_bar(t)` Priority Refresh (`ScheduleWaiting(Q)`):
     - Reads Gateway's lock-free `mmap` table (`DURU_SHM_PATH`) using `slot_id = orig_prio & 4095`.
     - Sorts `waiting._heap` in decreasing `U_bar(t)` (tie-break by `arrival_time`) with unique
       temporary integer priorities `-2_000_000 + rank`, eliminating all quantization bucket collisions.
  3. Non-Preemptive KV-Capacity Backfill (`if KV allocation succeeds: schedule q; else: defer q`):
     - Vanilla `vLLM 0.34.0` (`scheduler.py:1516-1523`) executes `break` when the head waiting request
       exceeds free KV blocks, causing head-of-line blocking.
     - Using `kv_cache_manager.block_pool.get_num_free_blocks()` and side-effect-free
       `kv_cache_manager.get_num_cached_tokens(r)`, Duru temporarily defers oversized waiting candidates
       into `held_waiting` for the current step so smaller fitting candidates behind them backfill unused KV!
  4. Atomic `duru-runtime-proof.json` telemetry verification (`Gate 2`).
"""
from __future__ import annotations

import atexit
import heapq
import importlib.abc
import json
import math
import mmap
import os
from pathlib import Path
import runpy
import struct
import sys
import time
from typing import Any

SHM_MAGIC = b"DURU0001"
SHM_MAX_SLOTS = 4096
_HDR_STRUCT = struct.Struct("<8sddii32x")
_SLOT_STRUCT = struct.Struct("<dddd")
SHM_TOTAL_BYTES = _HDR_STRUCT.size + SHM_MAX_SLOTS * _SLOT_STRUCT.size
PRIO_SLOT_MOD = 4096


class _ReadonlyShmReader:
    def __init__(self, path_str: str) -> None:
        self.path_str = path_str
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None

    def _try_open(self) -> bool:
        if self._mm is not None:
            return True
        if not self.path_str:
            return False
        try:
            p = Path(self.path_str)
            if p.is_file() and p.stat().st_size >= SHM_TOTAL_BYTES:
                fd = os.open(str(p), os.O_RDONLY)
                self._fd = fd
                self._mm = mmap.mmap(fd, SHM_TOTAL_BYTES, access=mmap.ACCESS_READ)
                return True
        except Exception:
            return False
        return False

    def read_live_u_bar(self, slot_id: int, now_mono_s: float) -> float | None:
        if not (0 < slot_id < SHM_MAX_SLOTS) or not self._try_open() or self._mm is None:
            return None
        try:
            magic, vps_s, last_mono_s, active_roots, max_slot = _HDR_STRUCT.unpack_from(self._mm, 0)
            if magic != SHM_MAGIC or slot_id > max_slot:
                return None
            off = _HDR_STRUCT.size + slot_id * _SLOT_STRUCT.size
            banked_e, active_since_vps, denom_w, active_flag = _SLOT_STRUCT.unpack_from(self._mm, off)
            if denom_w <= 0.0:
                return None
            eff_vps = vps_s
            if active_roots > 0 and now_mono_s > last_mono_s:
                eff_vps += (now_mono_s - last_mono_s) / float(active_roots)
            ent = banked_e + ((eff_vps - active_since_vps) if active_flag > 0.5 else 0.0)
            return max(0.0, ent) / max(1e-4, denom_w)
        except Exception:
            return None

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = None


def _decode_fallback_u_bar_from_prio(prio_int: int) -> float:
    rank = max(1, min(200_000, prio_int // PRIO_SLOT_MOD))
    ratio = 200_000.0 / float(rank)
    if ratio <= 1.0:
        return 0.0
    return math.expm1((ratio - 1.0) / 2.5)


def _flush_runtime_proof(stats: dict[str, Any]) -> None:
    proof_p_str = os.environ.get("DURU_RUNTIME_PROOF_PATH", "").strip()
    if not proof_p_str:
        return
    try:
        p = Path(proof_p_str)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        payload = dict(stats)
        payload["updated_epoch"] = time.time()
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
    except Exception as exc:
        sys.stderr.write(f"[DURU-KERNEL-HOOK] Failed flushing proof to {proof_p_str}: {exc}\n")
        sys.stderr.flush()


def _estimate_req_new_blocks_needed(
    sched: Any,
    req: Any,
    rem_tok_budget: int,
    block_size: int,
) -> tuple[int, int]:
    """Side-effect-free lower-bound on free KV blocks required to admit/continue `req` this step.

    Returns `(min_free_blocks_needed, step_new_tokens)`.
    """
    tot_tok = int(getattr(req, "num_tokens", None) or getattr(req, "num_prompt_tokens", 1) or 1)
    comp_tok = int(getattr(req, "num_computed_tokens", 0) or 0)
    kvm = getattr(sched, "kv_cache_manager", None)

    if comp_tok == 0 and kvm is not None and hasattr(kvm, "get_num_cached_tokens"):
        try:
            cached_tok = int(kvm.get_num_cached_tokens(req) or 0)
        except Exception:
            cached_tok = 0
    else:
        cached_tok = comp_tok

    uncached = max(1, tot_tok - cached_tok)
    step_new = min(uncached, max(1, rem_tok_budget))
    # New uncached tokens beyond cached prefix strictly require at least `floor(step_new / block_size)` fresh blocks
    strictly_new_blocks = step_new // max(1, block_size)
    return strictly_new_blocks, step_new


def wrap_vllm_scheduler_class(sched_cls: Any) -> Any:
    """Wrap `vllm.v1.core.sched.scheduler.Scheduler.schedule` with `Duru Algorithm 1 ScheduleWaiting`."""
    if getattr(sched_cls, "_duru_kernel_hooked", False):
        return sched_cls

    orig_schedule = sched_cls.schedule
    worker_fcfs_only = os.environ.get("DURU_WORKER_FCFS_ONLY", "0") == "1"
    shm_reader = _ReadonlyShmReader(os.environ.get("DURU_SHM_PATH", "").strip())
    sched_cls._duru_shm_reader = shm_reader
    atexit.register(shm_reader.close)

    sys.stderr.write(
        f"[DURU-KERNEL-HOOK] Hooked {sched_cls.__module__}.{sched_cls.__qualname__}.schedule "
        f"in pid={os.getpid()} (FCFS_ONLY={worker_fcfs_only}, SHM={os.environ.get('DURU_SHM_PATH','')})\n"
    )
    sys.stderr.flush()

    def _duru_kernel_schedule(self: Any, *args: Any, **kwargs: Any) -> Any:
        saved_prios: list[tuple[Any, int]] = []
        held_waiting: list[Any] = []
        waiting_q = getattr(self, "waiting", None)
        running_q = getattr(self, "running", None)

        heap_list: list[Any] | None = None
        if waiting_q is not None:
            if hasattr(waiting_q, "_heap") and isinstance(waiting_q._heap, list):
                heap_list = waiting_q._heap
            elif isinstance(waiting_q, list):
                heap_list = waiting_q

        stats: dict[str, Any] = getattr(self, "_duru_stats", None)
        if stats is None:
            stats = {
                "hook_active": True,
                "hook_pid": os.getpid(),
                "sched_class": f"{sched_cls.__module__}.{sched_cls.__qualname__}",
                "worker_fcfs_only": worker_fcfs_only,
                "schedule_steps": 0,
                "waiting_reorder_steps": 0,
                "shm_live_score_reads": 0,
                "kv_backfill_defer_steps": 0,
                "kv_backfill_deferred_reqs": 0,
                "peak_running_reqs": 0,
                "peak_waiting_reqs": 0,
            }
            self._duru_stats = stats
            atexit.register(_flush_runtime_proof, stats)

        try:
            stats["schedule_steps"] += 1
            n_run = len(running_q) if running_q is not None else 0
            n_wait = len(heap_list) if heap_list is not None else 0
            if n_run > stats["peak_running_reqs"]:
                stats["peak_running_reqs"] = n_run
            if n_wait > stats["peak_waiting_reqs"]:
                stats["peak_waiting_reqs"] = n_wait

            if (not worker_fcfs_only) and heap_list is not None and n_wait >= 1:
                now_mono = time.monotonic()
                sched_cfg = getattr(self, "scheduler_config", None)
                max_seqs = int(getattr(self, "max_num_running_reqs", 0) or getattr(sched_cfg, "max_num_seqs", 48) or 48)
                max_tok_budget = int(
                    getattr(self, "max_num_scheduled_tokens", 0)
                    or getattr(sched_cfg, "max_num_batched_tokens", 8192)
                    or 8192
                )
                cand_bs: list[int] = []
                for raw_b in (
                    getattr(self, "block_size", None),
                    getattr(getattr(self, "cache_config", None), "block_size", None),
                    getattr(getattr(self, "cache_config", None), "effective_attention_block_size", None),
                ):
                    if isinstance(raw_b, int) and raw_b > 0:
                        cand_bs.append(raw_b)
                kvc = getattr(self, "kv_cache_config", None)
                groups = getattr(kvc, "kv_cache_groups", None) if kvc is not None else None
                if groups:
                    for g in groups:
                        gb = getattr(getattr(g, "kv_cache_spec", None), "block_size", None)
                        if isinstance(gb, int) and gb > 0:
                            cand_bs.append(gb)
                # Use max block_size across hybrid Mamba+Attention groups so `step_new // block_size`
                # remains a strict lower bound on `block_pool` blocks required.
                block_size = max(cand_bs) if cand_bs else 16

                # Estimate remaining token budget after running decodes/prefills
                run_demand = 0
                if running_q:
                    for r in running_q:
                        tot = int(getattr(r, "num_tokens", None) or getattr(r, "num_prompt_tokens", 1) or 1)
                        comp = int(getattr(r, "num_computed_tokens", 0) or 0)
                        if comp < tot:
                            run_demand += min(tot - comp, max_tok_budget)
                        else:
                            run_demand += 1
                rem_tok_budget = max(0, max_tok_budget - run_demand)

                # Query available free KV blocks for non-preemptive Backfill (`Algorithm 1 L265-269`)
                free_blocks: int | None = None
                kvm = getattr(self, "kv_cache_manager", None)
                if kvm is not None and hasattr(kvm, "block_pool") and hasattr(kvm.block_pool, "get_num_free_blocks"):
                    try:
                        free_blocks = int(kvm.block_pool.get_num_free_blocks())
                    except Exception:
                        free_blocks = None

                # Score all waiting requests by live `float64` `U_bar(t)` (`Algorithm 1 L264`)
                scored_reqs: list[tuple[float, float, int, Any]] = []
                for idx, r in enumerate(heap_list):
                    orig_p = int(getattr(r, "priority", 0))
                    slot_id = orig_p % PRIO_SLOT_MOD if orig_p > 0 else 0
                    u_live = shm_reader.read_live_u_bar(slot_id, now_mono) if slot_id > 0 else None
                    if u_live is not None:
                        stats["shm_live_score_reads"] += 1
                    else:
                        u_live = _decode_fallback_u_bar_from_prio(orig_p) if orig_p > 0 else 0.0
                    arr_t = float(getattr(r, "arrival_time", idx))
                    scored_reqs.append((u_live, arr_t, idx, r))

                # Decreasing `U_bar`, tie-breaking by `arrival_time`
                scored_reqs.sort(key=lambda x: (-x[0], x[1], x[2]))

                # Backfill (`else: defer q`): if `n_run > 0` and `n_wait >= 2`, skip oversized candidates
                # that provably exceed `free_blocks` when a smaller candidate behind them fits!
                kept_ordered: list[Any] = []
                if (
                    free_blocks is not None
                    and n_run > 0
                    and n_run < max_seqs
                    and rem_tok_budget > 0
                    and len(scored_reqs) >= 2
                ):
                    reqs_with_need = [
                        (item[3], _estimate_req_new_blocks_needed(self, item[3], rem_tok_budget, block_size)[0])
                        for item in scored_reqs
                    ]
                    min_need = min(nd for _, nd in reqs_with_need)
                    # Strict mathematical lower-bound check: only defer candidates with `nd > free_blocks`
                    # (guaranteed unallocatable this step) when a smaller waiting candidate fits (`min_need <= free_blocks`).
                    if min_need <= free_blocks:
                        for r, nd in reqs_with_need:
                            if nd > free_blocks:
                                held_waiting.append(r)
                            else:
                                kept_ordered.append(r)
                    else:
                        kept_ordered = [item[3] for item in scored_reqs]
                else:
                    kept_ordered = [item[3] for item in scored_reqs]

                if held_waiting:
                    heap_list[:] = kept_ordered
                    stats["kv_backfill_defer_steps"] += 1
                    stats["kv_backfill_deferred_reqs"] += len(held_waiting)

                if len(kept_ordered) >= 1 and (len(kept_ordered) >= 2 or held_waiting):
                    for rank, r in enumerate(kept_ordered):
                        orig_p = int(getattr(r, "priority", 0))
                        saved_prios.append((r, orig_p))
                        r.priority = -2_000_000 + rank
                    heapq.heapify(heap_list)
                    stats["waiting_reorder_steps"] += 1

            if stats["schedule_steps"] == 1 or (stats["schedule_steps"] % 200 == 0):
                _flush_runtime_proof(stats)

            return orig_schedule(self, *args, **kwargs)
        finally:
            if saved_prios:
                for r, orig_p in saved_prios:
                    r.priority = orig_p
            if held_waiting and isinstance(heap_list, list):
                heap_list.extend(held_waiting)
            if (saved_prios or held_waiting) and isinstance(heap_list, list) and len(heap_list) > 1:
                heapq.heapify(heap_list)

    sched_cls.schedule = _duru_kernel_schedule
    sched_cls._duru_kernel_hooked = True
    return sched_cls


def install_duru_kernel_scheduler_hook() -> None:
    if os.environ.get("DURU_VLLM_KERNEL_SCHED", "0") != "1":
        return
    target = "vllm.v1.core.sched.scheduler"
    if target in sys.modules:
        mod = sys.modules[target]
        if not hasattr(mod, "Scheduler"):
            raise RuntimeError(f"[DURU-CRITICAL] {target} loaded without Scheduler class!")
        wrap_vllm_scheduler_class(mod.Scheduler)
        return

    patched: set[str] = set()

    class _DuruSchedulerFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any, target_mod: Any = None) -> Any:
            if fullname != target or fullname in patched:
                return None
            patched.add(fullname)
            spec = None
            for finder in sys.meta_path:
                if finder is self:
                    continue
                fn = getattr(finder, "find_spec", None)
                if fn is not None:
                    spec = fn(fullname, path, target_mod)
                    if spec is not None:
                        break
            if spec is None or spec.loader is None:
                patched.discard(fullname)
                return None
            orig_exec = getattr(spec.loader, "exec_module", None)
            if orig_exec is None:
                return spec

            def _exec_and_hook(module: Any) -> None:
                orig_exec(module)
                if not hasattr(module, "Scheduler"):
                    raise RuntimeError(f"[DURU-CRITICAL] {target} executed without Scheduler class!")
                wrap_vllm_scheduler_class(module.Scheduler)

            spec.loader.exec_module = _exec_and_hook  # type: ignore[method-assign]
            return spec

    sys.meta_path.insert(0, _DuruSchedulerFinder())


def bootstrap_chained_sitecustomize() -> None:
    repo_root = Path(
        os.environ.get(
            "REPO_ROOT",
            "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/hot_bench/repos/agent_serving_benchmark",
        )
    )
    vllm_replay_shim = repo_root / "bench/probes/vllm_shim/sitecustomize.py"
    if not vllm_replay_shim.is_file():
        raise RuntimeError(f"[DURU-CRITICAL] Missing L1 replay shim: {vllm_replay_shim}")
    # Fail-fast execution (NO silent `except: pass`!)
    runpy.run_path(str(vllm_replay_shim), run_name="sitecustomize")

    m3p_shim_env = os.environ.get("POLICY_M3P_SHIM_FILE", "").strip()
    m3p_shim = (
        Path(m3p_shim_env)
        if m3p_shim_env
        else (Path(__file__).resolve().parents[3] / "harness/m3p_sitecustomize/sitecustomize.py")
    )
    if m3p_shim.is_file():
        runpy.run_path(str(m3p_shim), run_name="sitecustomize")

    install_duru_kernel_scheduler_hook()


if __name__ == "sitecustomize":
    bootstrap_chained_sitecustomize()
