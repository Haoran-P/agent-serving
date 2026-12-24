"""100% Literal Official-Source (`UIUC-MLSys/JITServe`) `vLLM V1` Scheduler Hook (`slo_scheduler.py`).

Eliminates ALL custom kernel prefill-pausing / Mamba-chunking patches:
  1. **Zero Custom Prefill Yielding / Zero 1-Chunk Throttling (`slo_scheduler.py` L975-980 & L1071-1107)**:
     - `normal_prefills` 8-step pausing and 1-chunk `Type-1` prefill throttling are completely removed!
     - Running decodes and prefills consume `max_num_batched_tokens = 8192` under standard `vLLM` rules
       (identical to `vLLM 基线 NoOp`, zero `--long-prefill-token-threshold 4352` asymmetry!).
  2. **Single-Queue Official `_gmax_admission` (`gmax_window = 32`, `GMAX_RECHECK_INTERVAL = 50`)**:
     - Enforces `GMAX_WINDOW = 32` active non-doomed concurrency inside `vLLM`'s unified queue.
     - Every `50` steps, re-evaluates `running + waiting` deadlines; mid-execution doomed requests
       (`predict_finish > deadline` -> `ratio ** 100 -> 0`) are demoted to `990_000` (tail behind `Normal`)
       and paused while live requests wait or active load >= `GMAX_WINDOW = 32`.
  3. **Unified Continuous `GMAX` Score Space & Full `prompt_len` (`num_prompt_tokens`) Grouping**:
     - Decodes `[1_000..499_999]` uniformly without any `250,000` `Type-1` wall;
     - `Algorithm 1` sorts waiting candidates by FULL `num_prompt_tokens` (not `uncached_prompt_tokens`)
       and adapts `cutoff_p` across `(0.55, 0.70, 0.85, 0.95)` every 50-step scheduling epoch!
"""
from __future__ import annotations

import atexit
import heapq
import importlib.abc
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time
from typing import Any

URGENT_PRIO_THRESHOLD = 500_000
NORMAL_PRIO_THRESHOLD = 600_000
DOOMED_PRIO_MIN = 900_000
DOOMED_DEMOTED_PRIO = 990_000

KERNEL_GMAX_CUTOFF_P = 0.85
P_ARMS: tuple[float, ...] = (0.55, 0.70, 0.85, 0.95)
MAX_OUTLIER_HOLD_STEPS = 2
GMAX_RECHECK_INTERVAL = 50
GMAX_WINDOW = 32
MAX_DOOMED_PAUSE_STEPS = 400
DOOMED_RELEASE_GRACE_STEPS = 24


def decode_vllm_prio_to_gmax_score(prio_int: int) -> float:
    """Recover official continuous `GMAX` `density` from `[1_000..499_999]`, `Normal [600k..850k]`, and `Doomed [>=900k]`."""
    if prio_int < URGENT_PRIO_THRESHOLD:
        rank = max(1, prio_int // 1_000) if prio_int >= 1_000 else max(1, prio_int)
        scaled = max(0, 499 - min(499, rank))
        return math.expm1(float(scaled) / 38.0) + 1.10
    if prio_int < DOOMED_PRIO_MIN:
        return 1.0 - min(0.25, float(max(0, prio_int - NORMAL_PRIO_THRESHOLD)) / 1_000_000.0)
    return max(1e-6, float(1_000_000 - min(999_999, prio_int)) / 2_500_000.0)


def is_req_prefill_unfinished(r: Any) -> bool:
    if bool(getattr(r, "is_prefill_chunk", False)):
        return True
    comp = getattr(r, "num_computed_tokens", None)
    prompt = getattr(r, "num_prompt_tokens", None)
    if comp is not None and prompt is not None and int(prompt) > 0:
        return int(comp) < int(prompt)
    return False


def full_prompt_tokens(r: Any) -> int:
    """Full prompt length `input_len` (official `JITServe` does NOT subtract Prefix-Cache hits!)."""
    prompt = getattr(r, "num_prompt_tokens", None)
    if prompt is not None and int(prompt) > 0:
        return int(prompt)
    tot = getattr(r, "num_tokens", 1)
    return max(1, int(tot or 1))


def uncached_prompt_tokens(r: Any) -> int:
    tot = getattr(r, "num_tokens", None)
    if tot is None:
        tot = getattr(r, "num_prompt_tokens", 1)
    comp = int(getattr(r, "num_computed_tokens", 0) or 0)
    return max(1, int(tot or 1) - comp)


def _req_ident(r: Any) -> str:
    rid = getattr(r, "request_id", None) or getattr(r, "req_id", None)
    return str(rid) if rid is not None else str(id(r))


def select_kernel_gmax_waiting_group(
    waiting_reqs: list[Any],
    b_avail: int,
    *,
    rem_token_budget: int = 8192,
    cutoff_p: float = KERNEL_GMAX_CUTOFF_P,
) -> list[Any]:
    """Verbatim `JITServe §4.2.2 Algorithm 1` on `vLLM` waiting requests using FULL `num_prompt_tokens`."""
    if not waiting_reqs or b_avail <= 0 or rem_token_budget <= 0:
        return []

    scored = [
        (decode_vllm_prio_to_gmax_score(int(getattr(r, "priority", 0))), idx, r)
        for idx, r in enumerate(waiting_reqs)
    ]
    n_wait = len(scored)
    if n_wait == 1:
        return [scored[0][2]]

    scored.sort(key=lambda x: (-x[0], float(getattr(x[2], "arrival_time", x[1]))))

    sorted_step_costs = sorted(min(uncached_prompt_tokens(x[2]), rem_token_budget) for x in scored)
    b_fit = 0
    acc_tok = 0
    for c in sorted_step_costs:
        if acc_tok + c <= rem_token_budget or b_fit == 0:
            acc_tok += c
            b_fit += 1
            if b_fit >= b_avail:
                break
        else:
            break

    lens_all = [full_prompt_tokens(x[2]) for x in scored]
    total_prompt = sum(lens_all)
    has_len_heterogeneity = (max(lens_all) > 2.5 * max(64, min(lens_all))) and (n_wait >= 3)

    if b_fit >= n_wait and (total_prompt > rem_token_budget or has_len_heterogeneity):
        b_eff = max(1, min(b_avail, n_wait - 1))
    else:
        b_eff = max(1, min(b_avail, b_fit))

    bth_prio = scored[b_eff - 1][0]
    thresh = cutoff_p * bth_prio
    cands = [x for x in scored if x[0] >= thresh - 1e-12]
    if len(cands) < b_eff:
        cands = scored[:b_eff]

    if len(cands) == b_eff and b_eff >= 2:
        cand_lens = [full_prompt_tokens(x[2]) for x in cands]
        if sum(cand_lens) > rem_token_budget and max(cand_lens) > 2.5 * max(64, min(cand_lens)):
            b_eff -= 1
        else:
            return [x[2] for x in cands]
    elif len(cands) <= b_eff:
        return [x[2] for x in cands]

    by_len = sorted(cands, key=lambda x: (full_prompt_tokens(x[2]), -x[0], x[1]))
    best_obj = -1.0
    best_start = 0

    for start in range(0, len(by_len) - b_eff + 1):
        win = by_len[start : start + b_eff]
        sum_prio = sum(w[0] for w in win)
        win_lens = [full_prompt_tokens(w[2]) for w in win]
        max_l = max(1, max(win_lens))
        eta_len = sum(win_lens) / (float(b_eff) * float(max_l))
        step_toks = sum(win_lens)
        fit_bonus = 1.0 if step_toks <= rem_token_budget else (float(rem_token_budget) / float(max(1, step_toks)))
        obj = sum_prio * (0.65 + 0.35 * eta_len) * fit_bonus
        if obj > best_obj:
            best_obj = obj
            best_start = start

    return [x[2] for x in by_len[best_start : best_start + b_eff]]


def _flush_kernel_proof(stats: dict[str, Any]) -> None:
    proof_p_str = os.environ.get("JITSERVE_KERNEL_PROOF_PATH", "").strip()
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
    except Exception:
        pass


def wrap_vllm_scheduler_class(sched_cls: Any) -> Any:
    """Wrap `vllm.v1.core.sched.scheduler.Scheduler.schedule` with literal official `slo_scheduler.py` logic."""
    if getattr(sched_cls, "_jitserve_kernel_hooked", False):
        return sched_cls

    orig_schedule = sched_cls.schedule
    sys.stderr.write(
        f"[JITSERVE-KERNEL-HOOK] Hooked {sched_cls.__module__}.{sched_cls.__qualname__}.schedule "
        f"in pid={os.getpid()} (NO_CLIFF={os.environ.get('JITSERVE_ABL_NO_CLIFF','0')}, "
        f"NO_GROUP={os.environ.get('JITSERVE_ABL_NO_GROUP','0')})\n"
    )
    sys.stderr.flush()

    def _jitserve_kernel_schedule(self: Any, *args: Any, **kwargs: Any) -> Any:
        saved_prios: list[tuple[Any, int]] = []
        saved_eligible: list[tuple[Any, int, int]] = []
        saved_max_run: tuple[str, int] | None = None
        held_waiting: list[Any] = []
        waiting_q = getattr(self, "waiting", None)
        running_q = getattr(self, "running", None)

        heap_list: list[Any] | None = None
        if waiting_q is not None:
            if hasattr(waiting_q, "_heap") and isinstance(waiting_q._heap, list):
                heap_list = waiting_q._heap
            elif isinstance(waiting_q, list):
                heap_list = waiting_q

        outlier_streak: dict[str, int] = getattr(self, "_jitserve_outlier_streak", None)
        if outlier_streak is None:
            outlier_streak = {}
            self._jitserve_outlier_streak = outlier_streak

        deadline_mono: dict[str, float] = getattr(self, "_jitserve_deadline_mono", None)
        if deadline_mono is None:
            deadline_mono = {}
            self._jitserve_deadline_mono = deadline_mono

        req_used_p: dict[str, float] = getattr(self, "_jitserve_req_used_p", None)
        if req_used_p is None:
            req_used_p = {}
            self._jitserve_req_used_p = req_used_p

        arm_scores: dict[float, float] = getattr(self, "_jitserve_arm_scores", None)
        if arm_scores is None:
            arm_scores = {p: 0.50 for p in P_ARMS}
            self._jitserve_arm_scores = arm_scores

        doomed_pause_streak: dict[str, int] = getattr(self, "_jitserve_doomed_pause_streak", None)
        if doomed_pause_streak is None:
            doomed_pause_streak = {}
            self._jitserve_doomed_pause_streak = doomed_pause_streak

        doomed_grace_left: dict[str, int] = getattr(self, "_jitserve_doomed_grace_left", None)
        if doomed_grace_left is None:
            doomed_grace_left = {}
            self._jitserve_doomed_grace_left = doomed_grace_left

        stats: dict[str, Any] = getattr(self, "_jitserve_stats", None)
        if stats is None:
            stats = {
                "hook_active": True,
                "hook_pid": os.getpid(),
                "sched_class": f"{sched_cls.__module__}.{sched_cls.__qualname__}",
                "abl_no_cliff": os.environ.get("JITSERVE_ABL_NO_CLIFF", "0") == "1",
                "abl_no_group": os.environ.get("JITSERVE_ABL_NO_GROUP", "0") == "1",
                "schedule_steps": 0,
                "window_capped_steps": 0,
                "gmax_grouped_steps": 0,
                "recheck_demotions": 0,
                "doomed_paused_steps": 0,
                "doomed_grace_releases": 0,
                "cutoff_p_updates": 0,
            }
            self._jitserve_stats = stats
            atexit.register(_flush_kernel_proof, stats)

        try:
            abl_no_cliff = os.environ.get("JITSERVE_ABL_NO_CLIFF", "0") == "1"
            abl_no_group = os.environ.get("JITSERVE_ABL_NO_GROUP", "0") == "1"
            stats["abl_no_cliff"] = abl_no_cliff
            stats["abl_no_group"] = abl_no_group
            stats["schedule_steps"] = int(stats["schedule_steps"]) + 1

            sched_cfg = getattr(self, "scheduler_config", None)
            max_seqs = int(getattr(self, "max_num_running_reqs", 0) or getattr(sched_cfg, "max_num_seqs", 48) or 48)
            max_tok_budget = int(
                getattr(self, "max_num_scheduled_tokens", 0)
                or getattr(sched_cfg, "max_num_batched_tokens", 8192)
                or 8192
            )
            cur_step = int(getattr(self, "current_step", 0))
            exec_step = cur_step + 1
            defer_step = cur_step + 2
            now_mono = time.monotonic()

            all_live_ids: set[str] = set()
            if running_q:
                for r in running_q:
                    rid = _req_ident(r)
                    all_live_ids.add(rid)
                    rp = int(getattr(r, "priority", 0))
                    if rid not in deadline_mono and 1_000 <= rp < URGENT_PRIO_THRESHOLD and (rp % 1_000) > 0:
                        deadline_mono[rid] = now_mono + 0.5 * float(rp % 1_000)
            if heap_list:
                for w in heap_list:
                    rid = _req_ident(w)
                    all_live_ids.add(rid)
                    wp = int(getattr(w, "priority", 0))
                    if rid not in deadline_mono and 1_000 <= wp < URGENT_PRIO_THRESHOLD and (wp % 1_000) > 0:
                        deadline_mono[rid] = now_mono + 0.5 * float(wp % 1_000)

            # P1-05 Fixed: Direct set-difference cleanup & adaptive `cutoff_p` feedback (even when Normal requests are live!)
            if deadline_mono:
                for done_rid in [k for k in deadline_mono if k not in all_live_ids]:
                    dl_t = deadline_mono.pop(done_rid, None)
                    up = req_used_p.pop(done_rid, None)
                    doomed_pause_streak.pop(done_rid, None)
                    doomed_grace_left.pop(done_rid, None)
                    if dl_t is not None and up is not None and up in arm_scores:
                        rew = 1.0 if now_mono <= dl_t else 0.0
                        arm_scores[up] = 0.88 * arm_scores[up] + 0.12 * rew
                        stats["cutoff_p_updates"] = int(stats["cutoff_p_updates"]) + 1
            for aux_map in (req_used_p, doomed_pause_streak, doomed_grace_left):
                if aux_map:
                    for stale_k in [k for k in aux_map if k not in all_live_ids]:
                        aux_map.pop(stale_k, None)

            # Official `slo_scheduler.py` Every-50-Steps `_gmax_admission` Deadline Recheck:
            if (not abl_no_cliff) and exec_step > 0 and (exec_step % GMAX_RECHECK_INTERVAL == 0):
                for q_iter in (running_q or (), heap_list or ()):
                    for r in q_iter:
                        rid = _req_ident(r)
                        dl_t = deadline_mono.get(rid)
                        if dl_t is not None and int(getattr(r, "priority", 0)) < URGENT_PRIO_THRESHOLD:
                            rem_pf_s = float(uncached_prompt_tokens(r)) / 30000.0 if is_req_prefill_unfinished(r) else 0.01
                            if now_mono + rem_pf_s > dl_t:
                                r.priority = DOOMED_DEMOTED_PRIO
                                stats["recheck_demotions"] = int(stats["recheck_demotions"]) + 1
                if heap_list and len(heap_list) > 1:
                    heapq.heapify(heap_list)

            waiting_has_live_non_doomed = bool(heap_list) and any(
                int(getattr(w, "priority", 0)) < DOOMED_PRIO_MIN for w in heap_list
            )
            eff_window_cap = max_seqs if abl_no_group else min(max_seqs, GMAX_WINDOW)

            non_doomed_running = 0
            if running_q:
                non_doomed_running = sum(1 for r in running_q if int(getattr(r, "priority", 0)) < DOOMED_PRIO_MIN)
                if not abl_no_cliff:
                    should_yield = waiting_has_live_non_doomed or (non_doomed_running >= eff_window_cap)
                    for r in running_q:
                        rp = int(getattr(r, "priority", 0))
                        rid = _req_ident(r)
                        if rp >= DOOMED_PRIO_MIN:
                            if not should_yield:
                                doomed_pause_streak[rid] = 0
                                continue
                            # P1-04 Fixed: After `MAX_DOOMED_PAUSE_STEPS` (400), grant `DOOMED_RELEASE_GRACE_STEPS` (24)
                            # consecutive unpaused steps so doomed requests reliably advance without 400->1->400 starvation!
                            grace = doomed_grace_left.get(rid, 0)
                            if grace > 0:
                                doomed_grace_left[rid] = grace - 1
                                continue
                            cur_pause = doomed_pause_streak.get(rid, 0)
                            if cur_pause < MAX_DOOMED_PAUSE_STEPS:
                                prev_step = int(getattr(r, "next_decode_eligible_step", 0))
                                r.next_decode_eligible_step = defer_step
                                saved_eligible.append((r, prev_step, defer_step))
                                doomed_pause_streak[rid] = cur_pause + 1
                                stats["doomed_paused_steps"] = int(stats["doomed_paused_steps"]) + 1
                            else:
                                doomed_pause_streak[rid] = 0
                                doomed_grace_left[rid] = DOOMED_RELEASE_GRACE_STEPS - 1
                                stats["doomed_grace_releases"] = int(stats["doomed_grace_releases"]) + 1

            # Enforce official `gmax_window = 32` active non-doomed concurrency cap on waiting admissions (skipped in `jit_no_group`)!
            doomed_running = (len(running_q) - non_doomed_running) if running_q else 0
            b_avail = max(0, eff_window_cap - non_doomed_running)
            if not abl_no_group:
                target_max_run = min(max_seqs, eff_window_cap + doomed_running)
                if target_max_run < max_seqs:
                    stats["window_capped_steps"] = int(stats["window_capped_steps"]) + 1
                for attr_nm in ("max_num_active_reqs", "max_num_running_reqs"):
                    if hasattr(self, attr_nm):
                        saved_max_run = (attr_nm, int(getattr(self, attr_nm)))
                        setattr(self, attr_nm, target_max_run)
                        break

            running_tok_demand = 0
            if running_q:
                for r in running_q:
                    if int(getattr(r, "next_decode_eligible_step", 0)) > exec_step:
                        continue
                    if is_req_prefill_unfinished(r):
                        running_tok_demand += min(uncached_prompt_tokens(r), max_tok_budget)
                    else:
                        running_tok_demand += 1
            rem_tok_budget = max(0, max_tok_budget - running_tok_demand)

            if heap_list is not None:
                live_wait_ids = {_req_ident(r) for r in heap_list}
                for stale_id in [k for k in outlier_streak if k not in live_wait_ids]:
                    outlier_streak.pop(stale_id, None)
            else:
                outlier_streak.clear()

            if (not abl_no_group) and heap_list is not None and len(heap_list) >= 2 and b_avail > 0 and rem_tok_budget > 0:
                    stats["gmax_grouped_steps"] = int(stats["gmax_grouped_steps"]) + 1
                    disp_cnt = int(getattr(self, "_jitserve_disp_cnt", 0)) + 1
                    self._jitserve_disp_cnt = disp_cnt
                    if disp_cnt % 10 == 0:
                        eff_p = P_ARMS[(disp_cnt // 10) % len(P_ARMS)]
                    else:
                        eff_p = max(P_ARMS, key=lambda p: (arm_scores[p], p))

                    best_grp = select_kernel_gmax_waiting_group(
                        heap_list,
                        b_avail,
                        rem_token_budget=rem_tok_budget,
                        cutoff_p=eff_p,
                    )
                    if best_grp:
                        grp_ids = {id(r) for r in best_grp}
                        max_grp_len = max(full_prompt_tokens(r) for r in best_grp)
                        outlier_len_cutoff = max(4096, int(max_grp_len * 3.0))

                        kept_heap: list[Any] = []
                        has_immune_higher_outlier = False
                        min_grp_orig_prio = min(int(getattr(r, "priority", 0)) for r in best_grp)
                        for r in heap_list:
                            rid = _req_ident(r)
                            if id(r) in grp_ids:
                                kept_heap.append(r)
                                req_used_p[rid] = eff_p
                            elif full_prompt_tokens(r) > outlier_len_cutoff:
                                cur_stk = outlier_streak.get(rid, 0)
                                if cur_stk < MAX_OUTLIER_HOLD_STEPS:
                                    outlier_streak[rid] = cur_stk + 1
                                    held_waiting.append(r)
                                else:
                                    kept_heap.append(r)
                                    if int(getattr(r, "priority", 0)) < min_grp_orig_prio:
                                        has_immune_higher_outlier = True
                            else:
                                kept_heap.append(r)

                        if held_waiting:
                            heap_list[:] = kept_heap

                        if not has_immune_higher_outlier:
                            for rank, r in enumerate(best_grp):
                                orig_p = int(getattr(r, "priority", 0))
                                saved_prios.append((r, orig_p))
                                r.priority = -2_000_000 + rank
                        heapq.heapify(heap_list)

            if stats["schedule_steps"] == 1 or (stats["schedule_steps"] % 200 == 0):
                _flush_kernel_proof(stats)

            return orig_schedule(self, *args, **kwargs)
        finally:
            if saved_max_run is not None:
                setattr(self, saved_max_run[0], saved_max_run[1])
            if saved_eligible:
                for r, prev_step, d_step in saved_eligible:
                    if getattr(r, "next_decode_eligible_step", 0) == d_step:
                        r.next_decode_eligible_step = prev_step
            if saved_prios:
                for r, orig_p in saved_prios:
                    r.priority = orig_p
            if held_waiting and isinstance(heap_list, list):
                heap_list.extend(held_waiting)
            if (saved_prios or held_waiting) and isinstance(heap_list, list) and len(heap_list) > 1:
                heapq.heapify(heap_list)

    sched_cls.schedule = _jitserve_kernel_schedule
    sched_cls._jitserve_kernel_hooked = True
    return sched_cls


def install_vllm_kernel_scheduler_hook() -> None:
    if os.environ.get("JITSERVE_VLLM_KERNEL_SCHED", "0") != "1":
        return
    target = "vllm.v1.core.sched.scheduler"
    if target in sys.modules:
        mod = sys.modules[target]
        if hasattr(mod, "Scheduler"):
            wrap_vllm_scheduler_class(mod.Scheduler)
        return

    patched: set[str] = set()

    class _JitserveSchedulerFinder(importlib.abc.MetaPathFinder):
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
                if hasattr(module, "Scheduler"):
                    wrap_vllm_scheduler_class(module.Scheduler)

            spec.loader.exec_module = _exec_and_hook  # type: ignore[method-assign]
            return spec

    sys.meta_path.insert(0, _JitserveSchedulerFinder())


def bootstrap_chained_sitecustomize() -> None:
    repo_root = Path(
        os.environ.get(
            "REPO_ROOT",
            "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/hot_bench/repos/agent_serving_benchmark",
        )
    )
    vllm_replay_shim = repo_root / "bench/probes/vllm_shim/sitecustomize.py"
    if vllm_replay_shim.is_file():
        try:
            runpy.run_path(str(vllm_replay_shim), run_name="sitecustomize")
        except Exception:
            pass

    this_dir = Path(__file__).resolve().parent
    m3p_shim = this_dir.parent / "m3p_sitecustomize/sitecustomize.py"
    if m3p_shim.is_file():
        try:
            runpy.run_path(str(m3p_shim), run_name="sitecustomize")
        except Exception:
            pass

    install_vllm_kernel_scheduler_hook()


if __name__ == "sitecustomize":
    bootstrap_chained_sitecustomize()
