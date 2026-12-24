"""Deterministic 646-task 6-family roster builder (strict superset of 450-task solo_v034_20261204)."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HB_ASSETS = Path("/var/tmp/hitsz_miaozhang_1/agent_serving_rt/hot_bench/assets")

EXPANSION_SEED = 20261205


def task_slug(benchmark: str, case_id: str) -> str:
    bench = str(benchmark).strip()
    raw_cid = str(case_id)
    if bench == "tau" and "/" in raw_cid:
        dom, inner = raw_cid.split("/", 1)
        safe_dom = re.sub(r"[^A-Za-z0-9._-]+", "_", dom).strip("_")
        safe_inner = re.sub(r"[^A-Za-z0-9._-]+", "_", inner).strip("_")
        slug = f"tau__{safe_dom}__{safe_inner}"
    else:
        safe_cid = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_cid)
        slug = f"{bench}__{safe_cid}"
    if len(slug) > 200:
        digest = hashlib.sha256(f"{bench}::{raw_cid}".encode("utf-8")).hexdigest()[:12]
        slug = f"{slug[:180]}__h{digest}"
    return slug


def build_roster_646(
    profiles_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    """Build deterministic 646-task roster:
      - SWE: 48 (all SWE-bench_Lite-48 = 16 existing + 32 expanded)
      - BFCL: 236 (20 single-turn + 96 long_context [76+20] + 120 regular multi-turn [40 base + 40 miss_param + 40 miss_func])
      - TAU: 60 (24 existing + 36 expanded retail)
      - SAB: 41 (all 41 existing)
      - HotpotQA: 108 (all 108 existing)
      - TAC isolated: 88 (all 88 existing)
      - TAC shared: 65 (all 65 existing)
      Total = 646 tasks (581 isolated + 65 shared TAC).
    """
    from bench.plugins._tac_inventory import list_tac_inventory

    if profiles_path is None:
        profiles_path = REPO_ROOT / "data/solo_profiles_6family_nscc_native.json"

    raw_doc = json.loads(profiles_path.read_text(encoding="utf-8"))
    prof_list: list[dict[str, Any]] = raw_doc["profiles"] if isinstance(raw_doc, dict) else raw_doc

    origin_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in prof_list:
        fam = str(entry["benchmark"]).strip()
        cid = str(entry.get("task_id") or entry.get("case_id")).strip()
        origin_by_key[(fam, cid)] = dict(entry)
        by_fam[fam].append(dict(entry))

    rng = random.Random(EXPANSION_SEED)
    roster: list[dict[str, Any]] = []

    def _add_item(
        batch_no: int,
        batch_name: str,
        fam: str,
        cid: str,
        *,
        in_385_pool: bool,
        in_450_pool: bool,
        uses_shared_tac: bool = False,
        pool_role: str = "",
        tac_spec: dict[str, Any] | None = None,
    ) -> None:
        orig = origin_by_key.get((fam, cid), {})
        roster.append(
            {
                "batch_no": batch_no,
                "batch_name": batch_name,
                "benchmark": fam,
                "case_id": cid,
                "slug": task_slug(fam, cid),
                "pool_role": pool_role or str(orig.get("pool_role") or ""),
                "in_277_pool": bool(in_385_pool and fam != "hotpotqa"),
                "in_385_pool": in_385_pool,
                "in_450_pool": in_450_pool,
                "is_expanded": not in_450_pool,
                "uses_shared_tac": uses_shared_tac,
                "origin_solo_s": float(orig.get("solo_agent_s") or (180.0 if fam == "swe" else 30.0)),
                "origin_pass_rate": float(orig.get("pass_rate") or 0.0),
                "tac_spec": tac_spec,
            }
        )

    # 1. HotpotQA (108)
    hp_items = sorted(
        by_fam["hotpotqa"],
        key=lambda x: (float(x.get("solo_agent_s") or 9999.0), str(x.get("task_id") or x.get("case_id"))),
    )
    assert len(hp_items) == 108, f"Expected 108 hotpotqa, got {len(hp_items)}"
    for it in hp_items:
        cid = str(it.get("task_id") or it.get("case_id"))
        _add_item(1, "batch1_hotpotqa", "hotpotqa", cid, in_385_pool=True, in_450_pool=True, pool_role="lats_parallel_tree")

    # 2. TAU (60 = 24 existing + 36 expanded retail)
    tau_exist_items = sorted(
        by_fam["tau"],
        key=lambda x: (float(x.get("solo_agent_s") or 9999.0), int(str(x.get("task_id") or x.get("case_id")))),
    )
    tau_exist_ids = {str(x.get("task_id") or x.get("case_id")) for x in tau_exist_items}
    assert len(tau_exist_ids) == 24
    tau_tasks_json = json.loads(
        (HB_ASSETS / "tau/source/upstream/data/tau2/domains/retail/tasks.json").read_text(encoding="utf-8")
    )
    tau_all_ids = sorted((str(t["id"]) for t in tau_tasks_json), key=lambda s: int(s))
    tau_extra_ids = [tid for tid in tau_all_ids if tid not in tau_exist_ids][:36]
    assert len(tau_extra_ids) == 36
    for it in tau_exist_items:
        cid = str(it.get("task_id") or it.get("case_id"))
        _add_item(2, "batch2_tau", "tau", cid, in_385_pool=True, in_450_pool=True, pool_role="core_candidate")
    for cid in tau_extra_ids:
        _add_item(2, "batch2_tau", "tau", cid, in_385_pool=False, in_450_pool=False, pool_role="core_candidate")

    # 3. BFCL (236 = 120 regular multi-turn + 96 long_context + 20 single-turn)
    bfcl_exist_by_id = {str(x.get("task_id") or x.get("case_id")): x for x in by_fam["bfcl"]}
    bfcl_data_dir = HB_ASSETS / "bfcl/official/bfcl_eval/data"

    # 3a. Regular multi-turn: 40 base + 40 miss_param + 40 miss_func = 120
    for cat in ("multi_turn_base", "multi_turn_miss_param", "multi_turn_miss_func"):
        all_cat_ids = [
            str(json.loads(line)["id"])
            for line in (bfcl_data_dir / f"BFCL_v4_{cat}.json").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        exist_cat = sorted(
            [cid for cid in bfcl_exist_by_id if cid.startswith(cat + "_")],
            key=lambda s: int(s.rsplit("_", 1)[1]),
        )
        rem_cat = [cid for cid in all_cat_ids if cid not in set(exist_cat)]
        rng_cat = random.Random(f"{EXPANSION_SEED}:{cat}")
        chosen_extra = sorted(rng_cat.sample(rem_cat, 40 - len(exist_cat)), key=lambda s: int(s.rsplit("_", 1)[1]))
        for cid in exist_cat:
            _add_item(3, "batch3_bfcl_multi", "bfcl", cid, in_385_pool=True, in_450_pool=True, pool_role="multi_turn_short_med")
        for cid in chosen_extra:
            _add_item(3, "batch3_bfcl_multi", "bfcl", cid, in_385_pool=False, in_450_pool=False, pool_role="multi_turn_short_med")

    # 3b. Long-context multi-turn: 76 existing + 20 extra = 96
    all_lc_ids = [
        str(json.loads(line)["id"])
        for line in (bfcl_data_dir / "BFCL_v4_multi_turn_long_context.json").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    exist_lc = sorted(
        [cid for cid in bfcl_exist_by_id if cid.startswith("multi_turn_long_context_")],
        key=lambda s: int(s.rsplit("_", 1)[1]),
    )
    assert len(exist_lc) == 76
    rem_lc = [cid for cid in all_lc_ids if cid not in set(exist_lc)]
    rng_lc = random.Random(f"{EXPANSION_SEED}:long_context")
    extra_lc = sorted(rng_lc.sample(rem_lc, 20), key=lambda s: int(s.rsplit("_", 1)[1]))
    for cid in exist_lc:
        _add_item(4, "batch4_bfcl_long_single", "bfcl", cid, in_385_pool=True, in_450_pool=True, pool_role="long_context_32k_safe")
    for cid in extra_lc:
        _add_item(4, "batch4_bfcl_long_single", "bfcl", cid, in_385_pool=False, in_450_pool=False, pool_role="long_context_32k_safe")

    # 3c. Single-turn control: 20 existing
    exist_single = sorted(
        [
            cid
            for cid in bfcl_exist_by_id
            if not cid.startswith("multi_turn_")
        ]
    )
    assert len(exist_single) == 20, f"Expected 20 single-turn BFCL, got {len(exist_single)}"
    for cid in exist_single:
        _add_item(4, "batch4_bfcl_long_single", "bfcl", cid, in_385_pool=True, in_450_pool=True, pool_role="single_turn_short")

    # 4. TAC isolated (88)
    tac_inv = list_tac_inventory()
    mode_rank = {"service_free": 0, "local_worker": 1, "extended_worker": 2}
    tac_pool_items = sorted(
        by_fam["tac"],
        key=lambda x: (
            mode_rank.get(str(tac_inv.get(str(x.get("task_id")), {}).get("mode", "")), 9),
            float(x.get("solo_agent_s") or 9999.0),
            str(x.get("task_id")),
        ),
    )
    assert len(tac_pool_items) == 88
    pool_tac_ids: set[str] = set()
    for it in tac_pool_items:
        cid = str(it.get("task_id") or it.get("case_id"))
        pool_tac_ids.add(cid)
        spec = tac_inv[cid]
        _add_item(
            5,
            "batch5_tac_isolated",
            "tac",
            cid,
            in_385_pool=True,
            in_450_pool=True,
            uses_shared_tac=any(s in ("gitlab", "plane") for s in spec.get("services", [])),
            tac_spec=spec,
        )

    # 5. SAB (41)
    sab_items = sorted(
        by_fam["sab"],
        key=lambda x: (float(x.get("solo_agent_s") or 9999.0), int(str(x.get("task_id") or x.get("case_id")))),
    )
    assert len(sab_items) == 41
    for it in sab_items:
        cid = str(it.get("task_id") or it.get("case_id"))
        _add_item(6, "batch6_sab", "sab", cid, in_385_pool=True, in_450_pool=True, pool_role="core_solvable")

    # 6. SWE (48 = 16 existing + 32 expanded from SWE-bench_Lite-48)
    swe_exist_items = sorted(
        by_fam["swe"],
        key=lambda x: (float(x.get("solo_agent_s") or 9999.0), str(x.get("task_id") or x.get("case_id"))),
    )
    swe_exist_ids = {str(x.get("task_id") or x.get("case_id")) for x in swe_exist_items}
    assert len(swe_exist_ids) == 16
    swe48_ids = [
        line.strip()
        for line in (HB_ASSETS / "swe/datasets/SWE-bench_Lite-48/instance_ids.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(swe48_ids) == 48
    swe_extra_ids = sorted([cid for cid in swe48_ids if cid not in swe_exist_ids])
    assert len(swe_extra_ids) == 32
    for it in swe_exist_items:
        cid = str(it.get("task_id") or it.get("case_id"))
        _add_item(7, "batch7_swe", "swe", cid, in_385_pool=True, in_450_pool=True, pool_role="core_solvable")
    for cid in swe_extra_ids:
        _add_item(7, "batch7_swe", "swe", cid, in_385_pool=False, in_450_pool=False, pool_role="core_solvable")

    # 7. TAC shared (65)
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

    extra_tac_specs = [
        sp
        for cid, sp in tac_inv.items()
        if sp.get("runnable") and sp.get("mode") != "static_skip" and cid not in pool_tac_ids
    ]
    extra_tac_specs.sort(key=_svc_sort_key)
    assert len(extra_tac_specs) == 65, f"Expected 65 shared TAC, got {len(extra_tac_specs)}"
    for sp in extra_tac_specs:
        cid = str(sp["case_id"])
        _add_item(
            8,
            "batch8_tac_shared",
            "tac",
            cid,
            in_385_pool=False,
            in_450_pool=True,
            uses_shared_tac=True,
            pool_role="shared_enterprise",
            tac_spec=sp,
        )

    assert len(roster) == 646, f"Expected 646 total tasks, got {len(roster)}"
    assert len({(r["benchmark"], r["case_id"]) for r in roster}) == 646
    return roster, origin_by_key


# 7-task Smoke Gate across all 6 families, explicitly including a >32k TAC task (`finance-invoice-matching`)!
SMOKE7_KEYS: tuple[tuple[str, str], ...] = (
    ("bfcl", "multi_turn_base_108"),
    ("tau", "17"),
    ("hotpotqa", "5a7bbb64554299042af8f7cc"),
    ("tac", "ds-sql-exercise"),
    ("tac", "finance-invoice-matching"),  # Previously failed HTTP 400 at 32769 tokens -> verifies 64k unlock!
    ("sab", "92"),
    ("swe", "django__django-11049"),
)


def select_planA_shard(roster: list[dict[str, Any]], shard_name: str) -> list[dict[str, Any]]:
    """Select exact shard under Plan A:
      - `smoke7`: 7-task 6-family smoke gate (including >32k TAC test)
      - `nscc_half0`: even-indexed tasks per batch across all 581 isolated tasks (291 tasks, fast-to-heavy)
      - `nscc2_half1`: odd-indexed tasks per batch across all 581 isolated tasks (290 tasks, fast-to-heavy)
      - `nscc3_tac_shared`: all 65 shared TAC tasks (strictly 1-GPU sequential on nscc3 GPU 0)
      - `all`: all 646 tasks
    """
    by_key = {(r["benchmark"], r["case_id"]): r for r in roster}
    if shard_name == "smoke7":
        return [by_key[k] for k in SMOKE7_KEYS]
    if shard_name == "all":
        return list(roster)
    if shard_name == "nscc3_tac_shared":
        out = [r for r in roster if r["uses_shared_tac"]]
        assert len(out) == 65
        return out

    isolated = [r for r in roster if not r["uses_shared_tac"]]
    assert len(isolated) == 581

    # Split 0::2 vs 1::2 within each ordered batch so both duration and family mix match 50:50
    by_batch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    batch_order: list[str] = []
    for r in isolated:
        bname = r["batch_name"]
        if bname not in by_batch:
            batch_order.append(bname)
        by_batch[bname].append(r)

    if shard_name == "nscc_half0":
        out = []
        for bname in batch_order:
            out.extend(by_batch[bname][0::2])
        assert len(out) == 291, f"Expected 291 in nscc_half0, got {len(out)}"
        return out

    if shard_name == "nscc2_half1":
        out = []
        for bname in batch_order:
            out.extend(by_batch[bname][1::2])
        assert len(out) == 290, f"Expected 290 in nscc2_half1, got {len(out)}"
        return out

    raise ValueError(f"Unknown shard_name: {shard_name!r}")
