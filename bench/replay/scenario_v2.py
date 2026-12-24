#!/usr/bin/env python3
"""Bottleneck-calibrated Scenario Arrival Builder (v2) backed by the 646-task 64k Solo Trajectory Library.

Supports all 7 scenarios: `M0`, `M1`, `M2`, `M3`, `M4`, `M5`, `M6` with:
  - Strict zero-duplicate non-replacement dealing across Warmup + Seed + Scored + Shock + Guard;
  - Global reservation of Common 4-Task Probe Batch `U1-U4` across `M1`, `M3`, `M6`;
  - Stratified `Tier S` / `Tier F_valid` sampling (`urgent` = 100% Tier S; scored `normal` = 80% Tier S + 20% Tier F_valid;
    unscored Warmup/Guard draw `Tier F_valid` preferentially in heavy scenarios to preserve `Tier S` headroom);
  - Bit-identical background arrival fingerprints (`bg_sha256`) across `none / normal / urgent` paired runs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
from pathlib import Path
import random
from typing import Any

logger = logging.getLogger(__name__)

from bench.contracts import ArrivalRow
from bench.harness.scenario_builder import (
    VALID_BATCH_MODES,
    _assign_stratified_orthogonal_priorities,
    _coupled_poisson_offsets_in_range,
    write_arrivals_csv,
)

DEFAULT_TRAJ_ROOT = Path(
    "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/trajectories_v034_qwen36_64k"
)

SUPPORTED_V2_SCENARIOS = ("M0", "M1", "M2", "M3", "M4", "M5", "M6")
PAIRED_BATCH_SCENARIOS = ("M1", "M3", "M6")

# Globally reserved Common 4-Task Probe Batch (U1-U4) per PPT.md Section 6.3
COMMON_U1_U4_SPECS: tuple[tuple[str, str, str, float], ...] = (
    ("U1", "bfcl", "multi_turn_miss_param_150", 0.0),
    ("U2", "bfcl", "multi_turn_miss_param_151", 1.5),
    ("U3", "bfcl", "multi_turn_base_108", 3.0),
    ("U4", "swe", "django__django-11049", 4.5),
)
RESERVED_PROBE_KEYS: frozenset[tuple[str, str]] = frozenset(
    (b, cid) for _, b, cid, _ in COMMON_U1_U4_SPECS
)

# Dedicated M1 t*=180s Monster-Prefill Shockwave (4 Tier-S 38k-46.5k zero-wait BFCL long-context tasks)
M1_SHOCK_SPECS: tuple[tuple[str, str, float], ...] = (
    ("bfcl", "multi_turn_long_context_135", -5.5),  # max_prompt = 46,497
    ("bfcl", "multi_turn_long_context_126", -4.0),  # max_prompt = 42,597
    ("bfcl", "multi_turn_long_context_134", -2.5),  # max_prompt = 39,341
    ("bfcl", "multi_turn_long_context_129", -1.0),  # max_prompt = 38,313
)
M1_SHOCK_KEYS: frozenset[tuple[str, str]] = frozenset((b, cid) for b, cid, _ in M1_SHOCK_SPECS)

# Dedicated M3 [0s..15s] Monster-KV Warmup Seed Wave (6 Tier-F_valid 31.5k-56.5k long-residency anchors)
M3_SEED_SPECS: tuple[tuple[str, str, float], ...] = (
    ("swe", "django__django-12589", 0.0),                        # max_prompt = 36,163, solo = 172s
    ("tac", "pm-plan-personnel-for-new-project", 3.0),           # max_prompt = 56,521, solo = 53s
    ("swe", "django__django-11797", 6.0),                        # max_prompt = 34,844, solo = 186s
    ("tac", "ds-stock-analysis-slides", 9.0),                    # max_prompt = 48,016, solo = 109s
    ("swe", "django__django-11742", 12.0),                       # max_prompt = 31,514, solo = 166s
    ("tac", "sde-create-new-characters", 15.0),                  # max_prompt = 53,312, solo = 149s
)
# Dedicated M3 t* KV Continuation Shockwave (3 monster 36.8k-65.4k tasks right before U1-U4)
M3_SHOCK_SPECS: tuple[tuple[str, str, float], ...] = (
    ("bfcl", "multi_turn_long_context_107", -6.0),               # max_prompt = 37,490, Tier S
    ("tac", "ml-grade-exam", -4.0),                              # max_prompt = 65,446, Tier F_valid
    ("bfcl", "multi_turn_long_context_115", -2.0),               # max_prompt = 36,815, Tier S
)
M3_SPECIAL_KEYS: frozenset[tuple[str, str]] = frozenset(
    [(b, cid) for b, cid, _ in M3_SEED_SPECS] + [(b, cid) for b, cid, _ in M3_SHOCK_SPECS]
)

# Default sandwich timelines: (warmup_s, scored_s, guard_s)
SCENARIO_TIMELINES_S: dict[str, tuple[float, float, float]] = {
    "M0": (60.0, 300.0, 60.0),
    "M1": (60.0, 240.0, 60.0),   # 360s, t* = 180s (exact match with M1_nscc structure)
    "M2": (90.0, 300.0, 60.0),
    "M3": (90.0, 240.0, 60.0),   # 390s, 6 KV-seed anchors at 0..15s + t* = 210s shock + U1-U4
    "M4": (90.0, 300.0, 60.0),
    "M5": (60.0, 240.0, 60.0),
    "M6": (60.0, 240.0, 60.0),
}

SCENARIO_SWEEP_GRIDS: dict[str, list[float]] = {
    "M0": [4.0, 5.2, 6.4, 7.8],
    "M1": [5.0, 7.0, 9.0, 11.0, 13.0],
    "M2": [3.0, 4.0, 5.0, 6.2],
    "M3": [5.5, 7.5, 9.5, 11.5, 13.5, 15.5],
    "M4": [2.4, 3.2, 4.0, 4.8],
    "M5": [9.0, 12.0, 15.0, 18.0],
    "M6": [7.0, 9.0, 11.0, 13.5],
}

M4_WAVE_SIZE = 2
M4_WAVE_JITTER_S: tuple[float, float] = (0.3, 1.8)


class _StrictUniqueDualTierDeck:
    """Strictly non-replacement deck across an entire scenario run (raises if exhausted!).

    - Scored `urgent` (`is_scored=1, priority='urgent'`): strictly draws `Tier S`.
    - Scored `normal` (`is_scored=1, priority='normal'`): draws `Tier F_valid` with probability `bg_unsolved_ratio`
      (if `F` still has items, else `S`), otherwise `Tier S` (if `S` still has items, else `F`).
    - Unscored `Warmup / Guard` (`is_scored=0`): when `unscored_prefer_f=True`, draws `Tier F_valid` first
      (leaving maximum `Tier S` headroom for the scored window) and spills to `Tier S` only after `F` is empty.
    """

    def __init__(self, seed_key: str, items: list[dict[str, Any]], *, unscored_prefer_f: bool = False) -> None:
        s_items = sorted([x for x in items if x["tier"] == "S"], key=lambda r: (r["benchmark"], r["case_id"]))
        f_items = sorted([x for x in items if x["tier"] == "F_valid"], key=lambda r: (r["benchmark"], r["case_id"]))
        if not s_items:
            raise ValueError(f"Empty Tier-S pool for {seed_key}")
        self._seed_key = seed_key
        self._scored_keys: set[tuple[str, str]] = set()
        self._rng_s = random.Random(f"{seed_key}:S")
        self._rng_f = random.Random(f"{seed_key}:F")
        self._base_s: list[dict[str, Any]] = list(s_items)
        self._base_f: list[dict[str, Any]] = list(f_items)
        self._rng_s.shuffle(s_items)
        self._rng_f.shuffle(f_items)
        self._q_s: list[dict[str, Any]] = s_items
        self._q_f: list[dict[str, Any]] = f_items
        self._rng_mix = random.Random(f"{seed_key}:MIX")
        self._unscored_prefer_f = unscored_prefer_f

    def draw_scored(self, priority: str, bg_unsolved_ratio: float) -> dict[str, Any]:
        if priority == "urgent":
            if not self._q_s:
                raise RuntimeError("Exhausted Tier-S pool for urgent scored task (zero-duplicate violation)!")
            picked = self._q_s.pop(0)
            self._scored_keys.add((picked["benchmark"], picked["case_id"]))
            return picked
        u = self._rng_mix.random()
        if bg_unsolved_ratio > 0.0 and self._q_f and u < bg_unsolved_ratio:
            picked = self._q_f.pop(0)
            self._scored_keys.add((picked["benchmark"], picked["case_id"]))
            return picked
        if self._q_s:
            picked = self._q_s.pop(0)
            self._scored_keys.add((picked["benchmark"], picked["case_id"]))
            return picked
        if self._q_f:
            picked = self._q_f.pop(0)
            self._scored_keys.add((picked["benchmark"], picked["case_id"]))
            return picked
        raise RuntimeError("Subpool completely exhausted during scored window!")

    def _refill_unscored(self) -> None:
        s_batch = [x for x in self._base_s if (x["benchmark"], x["case_id"]) not in self._scored_keys]
        f_batch = [x for x in self._base_f if (x["benchmark"], x["case_id"]) not in self._scored_keys]
        if not s_batch and not f_batch:
            logger.warning(
                "Deck %s has no non-scored items left for unscored refill; falling back to full base pool",
                self._seed_key,
            )
            s_batch = list(self._base_s)
            f_batch = list(self._base_f)
        self._rng_s.shuffle(s_batch)
        self._rng_f.shuffle(f_batch)
        self._q_s.extend(s_batch)
        self._q_f.extend(f_batch)

    def draw_unscored(self, bg_unsolved_ratio: float) -> dict[str, Any]:
        if not self._q_s and not self._q_f:
            self._refill_unscored()
        if self._unscored_prefer_f:
            if self._q_f:
                return self._q_f.pop(0)
            if self._q_s:
                return self._q_s.pop(0)
        u = self._rng_mix.random()
        if bg_unsolved_ratio > 0.0 and self._q_f and u < bg_unsolved_ratio:
            return self._q_f.pop(0)
        if self._q_s:
            return self._q_s.pop(0)
        if self._q_f:
            return self._q_f.pop(0)
        raise RuntimeError("Subpool completely exhausted during unscored window!")


def load_trajectory_catalog(traj_root: Path = DEFAULT_TRAJ_ROOT) -> dict[tuple[str, str], dict[str, Any]]:
    csv_path = traj_root / "all_646_solo_64k_summary.csv"
    if not csv_path.is_file():
        alt_csv = traj_root / "all_solo_64k_summary.csv"
        if alt_csv.is_file():
            csv_path = alt_csv
    catalog: dict[tuple[str, str], dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("replay_eligible") != "True":
                continue
            fam = row["benchmark"].strip()
            cid = row["case_id"].strip()
            solo_f = float(row["solo_agent_s"] or 0.0)
            if solo_f <= 0.0:
                continue
            wait_f = float(row["tool_wait_s"] or 0.0)
            catalog[(fam, cid)] = {
                "slug": row["slug"].strip(),
                "benchmark": fam,
                "case_id": cid,
                "pool_role": row.get("pool_role", "").strip(),
                "tier": row["tier"].strip(),
                "passed": row.get("passed") == "True",
                "solo_agent_s": solo_f,
                "llm_calls": int(row["llm_calls"] or 0),
                "tool_calls": int(row["tool_calls"] or 0),
                "first_turn_prompt_tokens": int(row["first_turn_prompt_tokens"] or 0),
                "max_prompt_tokens": int(row["max_prompt_tokens"] or 0),
                "total_input_tokens": int(row["total_input_tokens"] or 0),
                "total_output_tokens": int(row["total_output_tokens"] or 0),
                "tool_wait_s": wait_f,
                "wait_ratio": wait_f / max(1e-6, solo_f),
            }
    return catalog


def build_disjoint_subpools(catalog: dict[tuple[str, str], dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    bg_items = [v for k, v in catalog.items() if k not in RESERVED_PROBE_KEYS]

    def _is_bfcl_long_role(role: str) -> bool:
        return role == "long_context_32k_safe" or role.startswith("multi_turn_long")

    def _is_bfcl_mt_role(role: str) -> bool:
        return role == "multi_turn_short_med" or (
            role.startswith("multi_turn_") and not _is_bfcl_long_role(role)
        )

    bfcl_mt = [x for x in bg_items if x["benchmark"] == "bfcl" and _is_bfcl_mt_role(x["pool_role"])]
    bfcl_short = [x for x in bfcl_mt if x["solo_agent_s"] <= 8.0]
    bfcl_serial = [x for x in bfcl_mt if x["solo_agent_s"] > 8.0]
    bfcl_long = [x for x in bg_items if x["benchmark"] == "bfcl" and _is_bfcl_long_role(x["pool_role"])]
    bfcl_ent = bfcl_short + bfcl_serial + [x for x in bfcl_long if x["solo_agent_s"] <= 16.0]

    swe_all = [x for x in bg_items if x["benchmark"] == "swe" and x["solo_agent_s"] <= 200.0]
    swe_decode = [x for x in swe_all if x["wait_ratio"] <= 0.28]
    swe_agile = [x for x in swe_all if x["solo_agent_s"] <= 115.0]

    sab_all = [x for x in bg_items if x["benchmark"] == "sab" and x["solo_agent_s"] <= 185.0]
    sab_decode = [x for x in sab_all if x["wait_ratio"] <= 0.50]

    tac_ent = [x for x in bg_items if x["benchmark"] == "tac" and x["solo_agent_s"] <= 120.0]
    tac_fast = [x for x in tac_ent if x["solo_agent_s"] <= 12.0]

    tau_all = [x for x in bg_items if x["benchmark"] == "tau"]
    hp_lats = [x for x in bg_items if x["benchmark"] == "hotpotqa"]

    # M4-v2 (Form A) subpools
    tac_chunky_wait = [
        x for x in bg_items
        if x["benchmark"] == "tac" and x["solo_agent_s"] <= 180.0 and x["wait_ratio"] >= 0.45 and x["tool_wait_s"] >= 10.0
    ]
    sab_chunky_wait = [
        x for x in bg_items
        if x["benchmark"] == "sab" and x["solo_agent_s"] <= 200.0 and x["wait_ratio"] >= 0.45 and x["tool_wait_s"] >= 25.0
    ]
    swe_hi_wait = [
        x for x in bg_items
        if x["benchmark"] == "swe" and x["solo_agent_s"] <= 200.0 and x["wait_ratio"] >= 0.25 and x["tool_wait_s"] >= 25.0
    ]
    bfcl_probe = [x for x in bfcl_short if x["solo_agent_s"] <= 7.0]

    # M1 (Heavy Prefill / Zero-Eviction PDI Shock) subpools — exclude M1_SHOCK_KEYS!
    m1_bfcl_long = [x for x in bfcl_long if (x["benchmark"], x["case_id"]) not in M1_SHOCK_KEYS]
    m1_tac_prefill = [
        x for x in bg_items
        if x["benchmark"] == "tac" and x["max_prompt_tokens"] >= 10000 and x["tool_wait_s"] <= 30.0 and x["solo_agent_s"] <= 120.0
    ]
    m1_swe_prefill = [
        x for x in bg_items
        if x["benchmark"] == "swe" and x["max_prompt_tokens"] >= 18000 and x["solo_agent_s"] <= 190.0
    ]

    # M3 (Large KV Residency & Continuation) subpools — exclude M3_SPECIAL_KEYS!
    m3_swe_kv = [
        x for x in bg_items
        if (x["benchmark"], x["case_id"]) not in M3_SPECIAL_KEYS
        and x["benchmark"] == "swe" and x["max_prompt_tokens"] >= 14000 and x["solo_agent_s"] <= 185.0
    ]
    m3_tac_kv = [
        x for x in bg_items
        if (x["benchmark"], x["case_id"]) not in M3_SPECIAL_KEYS
        and x["benchmark"] == "tac" and x["max_prompt_tokens"] >= 10000 and x["solo_agent_s"] <= 165.0 and x["tool_wait_s"] <= 50.0
    ]
    m3_bfcl_long_kv = [
        x for x in bfcl_long
        if (x["benchmark"], x["case_id"]) not in M3_SPECIAL_KEYS
    ]
    m3_bfcl_short_kv = [x for x in bfcl_mt if x["solo_agent_s"] <= 9.0]

    assert not ({x["case_id"] for x in bfcl_short} & {x["case_id"] for x in bfcl_serial})

    return {
        "bfcl_short": bfcl_short,
        "bfcl_serial": bfcl_serial,
        "bfcl_long": bfcl_long,
        "bfcl_ent": bfcl_ent,
        "swe_all": swe_all,
        "swe_decode": swe_decode,
        "swe_agile": swe_agile,
        "sab_all": sab_all,
        "sab_decode": sab_decode,
        "tac_ent": tac_ent,
        "tac_fast": tac_fast,
        "tau_all": tau_all,
        "hp_lats": hp_lats,
        "tac_chunky_wait": tac_chunky_wait,
        "sab_chunky_wait": sab_chunky_wait,
        "swe_hi_wait": swe_hi_wait,
        "bfcl_probe": bfcl_probe,
        "m1_bfcl_long": m1_bfcl_long,
        "m1_tac_prefill": m1_tac_prefill,
        "m1_swe_prefill": m1_swe_prefill,
        "m3_swe_kv": m3_swe_kv,
        "m3_tac_kv": m3_tac_kv,
        "m3_bfcl_long_kv": m3_bfcl_long_kv,
        "m3_bfcl_short_kv": m3_bfcl_short_kv,
    }


def _scenario_bucket_specs(scen: str) -> list[tuple[float, str, str]]:
    if scen == "M0":
        return [
            (0.35, "bfcl_ent", "M0:agile_bfcl_ent"),
            (0.25, "tac_ent", "M0:med_tac_ent"),
            (0.22, "tau_all", "M0:med_tau"),
            (0.10, "swe_all", "M0:heavy_swe"),
            (0.08, "sab_all", "M0:heavy_sab"),
        ]
    if scen == "M1":
        return [
            (0.52, "m1_bfcl_long", "M1:med_bfcl_long"),
            (0.18, "m1_tac_prefill", "M1:med_tac_prefill"),
            (0.12, "m1_swe_prefill", "M1:heavy_swe_prefill"),
            (0.18, "bfcl_short", "M1:agile_bfcl_short"),
        ]
    if scen == "M2":
        return [
            (0.24, "swe_decode", "M2:heavy_swe_decode"),
            (0.24, "sab_decode", "M2:heavy_sab_decode"),
            (0.52, "bfcl_short", "M2:agile_bfcl_short"),
        ]
    if scen == "M3":
        return [
            (0.28, "m3_swe_kv", "M3:heavy_swe_kv"),
            (0.28, "m3_tac_kv", "M3:med_tac_kv"),
            (0.32, "m3_bfcl_long_kv", "M3:med_bfcl_long_kv"),
            (0.12, "m3_bfcl_short_kv", "M3:agile_bfcl_short_kv"),
        ]
    if scen == "M4":
        return [
            (0.52, "tac_chunky_wait", "M4:med_tac_chunky_wait"),
            (0.26, "sab_chunky_wait", "M4:heavy_sab_chunky_wait"),
            (0.10, "swe_hi_wait", "M4:heavy_swe_hi_wait"),
            (0.12, "bfcl_probe", "M4:agile_bfcl_probe"),
        ]
    if scen == "M5":
        return [
            (0.50, "bfcl_short", "M5:agile_bfcl_short"),
            (0.30, "bfcl_serial", "M5:med_bfcl_serial"),
            (0.16, "tac_fast", "M5:agile_tac_fast"),
            (0.04, "swe_agile", "M5:heavy_swe_bg"),
        ]
    if scen == "M6":
        return [
            (0.50, "hp_lats", "M6:med_hotpot_lats"),
            (0.28, "bfcl_serial", "M6:med_bfcl_serial"),
            (0.15, "bfcl_short", "M6:agile_bfcl_short"),
            (0.07, "swe_agile", "M6:heavy_swe"),
        ]
    raise ValueError(f"Unsupported scenario: {scen}")


class _QuotaBucketDeck:
    def __init__(self, seed_key: str, specs: list[tuple[float, str, str]], cycle_size: int = 25) -> None:
        self._rng = random.Random(seed_key)
        tot_w = sum(w for w, _, _ in specs)
        raw_counts = [w / tot_w * cycle_size for w, _, _ in specs]
        int_counts = [max(1, int(round(c))) for c in raw_counts]
        while sum(int_counts) > cycle_size:
            idx_max = max(range(len(int_counts)), key=lambda i: (int_counts[i] - raw_counts[i], int_counts[i]))
            if int_counts[idx_max] > 1:
                int_counts[idx_max] -= 1
            else:
                break
        while sum(int_counts) < cycle_size:
            idx_min = max(range(len(int_counts)), key=lambda i: raw_counts[i] - int_counts[i])
            int_counts[idx_min] += 1

        self._base: list[tuple[str, str]] = []
        for cnt, (_, pname, tag) in zip(int_counts, specs):
            self._base.extend([(pname, tag)] * cnt)
        self._q: list[tuple[str, str]] = []

    def draw(self) -> tuple[str, str]:
        if not self._q:
            batch = list(self._base)
            self._rng.shuffle(batch)
            self._q = batch
        return self._q.pop(0)


def _scenario_offsets(
    scen: str, seed_key: str, start: float, end: float, rate_per_min: float, include_start: bool = True
) -> list[float]:
    if scen != "M4":
        return _coupled_poisson_offsets_in_range(seed_key, start, end, rate_per_min, include_start=include_start)
    spill = M4_WAVE_JITTER_S[1] * (M4_WAVE_SIZE - 1)
    heads = _coupled_poisson_offsets_in_range(
        f"{seed_key}:wave_heads", start, max(start + 1e-3, end - spill), rate_per_min / M4_WAVE_SIZE,
        include_start=include_start,
    )
    rng = random.Random(f"{seed_key}:wave_jitter")
    out: list[float] = []
    for h in heads:
        t = float(h)
        out.append(round(t, 4))
        for _ in range(M4_WAVE_SIZE - 1):
            t += rng.uniform(*M4_WAVE_JITTER_S)
            out.append(round(t, 4))
    return out


def build_v2_replay_arrivals(
    scenario: str,
    *,
    rate_per_min: float,
    out_csv: Path | None = None,
    out_meta_json: Path | None = None,
    seed: int = 42,
    warmup_s: float | None = None,
    scored_s: float | None = None,
    guard_s: float | None = None,
    urgent_ratio: float = 0.15,
    bg_unsolved_ratio: float = 0.20,
    batch_mode: str = "none",
    traj_root: Path = DEFAULT_TRAJ_ROOT,
) -> tuple[list[ArrivalRow], dict[str, Any]]:
    scen = scenario.strip().upper()
    if scen not in SUPPORTED_V2_SCENARIOS:
        raise ValueError(f"Expected scenario in {SUPPORTED_V2_SCENARIOS}, got {scenario!r}")
    if batch_mode not in VALID_BATCH_MODES:
        raise ValueError(f"Invalid batch_mode {batch_mode!r}")
    if rate_per_min <= 0 or not math.isfinite(rate_per_min):
        raise ValueError(f"Invalid rate_per_min={rate_per_min}")

    def_w, def_s, def_g = SCENARIO_TIMELINES_S[scen]
    eff_w = def_w if warmup_s is None else float(warmup_s)
    eff_s = def_s if scored_s is None else float(scored_s)
    eff_g = def_g if guard_s is None else float(guard_s)
    eff_dur = round(eff_w + eff_s + eff_g, 4)
    s_start = round(eff_w, 4)
    s_end = round(eff_w + eff_s, 4)

    catalog = load_trajectory_catalog(traj_root)
    subpools = build_disjoint_subpools(catalog)
    bucket_specs = _scenario_bucket_specs(scen)

    prefer_f_unscored = scen in ("M1", "M3")
    decks: dict[str, _StrictUniqueDualTierDeck] = {}

    def _get_deck(pname: str) -> _StrictUniqueDualTierDeck:
        deck = decks.get(pname)
        if deck is None:
            deck = _StrictUniqueDualTierDeck(
                f"{seed}:{scen}:deck:{pname}",
                subpools[pname],
                unscored_prefer_f=prefer_f_unscored,
            )
            decks[pname] = deck
        return deck

    staged: list[tuple[float, int, dict[str, Any], str, int, str]] = []
    order_counter = 0
    t_star = round((s_start + s_end) / 2.0, 4)

    # Draw Stage B (Scored) FIRST from decks so scored Tier-S selection is 100% deterministic & never starved by Warmup/Guard!
    bdeck_scored = _QuotaBucketDeck(f"{seed}:{scen}:bdeck_scored", bucket_specs)
    rng_prio = random.Random(f"{seed}:{scen}:rng_prio")
    s_offsets = _scenario_offsets(
        scen, f"{seed}:{scen}:scored", s_start, s_end, rate_per_min, include_start=True
    )
    scored_slots: list[tuple[float, str, str]] = []
    prio_draws: list[float] = []
    for s_off in s_offsets:
        pname, btag = bdeck_scored.draw()
        prio_draws.append(rng_prio.random())
        scored_slots.append((s_off, pname, btag))

    priorities = _assign_stratified_orthogonal_priorities(
        [btag for _, _, btag in scored_slots],
        prio_draws,
        urgent_ratio,
    )
    scored_staged: list[tuple[float, int, dict[str, Any], str, int, str]] = []
    for (s_off, pname, btag), prio in zip(scored_slots, priorities):
        prof = _get_deck(pname).draw_scored(prio, bg_unsolved_ratio)
        scored_staged.append((s_off, order_counter + 10000, prof, prio, 1, btag))
        order_counter += 1

    # Draw M6 shockwave BEFORE Warmup/Guard so unscored draws cannot starve or refill hp_lats Tier-S first
    m6_shock_staged: list[tuple[float, int, dict[str, Any], str, int, str]] = []
    if scen == "M6":
        for shock_delta in (-4.0, -2.8, -1.6, -0.5):
            shock_t = round(max(s_start, t_star + shock_delta), 4)
            s_prof = _get_deck("hp_lats").draw_scored("urgent", 0.0)
            m6_shock_staged.append((shock_t, order_counter + 30000, s_prof, "normal", 0, "M6:lats_branch_shock"))
            order_counter += 1

    # Stage A0 (M3 Special): 6 Monster-KV Seed Anchors at [0..15s] (`is_scored = 0`)
    if scen == "M3":
        for seed_b, seed_cid, seed_off in M3_SEED_SPECS:
            s_prof = catalog[(seed_b, seed_cid)]
            staged.append((round(seed_off, 4), order_counter, s_prof, "normal", 0, "M3:kv_seed_anchor"))
            order_counter += 1

    # Stage A: Warmup [0, s_start) (`is_scored = 0`)
    if s_start > 0.0:
        bdeck_warm = _QuotaBucketDeck(f"{seed}:{scen}:bdeck_warm", bucket_specs)
        w_start_off = 18.0 if scen == "M3" else 0.0
        w_offsets = _scenario_offsets(
            scen, f"{seed}:{scen}:warmup", w_start_off, s_start, rate_per_min, include_start=True
        )
        for w_off in w_offsets:
            pname, btag = bdeck_warm.draw()
            prof = _get_deck(pname).draw_unscored(bg_unsolved_ratio)
            staged.append((w_off, order_counter, prof, "normal", 0, f"{btag}:warmup"))
            order_counter += 1

    staged.extend(scored_staged)

    # Stage C: Tail Guard Window [s_end, eff_dur) (`is_scored = 0`)
    if eff_g > 0.0:
        bdeck_guard = _QuotaBucketDeck(f"{seed}:{scen}:bdeck_guard", bucket_specs)
        g_offsets = _scenario_offsets(
            scen, f"{seed}:{scen}:guard", s_end, eff_dur, rate_per_min, include_start=True
        )
        for g_off in g_offsets:
            pname, btag = bdeck_guard.draw()
            prof = _get_deck(pname).draw_unscored(bg_unsolved_ratio)
            staged.append((g_off, order_counter + 20000, prof, "normal", 0, f"{btag}:guard"))
            order_counter += 1

    # Scenario-Specific Shockwaves + Common Paired U1-U4 Probe Batch at t*
    if scen == "M1":
        for sh_b, sh_cid, sh_delta in M1_SHOCK_SPECS:
            sh_prof = catalog[(sh_b, sh_cid)]
            sh_t = round(max(s_start, t_star + sh_delta), 4)
            staged.append((sh_t, order_counter + 30000, sh_prof, "normal", 0, "M1:prefill_shock"))
            order_counter += 1
    elif scen == "M3":
        for sh_b, sh_cid, sh_delta in M3_SHOCK_SPECS:
            sh_prof = catalog[(sh_b, sh_cid)]
            sh_t = round(max(s_start, t_star + sh_delta), 4)
            staged.append((sh_t, order_counter + 30000, sh_prof, "normal", 0, "M3:kv_shock"))
            order_counter += 1
    elif scen == "M6":
        staged.extend(m6_shock_staged)

    eff_batch_mode = batch_mode if scen in PAIRED_BATCH_SCENARIOS else "none"
    if scen in PAIRED_BATCH_SCENARIOS and eff_batch_mode in ("normal", "urgent"):
        for u_name, u_bench, u_cid, u_rel_s in COMMON_U1_U4_SPECS:
            u_prof = catalog[(u_bench, u_cid)]
            assert u_prof["tier"] == "S", f"Probe {u_name} must be Tier S!"
            u_off = round(min(s_end - 1e-4, t_star + u_rel_s), 4)
            staged.append((u_off, order_counter + 40000, u_prof, eff_batch_mode, 1, f"{scen}:{u_name}"))
            order_counter += 1

    ordered = sorted(staged, key=lambda item: (round(item[0], 6), item[1]))
    rows: list[ArrivalRow] = []
    per_task_tier: dict[str, dict[str, Any]] = {}
    fam_total: dict[str, int] = {}
    fam_uniq: dict[str, set[str]] = {}
    scored_tier_counts = {"urgent_S": 0, "urgent_F": 0, "normal_S": 0, "normal_F": 0}
    seen_scored_keys: set[tuple[str, str]] = set()

    for seq_id, (off_s, _, prof, prio, is_scored, stag) in enumerate(ordered, start=1):
        rtid = f"seq_{seq_id:04d}"
        fam = prof["benchmark"]
        cid = prof["case_id"]
        if int(is_scored) == 1:
            if (fam, cid) in seen_scored_keys:
                raise AssertionError(f"[{scen}] Duplicate scored task instance {(fam, cid)} in arrivals!")
            seen_scored_keys.add((fam, cid))

        row = ArrivalRow(
            seq_id=seq_id,
            run_task_id=rtid,
            offset_s=round(max(0.0, float(off_s)), 6),
            benchmark=fam,
            case_id=cid,
            priority=prio,
            is_scored=int(is_scored),
            solo_agent_s=round(float(prof["solo_agent_s"]), 6),
            deadline_s=None,
            scenario_tag=stag,
        )
        row.validate()
        rows.append(row)
        per_task_tier[rtid] = {
            "slug": prof["slug"],
            "benchmark": fam,
            "case_id": cid,
            "tier": prof["tier"],
            "passed_in_solo": prof["passed"],
            "priority": prio,
            "is_scored": int(is_scored),
            "solo_agent_s": prof["solo_agent_s"],
            "max_prompt_tokens": prof["max_prompt_tokens"],
            "scenario_tag": stag,
        }
        fam_total[fam] = fam_total.get(fam, 0) + 1
        fam_uniq.setdefault(fam, set()).add(cid)
        if is_scored:
            k_st = f"{prio}_{'S' if prof['tier'] == 'S' else 'F'}"
            scored_tier_counts[k_st] = scored_tier_counts.get(k_st, 0) + 1

    bg_sig_payload = json.dumps(
        [
            [r.offset_s, r.benchmark, r.case_id, r.priority, r.is_scored, round(r.solo_agent_s, 6), r.scenario_tag]
            for r in rows
            if not any(r.scenario_tag.endswith(f":{u}") for u in ("U1", "U2", "U3", "U4"))
        ],
        separators=(",", ":"),
    )
    bg_sha256 = hashlib.sha256(bg_sig_payload.encode("utf-8")).hexdigest()[:16]

    meta = {
        "scenario": scen,
        "seed": seed,
        "rate_per_min": rate_per_min,
        "warmup_s": eff_w,
        "scored_s": eff_s,
        "guard_s": eff_g,
        "duration_s": eff_dur,
        "t_star_s": t_star,
        "urgent_ratio": urgent_ratio,
        "bg_unsolved_ratio": bg_unsolved_ratio,
        "batch_mode": eff_batch_mode,
        "total_arrivals": len(rows),
        "scored_arrivals": sum(r.is_scored for r in rows),
        "scored_tier_breakdown": scored_tier_counts,
        "family_draws_vs_unique": {
            f: {"draws": fam_total[f], "unique": len(fam_uniq[f])}
            for f in sorted(fam_total)
        },
        "background_fingerprint_sha256": bg_sha256,
        "tasks": per_task_tier,
    }

    if out_csv is not None:
        write_arrivals_csv(out_csv, rows)
    if out_meta_json is not None:
        out_meta_json.parent.mkdir(parents=True, exist_ok=True)
        out_meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return rows, meta


if __name__ == "__main__":
    print("=== Dry-Verifying M1 & M3 Zero-Duplicate Replay Schedules & Paired SHA-256 ===", flush=True)
    for sc in ("M1", "M3"):
        for lam in SCENARIO_SWEEP_GRIDS[sc]:
            bgs = set()
            for bm in ("none", "normal", "urgent"):
                rows, meta = build_v2_replay_arrivals(sc, rate_per_min=lam, batch_mode=bm)
                assert meta["scored_tier_breakdown"]["urgent_F"] == 0, f"Urgent F leak in {sc}!"
                bgs.add(meta["background_fingerprint_sha256"])
            assert len(bgs) == 1, f"Background SHA mismatch in {sc} @ {lam}: {bgs}"
            fstr = ", ".join(f"{k}:{v['draws']}(uniq={v['unique']})" for k, v in meta["family_draws_vs_unique"].items())
            print(
                f"  {sc} @ lam={lam:4.1f}/min: total={meta['total_arrivals']:3d} (urgent mode), "
                f"scored={meta['scored_arrivals']:2d}, tiers={meta['scored_tier_breakdown']} | {fstr} | bg_sha={next(iter(bgs))}",
                flush=True,
            )
    bgs_fb = set()
    for bm in ("none", "normal", "urgent"):
        _, meta_fb = build_v2_replay_arrivals(
            "M3", rate_per_min=18.5, warmup_s=75.0, scored_s=180.0, guard_s=45.0, batch_mode=bm
        )
        assert meta_fb["scored_tier_breakdown"]["urgent_F"] == 0
        bgs_fb.add(meta_fb["background_fingerprint_sha256"])
    assert len(bgs_fb) == 1
    print(
        f"  M3 @ lam=18.5/min (compact fallback 300s): total={meta_fb['total_arrivals']:3d}, "
        f"scored={meta_fb['scored_arrivals']:2d}, tiers={meta_fb['scored_tier_breakdown']} | bg_sha={next(iter(bgs_fb))}",
        flush=True,
    )
