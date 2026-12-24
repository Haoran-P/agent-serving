"""Scenario arrival schedule builder (`arrivals.csv`) calibrated from `solo_profiles.json`."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any

from bench.contracts import (
    SOLO_PROFILES_PATH,
    VALID_PRIORITIES,
    ArrivalRow,
)

ARRIVALS_CSV_COLUMNS: tuple[str, ...] = (
    "seq_id",
    "run_task_id",
    "offset_s",
    "benchmark",
    "case_id",
    "priority",
    "is_scored",
    "solo_agent_s",
    "deadline_s",
    "scenario_tag",
)

SUPPORTED_SCENARIOS: tuple[str, ...] = ("SMOKE4", "SMOKE5", "SMOKE6", "M1", "M2", "M3", "M4", "M5", "M6")
VALID_BATCH_MODES: tuple[str, ...] = ("none", "normal", "urgent")

# Canonical Common 4-Task Probe Batch (U1-U4) injected inside [t*, t* + 5s] for M1
COMMON_BATCH_SPECS: tuple[tuple[str, str, str, float], ...] = (
    ("U1", "bfcl", "multi_turn_miss_param_150", 0.0),
    ("U2", "bfcl", "multi_turn_base_108", 1.5),
    ("U3", "bfcl", "multi_turn_long_context_52", 3.0),
    ("U4", "swe", "astropy__astropy-12907", 4.5),
)

# Canonical 5-Task Cross-Family / Low-KV Parallel-Decode Probe Batch (U1-U5) for M1 inside [t*, t* + 5s]
M1_BATCH_SPECS: tuple[tuple[str, str, str, float], ...] = (
    ("U1", "bfcl", "multi_turn_miss_param_150", 0.0),
    ("U2", "tac", "ds-sql-exercise", 1.2),
    ("U3", "tau", "17", 2.4),
    ("U4", "bfcl", "multi_turn_long_context_52", 3.6),
    ("U5", "sab", "92", 4.8),
)

# Canonical 5-Task Cross-Family / Cross-Tier Probe Batch (U1-U5) for M3 inside [t*, t* + 5s]
M3_BATCH_SPECS: tuple[tuple[str, str, str, float], ...] = (
    ("U1", "bfcl", "multi_turn_miss_param_150", 0.0),
    ("U2", "tac", "ds-sql-exercise", 1.2),
    ("U3", "tau", "17", 2.4),
    ("U4", "bfcl", "multi_turn_long_context_52", 3.6),
    ("U5", "swe", "django__django-11049", 4.8),
)

# Canonical Common 4-Task Probe Batch (U1-U4) inside [t*, t* + 5s] for M6 (aligned with PPT.md)
M6_BATCH_SPECS: tuple[tuple[str, str, str, float], ...] = (
    ("U1", "bfcl", "multi_turn_miss_param_150", 0.0),
    ("U2", "bfcl", "multi_turn_miss_param_151", 1.5),
    ("U3", "bfcl", "multi_turn_base_108", 3.0),
    ("U4", "swe", "django__django-11049", 4.5),
)

# Canonical 4-family quick live verification schedule
SMOKE4_SPECS: tuple[tuple[float, str, str, str], ...] = (
    (0.0, "swe", "django__django-11049", "normal"),
    (2.0, "sab", "92", "normal"),
    (5.0, "tau", "17", "urgent"),
    (8.0, "bfcl", "multi_turn_base_108", "urgent"),
)

# Canonical 5-family quick live verification schedule (adds TAC service-free smoke task)
SMOKE5_SPECS: tuple[tuple[float, str, str, str], ...] = (
    *SMOKE4_SPECS,
    (10.0, "tac", "ds-sql-exercise", "normal"),
)

# Canonical 6-family quick live verification schedule (adds offline HotPotQA LATS smoke task)
SMOKE6_SPECS: tuple[tuple[float, str, str, str], ...] = (
    *SMOKE5_SPECS,
    (12.0, "hotpotqa", "5a7bbb64554299042af8f7cc", "urgent"),
)

DEFAULT_TAC_SOLO_S: dict[str, float] = {
    "ds-sql-exercise": 4.80,
    "sde-install-go": 4.59,
    "sde-install-openjdk": 3.95,
}

DEFAULT_HOTPOTQA_SOLO_S: dict[str, float] = {
    "5abd94525542992ac4f382d2": 8.0473,
    "5a8b57f25542995d1e6f1371": 3.3270,
    "5a7bbb64554299042af8f7cc": 3.7327,
}

DEFAULT_SCENARIO_RATES_PER_MIN: dict[str, float] = {
    "M1": 12.0,
    "M2": 4.5,
    "M3": 12.0,
    "M4": 5.5,
    "M5": 12.0,
    "M6": 12.0,
}

DEFAULT_SCENARIO_DURATIONS_S: dict[str, float] = {
    "M1": 360.0,
    "M2": 300.0,
    "M3": 420.0,
    "M4": 300.0,
    "M5": 300.0,
    "M6": 360.0,
}

M1_DEFAULT_WARMUP_S: float = 60.0
M1_DEFAULT_SCORED_S: float = 240.0
M1_DEFAULT_GUARD_S: float = 60.0

M3_DEFAULT_WARMUP_S: float = 120.0
M3_DEFAULT_SCORED_S: float = 240.0
M3_DEFAULT_GUARD_S: float = 60.0

M6_DEFAULT_WARMUP_S: float = 60.0
M6_DEFAULT_SCORED_S: float = 240.0
M6_DEFAULT_GUARD_S: float = 60.0


def load_solo_profiles(path: Path = SOLO_PROFILES_PATH) -> dict[tuple[str, str], dict[str, Any]]:
    """Load `solo_profiles.json` into a `(benchmark, case_id) -> profile` mapping."""
    resolved = Path(path)
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("profiles")
        if not isinstance(items, list):
            raise ValueError(f"Expected 'profiles' list in {resolved}")
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Unsupported solo profiles root type in {resolved}: {type(raw).__name__}")

    profiles: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in items:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid profile entry in {resolved}: {entry!r}")
        benchmark = str(entry["benchmark"]).strip()
        case_id = str(entry.get("task_id", entry.get("case_id", ""))).strip()
        if not benchmark or not case_id:
            raise ValueError(f"Missing benchmark or task_id in profile entry: {entry!r}")
        key = (benchmark, case_id)
        if key in profiles:
            raise ValueError(f"Duplicate solo profile key {key} in {resolved}")
        normalized = dict(entry)
        normalized["benchmark"] = benchmark
        normalized["task_id"] = case_id
        normalized["case_id"] = case_id
        profiles[key] = normalized
    if not profiles:
        raise ValueError(f"No task profiles found in {resolved}")
    return profiles


def write_arrivals_csv(path: Path, rows: list[ArrivalRow]) -> None:
    """Validate and atomically write deterministic `arrivals.csv`."""
    if not rows:
        raise ValueError("Cannot write empty arrivals schedule")
    seen_seq: set[int] = set()
    seen_ids: set[str] = set()
    for row in rows:
        row.validate()
        if row.seq_id in seen_seq:
            raise ValueError(f"Duplicate seq_id in arrivals: {row.seq_id}")
        if row.run_task_id in seen_ids:
            raise ValueError(f"Duplicate run_task_id in arrivals: {row.run_task_id}")
        seen_seq.add(row.seq_id)
        seen_ids.add(row.run_task_id)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        dir=target.parent,
        prefix=".arrivals-",
        suffix=".csv.tmp",
        delete=False,
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)
        try:
            writer = csv.DictWriter(tmp_file, fieldnames=ARRIVALS_CSV_COLUMNS, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        "seq_id": row.seq_id,
                        "run_task_id": row.run_task_id,
                        "offset_s": f"{row.offset_s:.6f}".rstrip("0").rstrip(".") if "." in f"{row.offset_s:.6f}" else f"{row.offset_s}",
                        "benchmark": row.benchmark,
                        "case_id": row.case_id,
                        "priority": row.priority,
                        "is_scored": row.is_scored,
                        "solo_agent_s": f"{row.solo_agent_s:.6f}".rstrip("0").rstrip("."),
                        "deadline_s": "" if row.deadline_s is None else f"{row.deadline_s:.6f}".rstrip("0").rstrip("."),
                        "scenario_tag": row.scenario_tag,
                    }
                )
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    os.replace(tmp_path, target)


def read_arrivals_csv(path: Path) -> list[ArrivalRow]:
    """Read and validate `arrivals.csv` into `ArrivalRow` instances."""
    resolved = Path(path)
    rows: list[ArrivalRow] = []
    seen_seq: set[int] = set()
    seen_ids: set[str] = set()
    with resolved.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = tuple(reader.fieldnames or ())
        missing = set(ARRIVALS_CSV_COLUMNS) - set(headers)
        if missing:
            raise ValueError(f"arrivals.csv missing required columns: {sorted(missing)}")
        for line_row in reader:
            deadline_raw = (line_row.get("deadline_s") or "").strip()
            row = ArrivalRow(
                seq_id=int(line_row["seq_id"]),
                run_task_id=line_row["run_task_id"].strip(),
                offset_s=float(line_row["offset_s"]),
                benchmark=line_row["benchmark"].strip(),
                case_id=line_row["case_id"].strip(),
                priority=line_row["priority"].strip(),
                is_scored=int(line_row.get("is_scored", 1)),
                solo_agent_s=float(line_row["solo_agent_s"]),
                deadline_s=float(deadline_raw) if deadline_raw else None,
                scenario_tag=(line_row.get("scenario_tag") or "").strip(),
            )
            row.validate()
            if row.seq_id in seen_seq:
                raise ValueError(f"Duplicate seq_id {row.seq_id} in {resolved}")
            if row.run_task_id in seen_ids:
                raise ValueError(f"Duplicate run_task_id {row.run_task_id!r} in {resolved}")
            seen_seq.add(row.seq_id)
            seen_ids.add(row.run_task_id)
            rows.append(row)
    if not rows:
        raise ValueError(f"No arrival rows in {resolved}")
    return rows


def _solvable_profiles(profiles: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    solvable = [
        p
        for p in profiles.values()
        if math.isclose(float(p.get("pass_rate", 0.0)), 1.0, rel_tol=0.0, abs_tol=1e-9)
        and float(p.get("solo_agent_s", 0.0)) > 0.0
    ]
    solvable.sort(key=lambda p: (p["benchmark"], p["case_id"]))
    if not solvable:
        raise ValueError("No solvable profiles with pass_rate == 1.0 and positive solo_agent_s")
    return solvable


def _resolve_exact_or_fallback(
    profiles: dict[tuple[str, str], dict[str, Any]],
    solvable: list[dict[str, Any]],
    benchmark: str,
    case_id: str,
    fallback_index: int = 0,
) -> dict[str, Any]:
    exact = profiles.get((benchmark, case_id))
    if (
        exact is not None
        and math.isclose(float(exact.get("pass_rate", 0.0)), 1.0, rel_tol=0.0, abs_tol=1e-9)
        and float(exact.get("solo_agent_s", 0.0)) > 0.0
    ):
        return exact
    same_family = [p for p in solvable if p["benchmark"] == benchmark]
    pool = same_family if same_family else solvable
    return pool[fallback_index % len(pool)]


def _filter_pool(
    solvable: list[dict[str, Any]],
    *,
    benchmark: str | None = None,
    pool_roles: tuple[str, ...] | None = None,
    tag_substr: str | None = None,
) -> list[dict[str, Any]]:
    matched = [
        p
        for p in solvable
        if (benchmark is None or p["benchmark"] == benchmark)
        and (pool_roles is None or str(p.get("pool_role", "")) in pool_roles)
        and (tag_substr is None or tag_substr in str(p.get("scenario_tags", "")))
    ]
    if matched:
        return matched
    if benchmark is not None:
        by_bench = [p for p in solvable if p["benchmark"] == benchmark]
        if by_bench:
            return by_bench
    return solvable


def _choose_weighted_pool(
    rng: random.Random,
    weighted_pools: list[tuple[float, list[dict[str, Any]], str]],
) -> tuple[dict[str, Any], str]:
    u_bucket = rng.random()
    u_item = rng.random()
    total_w = sum(w for w, _, _ in weighted_pools)
    acc = 0.0
    chosen_pool, chosen_tag = weighted_pools[-1][1], weighted_pools[-1][2]
    for weight, pool, tag in weighted_pools:
        acc += weight / total_w
        if u_bucket <= acc:
            chosen_pool, chosen_tag = pool, tag
            break
    idx = min(int(u_item * len(chosen_pool)), len(chosen_pool) - 1)
    return chosen_pool[idx], chosen_tag


def _poisson_offsets(rng: random.Random, duration_s: float, rate_per_min: float) -> list[float]:
    if rate_per_min <= 0 or not math.isfinite(rate_per_min):
        raise ValueError(f"rate_per_min must be finite and positive, got {rate_per_min}")
    lam_per_s = rate_per_min / 60.0
    offsets: list[float] = [0.0]
    cur = 0.0
    while True:
        cur += rng.expovariate(lam_per_s)
        if cur >= duration_s:
            break
        offsets.append(round(cur, 4))
    return offsets


def _finalize_rows(
    staged: list[tuple[float, int, dict[str, Any], str, int, str]],
) -> list[ArrivalRow]:
    # Sort strictly by (offset_s, insertion_order) and assign seq_0001..seq_NNNN
    ordered = sorted(staged, key=lambda item: (round(item[0], 6), item[1]))
    rows: list[ArrivalRow] = []
    for seq_id, (offset_s, _, prof, priority, is_scored, scenario_tag) in enumerate(ordered, start=1):
        row = ArrivalRow(
            seq_id=seq_id,
            run_task_id=f"seq_{seq_id:04d}",
            offset_s=round(max(0.0, float(offset_s)), 6),
            benchmark=str(prof["benchmark"]),
            case_id=str(prof["case_id"]),
            priority=priority,
            is_scored=int(is_scored),
            solo_agent_s=float(prof["solo_agent_s"]),
            deadline_s=None,
            scenario_tag=scenario_tag,
        )
        row.validate()
        rows.append(row)
    return rows


class _NoReplacementDeck:
    """Deterministic shuffled deck that deals profiles without replacement per full cycle."""

    def __init__(self, rng: random.Random, pool: list[dict[str, Any]]) -> None:
        if not pool:
            raise ValueError("Cannot initialize _NoReplacementDeck with an empty pool")
        self._rng = rng
        self._base = list(pool)
        self._queue: list[dict[str, Any]] = []

    def draw(self) -> dict[str, Any]:
        if not self._queue:
            batch = list(self._base)
            self._rng.shuffle(batch)
            self._queue = batch
        return self._queue.pop(0)


def _choose_weighted_deck(
    rng: random.Random,
    weighted_decks: list[tuple[float, _NoReplacementDeck, str]],
) -> tuple[dict[str, Any], str]:
    u_bucket = rng.random()
    total_w = sum(w for w, _, _ in weighted_decks)
    acc = 0.0
    chosen_deck, chosen_tag = weighted_decks[-1][1], weighted_decks[-1][2]
    for weight, deck, tag in weighted_decks:
        acc += weight / total_w
        if u_bucket <= acc:
            chosen_deck, chosen_tag = deck, tag
            break
    return chosen_deck.draw(), chosen_tag


def _coupled_poisson_offsets_in_range(
    seed_key: str,
    start_s: float,
    end_s: float,
    rate_per_min: float,
    *,
    include_start: bool = False,
) -> list[float]:
    """Generate Poisson arrivals via unit-rate time rescaling so count is strictly monotone in `rate_per_min`."""
    if rate_per_min <= 0 or not math.isfinite(rate_per_min):
        raise ValueError(f"rate_per_min must be finite and positive, got {rate_per_min}")
    if end_s <= start_s:
        return []
    rng = random.Random(seed_key)
    scale_s = 60.0 / rate_per_min
    offsets: list[float] = [round(start_s, 4)] if include_start else []
    cur = float(start_s)
    while True:
        cur += rng.expovariate(1.0) * scale_s
        if cur >= end_s:
            break
        offsets.append(round(cur, 4))
    return offsets


def _poisson_offsets_in_range(
    rng: random.Random,
    start_s: float,
    end_s: float,
    rate_per_min: float,
    *,
    include_start: bool = False,
) -> list[float]:
    if rate_per_min <= 0 or not math.isfinite(rate_per_min):
        raise ValueError(f"rate_per_min must be finite and positive, got {rate_per_min}")
    if end_s <= start_s:
        return []
    lam_per_s = rate_per_min / 60.0
    offsets: list[float] = [round(start_s, 4)] if include_start else []
    cur = float(start_s)
    while True:
        cur += rng.expovariate(lam_per_s)
        if cur >= end_s:
            break
        offsets.append(round(cur, 4))
    return offsets


def _assign_stratified_orthogonal_priorities(
    tags: list[str],
    prio_draws: list[float],
    urgent_ratio: float,
) -> list[str]:
    """Assign `urgent` vs `normal` orthogonally within Heavy / Medium / Agile tiers."""
    n = len(tags)
    priorities = ["normal"] * n
    if n == 0 or urgent_ratio <= 0.0:
        return priorities

    tiers: dict[str, list[int]] = {"heavy": [], "med": [], "agile": []}
    for idx, tag in enumerate(tags):
        if ":heavy_" in tag:
            tiers["heavy"].append(idx)
        elif ":med_" in tag:
            tiers["med"].append(idx)
        else:
            tiers["agile"].append(idx)

    for tier_idxs in tiers.values():
        m = len(tier_idxs)
        if m == 0:
            continue
        k_tier = min(m, round(m * urgent_ratio))
        if k_tier == 0 and urgent_ratio >= 0.15 and m >= 3:
            k_tier = 1
        ranked = sorted(tier_idxs, key=lambda i: (prio_draws[i], i))
        for chosen_idx in ranked[:k_tier]:
            priorities[chosen_idx] = "urgent"

    if n >= 2 and "urgent" not in priorities:
        best_idx = min(range(n), key=lambda i: (prio_draws[i], i))
        priorities[best_idx] = "urgent"
    return priorities


def build_scenario_arrivals(
    scenario: str,
    *,
    out_csv: Path | None = None,
    seed: int = 42,
    duration_s: float | None = None,
    warmup_s: float | None = None,
    guard_s: float | None = None,
    rate_per_min: float | None = None,
    urgent_ratio: float = 0.20,
    batch_mode: str = "urgent",
    solo_profiles_path: Path = SOLO_PROFILES_PATH,
) -> list[ArrivalRow]:
    """Build deterministic outer arrival schedule (`ArrivalRow` list and optional CSV).

    Scenarios supported:
      - `SMOKE4` / `SMOKE5`: 4/5-family quick live smoke verification.
      - `M1`: Heavy-input Prefill shock + paired `U1-U4` batch at `t* = duration_s / 2`.
      - `M2`: Sustained Decode competition (`SAB` + `SWE` + short/med `BFCL`, Poisson).
      - `M3`: Large KV residency & continuation across 5 families (`35%` Heavy `SWE+TAC` + `35%` Med-Long
              `BFCL_32k+Tau` + `30%` Agile `BFCL_short+TAC_light`), 3-stage sandwich timeline
              (`warmup [0, warmup_s)` `is_scored=0` -> `scored [warmup_s, duration_s-guard_s)` `is_scored=1`
              with stratified orthogonal `urgent_ratio` -> `tail guard [duration_s-guard_s, duration_s)`
              `is_scored=0`) + paired `U1-U5` probe batch inside `[t*, t* + 5s]`.
      - `M4`: Tool-wait & compute complementarity (`SAB` + `SWE` + `tau` + short `BFCL`).
      - `M5`: High-frequency short agent calls (`BFCL` short/multi-turn + `SWE` background).
    """
    scen = scenario.strip().upper()
    if scen not in SUPPORTED_SCENARIOS:
        raise ValueError(f"Unsupported scenario {scenario!r}; expected one of {SUPPORTED_SCENARIOS}")
    if batch_mode not in VALID_BATCH_MODES:
        raise ValueError(f"Invalid batch_mode {batch_mode!r}; expected one of {VALID_BATCH_MODES}")
    eff_duration = (
        DEFAULT_SCENARIO_DURATIONS_S.get(scen, 300.0) if duration_s is None else float(duration_s)
    )
    if not (math.isfinite(eff_duration) and eff_duration > 0.0):
        raise ValueError(f"duration_s must be finite and positive, got {duration_s}")
    if not (math.isfinite(urgent_ratio) and 0.0 <= urgent_ratio <= 1.0):
        raise ValueError(f"urgent_ratio must be in [0.0, 1.0], got {urgent_ratio}")

    profiles = load_solo_profiles(solo_profiles_path)
    solvable = _solvable_profiles(profiles)

    # 1. SMOKE4 / SMOKE5 / SMOKE6 deterministic multi-family schedules
    if scen in ("SMOKE4", "SMOKE5", "SMOKE6"):
        smoke_specs = (
            SMOKE4_SPECS
            if scen == "SMOKE4"
            else (SMOKE5_SPECS if scen == "SMOKE5" else SMOKE6_SPECS)
        )
        staged_smoke: list[tuple[float, int, dict[str, Any], str, int, str]] = []
        for idx, (offset_s, bench, cid, prio) in enumerate(smoke_specs):
            if prio not in VALID_PRIORITIES:
                raise ValueError(f"Invalid priority in {scen} spec: {prio}")
            if bench == "tac" and (bench, cid) not in profiles:
                prof = {
                    "benchmark": "tac",
                    "case_id": cid,
                    "task_id": cid,
                    "solo_agent_s": DEFAULT_TAC_SOLO_S.get(cid, 4.8),
                    "pass_rate": 1.0,
                }
            elif bench == "hotpotqa" and (bench, cid) not in profiles:
                prof = {
                    "benchmark": "hotpotqa",
                    "case_id": cid,
                    "task_id": cid,
                    "solo_agent_s": DEFAULT_HOTPOTQA_SOLO_S.get(cid, 7.5),
                    "pass_rate": 1.0,
                }
            else:
                prof = _resolve_exact_or_fallback(profiles, solvable, bench, cid, fallback_index=idx)
            staged_smoke.append((offset_s, idx, prof, prio, 1, scen))
        rows = _finalize_rows(staged_smoke)
        if out_csv is not None:
            write_arrivals_csv(out_csv, rows)
        return rows

    eff_rate = DEFAULT_SCENARIO_RATES_PER_MIN[scen] if rate_per_min is None else float(rate_per_min)
    if eff_rate <= 0.0 or not math.isfinite(eff_rate):
        raise ValueError(f"rate_per_min must be finite and positive, got {eff_rate}")
    bg_rng = random.Random(seed)

    # Construct scenario-specific solvable pools
    bfcl_single = _filter_pool(solvable, benchmark="bfcl", pool_roles=("single_turn_short",))
    bfcl_short_med = _filter_pool(
        solvable,
        benchmark="bfcl",
        pool_roles=("single_turn_short", "multi_turn_short_med"),
    )
    bfcl_multi_med = _filter_pool(solvable, benchmark="bfcl", pool_roles=("multi_turn_short_med",))
    bfcl_long_ctx = _filter_pool(solvable, benchmark="bfcl", pool_roles=("long_context_32k_safe",))
    tau_all = _filter_pool(solvable, benchmark="tau")
    tau_kv = _filter_pool(solvable, benchmark="tau", tag_substr="M3_kv")
    sab_solvable = _filter_pool(solvable, benchmark="sab")
    sab_wait = _filter_pool(solvable, benchmark="sab", tag_substr="M4_wait")
    swe_solvable = _filter_pool(solvable, benchmark="swe")
    hotpotqa_solvable = [p for p in solvable if p["benchmark"] == "hotpotqa"]
    if not hotpotqa_solvable:
        hotpotqa_solvable = [
            {
                "benchmark": "hotpotqa",
                "case_id": cid,
                "task_id": cid,
                "solo_agent_s": solo_s,
                "pass_rate": 1.0,
                "pool_role": "lats_parallel_tree",
            }
            for cid, solo_s in sorted(DEFAULT_HOTPOTQA_SOLO_S.items())
        ]
    swe_heavy_prompt = sorted(
        swe_solvable,
        key=lambda p: (int(p.get("max_prompt_tokens", 0)), p["case_id"]),
        reverse=True,
    )[: max(1, min(5, len(swe_solvable)))]

    tac_solvable = [
        p for p in solvable if p["benchmark"] == "tac" and p["case_id"] != "qa-escalate-emergency"
    ]
    tac_m3_heavy = [
        p
        for p in tac_solvable
        if int(p.get("input_tokens", p.get("total_input_tokens_median", 0)) or 0) >= 60000
        and float(p["solo_agent_s"]) <= 180.0
    ] or tac_solvable or swe_solvable
    tac_m3_light = [
        p
        for p in tac_solvable
        if int(p.get("input_tokens", p.get("total_input_tokens_median", 0)) or 0) < 60000
        and float(p["solo_agent_s"]) <= 30.0
    ] or tac_solvable or bfcl_short_med

    # Background tasks in M1 include heavy-prefill background candidates (unscored if pass_rate < 1.0)
    heavy_prefill_bg = sorted(
        [
            p
            for p in profiles.values()
            if float(p.get("solo_agent_s", 0.0)) > 0.0
            and float(p.get("solo_agent_s", 0.0)) <= max(120.0, eff_duration * 0.6)
            and (
                "M1_prefill" in str(p.get("scenario_tags", ""))
                or int(p.get("first_turn_prompt_tokens", 0)) >= 3000
                or int(p.get("max_prompt_jump_tokens", 0)) >= 5000
            )
        ],
        key=lambda p: (p["benchmark"], p["case_id"]),
    )
    if not heavy_prefill_bg:
        heavy_prefill_bg = bfcl_long_ctx

    staged: list[tuple[float, int, dict[str, Any], str, int, str]] = []
    order_counter = 0

    if scen == "M3":
        total_std = M3_DEFAULT_WARMUP_S + M3_DEFAULT_SCORED_S + M3_DEFAULT_GUARD_S
        if warmup_s is None and guard_s is None:
            if math.isclose(eff_duration, total_std, rel_tol=0.0, abs_tol=1e-6):
                eff_warmup = M3_DEFAULT_WARMUP_S
                eff_guard = M3_DEFAULT_GUARD_S
            else:
                eff_warmup = round(eff_duration * (M3_DEFAULT_WARMUP_S / total_std), 4)
                eff_guard = round(eff_duration * (M3_DEFAULT_GUARD_S / total_std), 4)
        else:
            eff_warmup = 0.0 if warmup_s is None else float(warmup_s)
            eff_guard = 0.0 if guard_s is None else float(guard_s)

        if not (math.isfinite(eff_warmup) and eff_warmup >= 0.0):
            raise ValueError(f"warmup_s must be finite and >= 0, got {warmup_s}")
        if not (math.isfinite(eff_guard) and eff_guard >= 0.0):
            raise ValueError(f"guard_s must be finite and >= 0, got {guard_s}")
        if eff_warmup + eff_guard >= eff_duration:
            raise ValueError(
                f"warmup_s ({eff_warmup}) + guard_s ({eff_guard}) must be < duration_s ({eff_duration})"
            )

        scored_start_s = round(eff_warmup, 4)
        scored_end_s = round(eff_duration - eff_guard, 4)

        # 35% Heavy (20% SWE + 15% TAC heavy) + 35% Med-Long (20% BFCL 32K + 15% Tau) + 30% Agile (20% BFCL short + 10% TAC light)
        m3_pools: list[tuple[float, list[dict[str, Any]], str]] = [
            (0.20, swe_solvable, "M3:heavy_swe"),
            (0.15, tac_m3_heavy, "M3:heavy_tac"),
            (0.20, bfcl_long_ctx, "M3:med_bfcl_32k"),
            (0.15, tau_kv, "M3:med_tau_kv"),
            (0.20, bfcl_short_med, "M3:agile_bfcl"),
            (0.10, tac_m3_light, "M3:agile_tac"),
        ]
        m3_guard_pools: list[tuple[float, list[dict[str, Any]], str]] = [
            (
                w,
                [p for p in pool if float(p["solo_agent_s"]) <= 65.0] or pool,
                tag,
            )
            for w, pool, tag in m3_pools
        ]

        # Stage A: Warmup [0, scored_start_s) (is_scored = 0) — initial heavy seed burst + Poisson warmup
        if scored_start_s > 0.0:
            n_seed = (
                min(6, max(2, round(eff_rate * 0.5)))
                if scored_start_s >= 30.0
                else min(2, max(1, int(max(1.0, scored_start_s / 5.0))))
            )
            seed_span_s = min(15.0, scored_start_s * 0.25)
            seed_step = seed_span_s / max(1, n_seed - 1) if n_seed > 1 else 0.0
            heavy_seed_pools = (swe_solvable, tac_m3_heavy)
            for s_i in range(n_seed):
                s_off = round(min(max(0.0, scored_start_s - 1e-4), s_i * seed_step), 4)
                h_pool = heavy_seed_pools[s_i % 2]
                h_prof = h_pool[int(bg_rng.random() * len(h_pool)) % len(h_pool)]
                staged.append((s_off, order_counter, h_prof, "normal", 0, "M3:warmup_seed"))
                order_counter += 1

            warmup_offsets = _poisson_offsets_in_range(
                bg_rng, seed_span_s, scored_start_s, eff_rate, include_start=False
            )
            for w_off in warmup_offsets:
                w_prof, w_tag = _choose_weighted_pool(bg_rng, m3_pools)
                _ = bg_rng.random()
                staged.append((w_off, order_counter, w_prof, "normal", 0, f"{w_tag}:warmup"))
                order_counter += 1

        # Stage B: Scored Steady-State Window [scored_start_s, scored_end_s) (is_scored = 1)
        scored_offsets = _poisson_offsets_in_range(
            bg_rng, scored_start_s, scored_end_s, eff_rate, include_start=True
        )
        m3_scored_items: list[tuple[float, dict[str, Any], str]] = []
        m3_prio_draws: list[float] = []
        for s_off in scored_offsets:
            s_prof, s_tag = _choose_weighted_pool(bg_rng, m3_pools)
            m3_prio_draws.append(bg_rng.random())
            m3_scored_items.append((s_off, s_prof, s_tag))

        m3_priorities = _assign_stratified_orthogonal_priorities(
            [item[2] for item in m3_scored_items],
            m3_prio_draws,
            urgent_ratio,
        )
        for (s_off, s_prof, s_tag), s_prio in zip(m3_scored_items, m3_priorities):
            staged.append((s_off, order_counter, s_prof, s_prio, 1, s_tag))
            order_counter += 1

        # Stage C: Tail Guard Window [scored_end_s, eff_duration) (is_scored = 0)
        if eff_guard > 0.0:
            guard_offsets = _poisson_offsets_in_range(
                bg_rng, scored_end_s, eff_duration, eff_rate, include_start=True
            )
            for g_off in guard_offsets:
                g_prof, g_tag = _choose_weighted_pool(bg_rng, m3_guard_pools)
                _ = bg_rng.random()
                staged.append((g_off, order_counter, g_prof, "normal", 0, f"{g_tag}:guard"))
                order_counter += 1

        # Paired 5-task cross-family probe batch U1-U5 at center t* of scored window
        t_star = round((scored_start_s + scored_end_s) / 2.0, 4)
        if batch_mode in ("normal", "urgent"):
            rem_scored = max(1e-3, scored_end_s - t_star)
            window_scale = 1.0 if rem_scored >= 5.0 else max(0.05, rem_scored / 5.0)
            for u_idx, (u_name, u_bench, u_cid, u_rel_s) in enumerate(M3_BATCH_SPECS):
                u_prof = _resolve_exact_or_fallback(profiles, solvable, u_bench, u_cid, fallback_index=u_idx)
                u_off = round(min(scored_end_s - 1e-4, t_star + u_rel_s * window_scale), 4)
                staged.append((u_off, order_counter, u_prof, batch_mode, 1, f"M3:{u_name}"))
                order_counter += 1

        rows = _finalize_rows(staged)
        if out_csv is not None:
            write_arrivals_csv(out_csv, rows)
        return rows

    if scen == "M1":
        total_m1 = M1_DEFAULT_WARMUP_S + M1_DEFAULT_SCORED_S + M1_DEFAULT_GUARD_S
        if warmup_s is None and guard_s is None:
            if math.isclose(eff_duration, total_m1, rel_tol=0.0, abs_tol=1e-6):
                eff_warmup = M1_DEFAULT_WARMUP_S
                eff_guard = M1_DEFAULT_GUARD_S
            else:
                eff_warmup = round(eff_duration * (M1_DEFAULT_WARMUP_S / total_m1), 4)
                eff_guard = round(eff_duration * (M1_DEFAULT_GUARD_S / total_m1), 4)
        else:
            eff_warmup = 0.0 if warmup_s is None else float(warmup_s)
            eff_guard = 0.0 if guard_s is None else float(guard_s)

        if not (math.isfinite(eff_warmup) and eff_warmup >= 0.0):
            raise ValueError(f"warmup_s must be finite and >= 0, got {warmup_s}")
        if not (math.isfinite(eff_guard) and eff_guard >= 0.0):
            raise ValueError(f"guard_s must be finite and >= 0, got {guard_s}")
        if eff_warmup + eff_guard >= eff_duration:
            raise ValueError(
                f"warmup_s ({eff_warmup}) + guard_s ({eff_guard}) must be < duration_s ({eff_duration})"
            )

        scored_start_s = round(eff_warmup, 4)
        scored_end_s = round(eff_duration - eff_guard, 4)

        probe_keys = {(u_bench, u_cid) for _, u_bench, u_cid, _ in M1_BATCH_SPECS}

        def _excl_probes(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
            filtered = [p for p in pool if (p["benchmark"], p["case_id"]) not in probe_keys]
            return filtered if filtered else pool

        m1_bfcl_long = _excl_probes(
            [p for p in bfcl_long_ctx if float(p["solo_agent_s"]) <= 12.5] or bfcl_long_ctx
        )
        m1_tac_doc = _excl_probes(
            [
                p
                for p in tac_solvable
                if int(p.get("input_tokens", p.get("total_input_tokens_median", 0)) or 0) >= 22000
                and float(p["solo_agent_s"]) <= 17.5
            ]
            or tac_m3_light
        )
        m1_sab_decode = _excl_probes(
            [p for p in sab_solvable if float(p["solo_agent_s"]) <= 85.0] or sab_solvable
        )
        m1_bfcl_agile = _excl_probes(bfcl_multi_med or bfcl_short_med)
        m1_tau_agile = _excl_probes(
            [p for p in tau_all if float(p["solo_agent_s"]) <= 19.0] or tau_all
        )

        deck_bfcl_long = _NoReplacementDeck(bg_rng, m1_bfcl_long)
        deck_tac_doc = _NoReplacementDeck(bg_rng, m1_tac_doc)
        deck_sab_decode = _NoReplacementDeck(bg_rng, m1_sab_decode)
        deck_bfcl_agile = _NoReplacementDeck(bg_rng, m1_bfcl_agile)
        deck_tau_agile = _NoReplacementDeck(bg_rng, m1_tau_agile)

        # Purified PDI mix (zero KV-hogging SWE!):
        #   70% Fast-Exit Cold-Prefill Hammers (55% BFCL_long <=12.5s + 15% TAC_doc <=17.5s)
        # + 30% Low-KV Continuous Parallel-Decode Stream (10% SAB <3K prompt + 10% BFCL_multi + 10% Tau)
        m1_decks: list[tuple[float, _NoReplacementDeck, str]] = [
            (0.55, deck_bfcl_long, "M1:med_bfcl_long"),
            (0.15, deck_tac_doc, "M1:med_tac_fast_doc"),
            (0.10, deck_sab_decode, "M1:heavy_sab_decode"),
            (0.10, deck_bfcl_agile, "M1:agile_bfcl"),
            (0.10, deck_tau_agile, "M1:agile_tau"),
        ]

        # Stage A: Warmup [0, scored_start_s) (is_scored = 0)
        if scored_start_s > 0.0:
            warmup_offsets = _coupled_poisson_offsets_in_range(
                f"{seed}:M1:warmup", 0.0, scored_start_s, eff_rate, include_start=True
            )
            for w_off in warmup_offsets:
                w_prof, w_tag = _choose_weighted_deck(bg_rng, m1_decks)
                _ = bg_rng.random()
                staged.append((w_off, order_counter, w_prof, "normal", 0, f"{w_tag}:warmup"))
                order_counter += 1

        # Stage B: Scored Steady-State Window [scored_start_s, scored_end_s) (is_scored = 1)
        scored_offsets = _coupled_poisson_offsets_in_range(
            f"{seed}:M1:scored", scored_start_s, scored_end_s, eff_rate, include_start=True
        )
        m1_scored_items: list[tuple[float, dict[str, Any], str]] = []
        m1_prio_draws: list[float] = []
        for s_off in scored_offsets:
            s_prof, s_tag = _choose_weighted_deck(bg_rng, m1_decks)
            m1_prio_draws.append(bg_rng.random())
            m1_scored_items.append((s_off, s_prof, s_tag))

        m1_priorities = _assign_stratified_orthogonal_priorities(
            [item[2] for item in m1_scored_items],
            m1_prio_draws,
            urgent_ratio,
        )
        for (s_off, s_prof, s_tag), s_prio in zip(m1_scored_items, m1_priorities):
            staged.append((s_off, order_counter, s_prof, s_prio, 1, s_tag))
            order_counter += 1

        # Stage C: Tail Guard Window [scored_end_s, eff_duration) (is_scored = 0)
        if eff_guard > 0.0:
            guard_offsets = _coupled_poisson_offsets_in_range(
                f"{seed}:M1:guard", scored_end_s, eff_duration, eff_rate, include_start=True
            )
            for g_off in guard_offsets:
                g_prof, g_tag = _choose_weighted_deck(bg_rng, m1_decks)
                _ = bg_rng.random()
                staged.append((g_off, order_counter, g_prof, "normal", 0, f"{g_tag}:guard"))
                order_counter += 1

        # Deterministic 4-task Prefill Shock Wave immediately preceding t* (3 distinct BFCL long + 1 TAC doc)
        t_star = round((scored_start_s + scored_end_s) / 2.0, 4)
        pre_span = max(0.2, t_star - scored_start_s)
        shock_scale = 1.0 if pre_span >= 4.5 else pre_span / 4.5
        shock_specs = (
            (-4.0, deck_bfcl_long),
            (-2.7, deck_bfcl_long),
            (-1.5, deck_tac_doc),
            (-0.5, deck_bfcl_long),
        )
        for shock_delta, s_deck in shock_specs:
            shock_t = round(max(scored_start_s, t_star + shock_delta * shock_scale), 4)
            s_prof = s_deck.draw()
            staged.append((shock_t, order_counter, s_prof, "normal", 0, "M1:prefill_shock"))
            order_counter += 1

        # Paired 5-task cross-family probe batch U1-U5 right after the Prefill Shock Wave at t*
        if batch_mode in ("normal", "urgent"):
            rem_scored = max(1e-3, scored_end_s - t_star)
            window_scale = 1.0 if rem_scored >= 5.0 else max(0.05, rem_scored / 5.0)
            for u_idx, (u_name, u_bench, u_cid, u_rel_s) in enumerate(M1_BATCH_SPECS):
                u_prof = _resolve_exact_or_fallback(profiles, solvable, u_bench, u_cid, fallback_index=u_idx)
                u_off = round(min(scored_end_s - 1e-4, t_star + u_rel_s * window_scale), 4)
                staged.append((u_off, order_counter, u_prof, batch_mode, 1, f"M1:{u_name}"))
                order_counter += 1

        rows = _finalize_rows(staged)
        if out_csv is not None:
            write_arrivals_csv(out_csv, rows)
        return rows

    if scen == "M6":
        total_m6 = M6_DEFAULT_WARMUP_S + M6_DEFAULT_SCORED_S + M6_DEFAULT_GUARD_S
        if warmup_s is None and guard_s is None:
            if math.isclose(eff_duration, total_m6, rel_tol=0.0, abs_tol=1e-6):
                eff_warmup = M6_DEFAULT_WARMUP_S
                eff_guard = M6_DEFAULT_GUARD_S
            else:
                eff_warmup = round(eff_duration * (M6_DEFAULT_WARMUP_S / total_m6), 4)
                eff_guard = round(eff_duration * (M6_DEFAULT_GUARD_S / total_m6), 4)
        else:
            eff_warmup = 0.0 if warmup_s is None else float(warmup_s)
            eff_guard = 0.0 if guard_s is None else float(guard_s)

        if not (math.isfinite(eff_warmup) and eff_warmup >= 0.0):
            raise ValueError(f"warmup_s must be finite and >= 0, got {warmup_s}")
        if not (math.isfinite(eff_guard) and eff_guard >= 0.0):
            raise ValueError(f"guard_s must be finite and >= 0, got {guard_s}")
        if eff_warmup + eff_guard >= eff_duration:
            raise ValueError(
                f"warmup_s ({eff_warmup}) + guard_s ({eff_guard}) must be < duration_s ({eff_duration})"
            )

        scored_start_s = round(eff_warmup, 4)
        scored_end_s = round(eff_duration - eff_guard, 4)

        probe_keys = {(u_bench, u_cid) for _, u_bench, u_cid, _ in M6_BATCH_SPECS}

        def _excl_m6_probes(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
            filtered = [p for p in pool if (p["benchmark"], p["case_id"]) not in probe_keys]
            return filtered if filtered else pool

        m6_hotpot_lats = _excl_m6_probes(hotpotqa_solvable)
        m6_bfcl_multi = _excl_m6_probes(bfcl_multi_med or bfcl_short_med)
        m6_swe = _excl_m6_probes(swe_solvable)
        m6_swe_guard = [p for p in m6_swe if float(p["solo_agent_s"]) <= 80.0] or m6_swe
        m6_bfcl_short = _excl_m6_probes(bfcl_single or bfcl_short_med)

        deck_hotpot_lats = _NoReplacementDeck(random.Random(f"{seed}:M6:deck_hotpot"), m6_hotpot_lats)
        deck_bfcl_multi = _NoReplacementDeck(random.Random(f"{seed}:M6:deck_bfcl_multi"), m6_bfcl_multi)
        deck_swe = _NoReplacementDeck(random.Random(f"{seed}:M6:deck_swe"), m6_swe)
        deck_swe_guard = _NoReplacementDeck(random.Random(f"{seed}:M6:deck_swe_guard"), m6_swe_guard)
        deck_bfcl_short = _NoReplacementDeck(random.Random(f"{seed}:M6:deck_bfcl_short"), m6_bfcl_short)

        # Strict PPT.md M6 task mix:
        #   40% HotPotQA x LATS (MCTS) + 30% BFCL multi-turn + 20% SWE + 10% short BFCL
        m6_decks: list[tuple[float, _NoReplacementDeck, str]] = [
            (0.40, deck_hotpot_lats, "M6:med_hotpot_lats"),
            (0.30, deck_bfcl_multi, "M6:med_bfcl_multi"),
            (0.20, deck_swe, "M6:heavy_swe"),
            (0.10, deck_bfcl_short, "M6:agile_bfcl_short"),
        ]
        m6_guard_decks: list[tuple[float, _NoReplacementDeck, str]] = [
            (0.40, deck_hotpot_lats, "M6:med_hotpot_lats"),
            (0.30, deck_bfcl_multi, "M6:med_bfcl_multi"),
            (0.20, deck_swe_guard, "M6:heavy_swe"),
            (0.10, deck_bfcl_short, "M6:agile_bfcl_short"),
        ]

        # Stage A: Warmup [0, scored_start_s) (is_scored = 0)
        if scored_start_s > 0.0:
            rng_warm = random.Random(f"{seed}:M6:rng_warm")
            warmup_offsets = _coupled_poisson_offsets_in_range(
                f"{seed}:M6:warmup", 0.0, scored_start_s, eff_rate, include_start=True
            )
            for w_off in warmup_offsets:
                w_prof, w_tag = _choose_weighted_deck(rng_warm, m6_decks)
                _ = rng_warm.random()
                staged.append((w_off, order_counter, w_prof, "normal", 0, f"{w_tag}:warmup"))
                order_counter += 1

        # Stage B: Scored Steady-State Window [scored_start_s, scored_end_s) (is_scored = 1)
        rng_scored = random.Random(f"{seed}:M6:rng_scored")
        scored_offsets = _coupled_poisson_offsets_in_range(
            f"{seed}:M6:scored", scored_start_s, scored_end_s, eff_rate, include_start=True
        )
        m6_scored_items: list[tuple[float, dict[str, Any], str]] = []
        m6_prio_draws: list[float] = []
        for s_off in scored_offsets:
            s_prof, s_tag = _choose_weighted_deck(rng_scored, m6_decks)
            m6_prio_draws.append(rng_scored.random())
            m6_scored_items.append((s_off, s_prof, s_tag))

        m6_priorities = _assign_stratified_orthogonal_priorities(
            [item[2] for item in m6_scored_items],
            m6_prio_draws,
            urgent_ratio,
        )
        if urgent_ratio > 0.0 and m6_priorities and "urgent" not in m6_priorities:
            best_idx = min(range(len(m6_priorities)), key=lambda i: (m6_prio_draws[i], i))
            m6_priorities[best_idx] = "urgent"

        for (s_off, s_prof, s_tag), s_prio in zip(m6_scored_items, m6_priorities):
            staged.append((s_off, order_counter, s_prof, s_prio, 1, s_tag))
            order_counter += 1

        # Stage C: Tail Guard Window [scored_end_s, eff_duration) (is_scored = 0)
        if eff_guard > 0.0:
            rng_guard = random.Random(f"{seed}:M6:rng_guard")
            guard_offsets = _coupled_poisson_offsets_in_range(
                f"{seed}:M6:guard", scored_end_s, eff_duration, eff_rate, include_start=True
            )
            for g_off in guard_offsets:
                g_prof, g_tag = _choose_weighted_deck(rng_guard, m6_guard_decks)
                _ = rng_guard.random()
                staged.append((g_off, order_counter, g_prof, "normal", 0, f"{g_tag}:guard"))
                order_counter += 1

        # Deterministic 4-task LATS Concurrent Branching Shock Wave immediately preceding t*
        t_star = round((scored_start_s + scored_end_s) / 2.0, 4)
        pre_span = max(0.2, t_star - scored_start_s)
        shock_scale = 1.0 if pre_span >= 4.5 else pre_span / 4.5
        for shock_delta in (-4.0, -2.8, -1.6, -0.5):
            shock_t = round(max(scored_start_s, t_star + shock_delta * shock_scale), 4)
            s_prof = deck_hotpot_lats.draw()
            staged.append((shock_t, order_counter, s_prof, "normal", 0, "M6:lats_branch_shock"))
            order_counter += 1

        # Paired Common 4-task probe batch U1-U4 inside [t*, t* + 5s]
        if batch_mode in ("normal", "urgent"):
            rem_scored = max(1e-3, scored_end_s - t_star)
            window_scale = 1.0 if rem_scored >= 5.0 else max(0.05, rem_scored / 5.0)
            for u_idx, (u_name, u_bench, u_cid, u_rel_s) in enumerate(M6_BATCH_SPECS):
                u_prof = _resolve_exact_or_fallback(profiles, solvable, u_bench, u_cid, fallback_index=u_idx)
                u_off = round(min(scored_end_s - 1e-4, t_star + u_rel_s * window_scale), 4)
                staged.append((u_off, order_counter, u_prof, batch_mode, 1, f"M6:{u_name}"))
                order_counter += 1

        rows = _finalize_rows(staged)
        if out_csv is not None:
            write_arrivals_csv(out_csv, rows)
        return rows

    offsets = _poisson_offsets(bg_rng, eff_duration, eff_rate)

    if scen == "M2":
        # Sustained Decode competition: SAB + SWE + short/med BFCL balanced mix, Poisson arrivals
        m2_pools: list[tuple[float, list[dict[str, Any]], str]] = [
            (0.25, sab_solvable, "M2:sab_decode"),
            (0.25, swe_solvable, "M2:swe_decode"),
            (0.50, bfcl_short_med, "M2:bfcl_short_med"),
        ]
        prio_draws: list[float] = []
        raw_items: list[tuple[float, dict[str, Any], str]] = []
        for off in offsets:
            prof, tag = _choose_weighted_pool(bg_rng, m2_pools)
            prio_draws.append(bg_rng.random())
            raw_items.append((off, prof, tag))
        priorities = ["urgent" if u < urgent_ratio else "normal" for u in prio_draws]
        if urgent_ratio > 0.0 and len(priorities) >= 2 and "urgent" not in priorities:
            priorities[seed % len(priorities)] = "urgent"
        for (off, prof, tag), prio in zip(raw_items, priorities):
            staged.append((off, order_counter, prof, prio, 1, tag))
            order_counter += 1

    elif scen == "M4":
        # 100% offline tool-wait & compute complementarity: SAB + SWE + tau + short BFCL
        m4_pools: list[tuple[float, list[dict[str, Any]], str]] = [
            (0.25, sab_wait, "M4:sab_wait"),
            (0.25, swe_solvable, "M4:swe_wait_compute"),
            (0.25, tau_all, "M4:tau_interactive"),
            (0.25, bfcl_short_med, "M4:bfcl_short"),
        ]
        prio_draws = []
        raw_items = []
        for off in offsets:
            prof, tag = _choose_weighted_pool(bg_rng, m4_pools)
            prio_draws.append(bg_rng.random())
            raw_items.append((off, prof, tag))
        priorities = ["urgent" if u < urgent_ratio else "normal" for u in prio_draws]
        if urgent_ratio > 0.0 and len(priorities) >= 2 and "urgent" not in priorities:
            priorities[seed % len(priorities)] = "urgent"
        for (off, prof, tag), prio in zip(raw_items, priorities):
            staged.append((off, order_counter, prof, prio, 1, tag))
            order_counter += 1

    elif scen == "M5":
        # High-frequency short calls: BFCL single/short multi-turn dominant + small SWE background
        m5_pools: list[tuple[float, list[dict[str, Any]], str]] = [
            (0.60, bfcl_single, "M5:bfcl_single"),
            (0.25, bfcl_multi_med, "M5:bfcl_multi_short"),
            (0.15, swe_solvable, "M5:swe_bg"),
        ]
        prio_draws = []
        raw_items = []
        for off in offsets:
            prof, tag = _choose_weighted_pool(bg_rng, m5_pools)
            prio_draws.append(bg_rng.random())
            raw_items.append((off, prof, tag))
        priorities = ["urgent" if u < urgent_ratio else "normal" for u in prio_draws]
        if urgent_ratio > 0.0 and len(priorities) >= 2 and "urgent" not in priorities:
            priorities[seed % len(priorities)] = "urgent"
        for (off, prof, tag), prio in zip(raw_items, priorities):
            staged.append((off, order_counter, prof, prio, 1, tag))
            order_counter += 1

    rows = _finalize_rows(staged)
    if out_csv is not None:
        write_arrivals_csv(out_csv, rows)
    return rows
