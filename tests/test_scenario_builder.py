"""Checklist #3: Scenario arrival schedule builder (`scenario_builder`) and M1/M3 paired invariance."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from bench.contracts import ACTIVE_OFFLINE_FAMILIES, VALID_PRIORITIES
from bench.harness.scenario_builder import (
    COMMON_BATCH_SPECS,
    M1_BATCH_SPECS,
    M3_BATCH_SPECS,
    M6_BATCH_SPECS,
    SMOKE4_SPECS,
    SUPPORTED_SCENARIOS,
    build_scenario_arrivals,
    read_arrivals_csv,
    write_arrivals_csv,
)


def _is_probe_row(scenario_tag: str) -> bool:
    return any(scenario_tag.endswith(f":{u}") for u in ("U1", "U2", "U3", "U4", "U5"))


class TestScenarioBuilderAndPairedInvariance(unittest.TestCase):
    """Tests SMOKE4 and M1-M5 validity, CSV round-tripping, determinism, and M1/M3 paired invariance."""

    def test_smoke4_and_m1_to_m5_schedule_validity_and_csv_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for scen in SUPPORTED_SCENARIOS:
                out_csv = tmp_dir / f"{scen.lower()}_arrivals.csv"
                rows = build_scenario_arrivals(
                    scen,
                    out_csv=out_csv,
                    seed=2026,
                    duration_s=180.0,
                    urgent_ratio=0.20,
                    batch_mode="urgent",
                )
                self.assertGreater(len(rows), 0, f"{scen} generated empty arrivals")
                self.assertTrue(out_csv.is_file())

                # Deterministic replay with identical seed
                rows_repeat = build_scenario_arrivals(
                    scen,
                    seed=2026,
                    duration_s=180.0,
                    urgent_ratio=0.20,
                    batch_mode="urgent",
                )
                self.assertEqual(rows, rows_repeat, f"{scen} is non-deterministic for identical seed")

                # CSV read_arrivals_csv round-trip
                loaded = read_arrivals_csv(out_csv)
                self.assertEqual(len(loaded), len(rows))

                prev_offset = -1.0
                for idx, (orig, parsed) in enumerate(zip(rows, loaded), start=1):
                    orig.validate()
                    parsed.validate()
                    self.assertEqual(orig.seq_id, idx)
                    self.assertEqual(orig.run_task_id, f"seq_{idx:04d}")
                    self.assertEqual(parsed.seq_id, idx)
                    self.assertEqual(parsed.run_task_id, f"seq_{idx:04d}")
                    self.assertGreaterEqual(orig.offset_s, prev_offset)
                    prev_offset = orig.offset_s
                    self.assertIn(orig.benchmark, ACTIVE_OFFLINE_FAMILIES)
                    self.assertIn(orig.priority, VALID_PRIORITIES)
                    self.assertGreater(orig.solo_agent_s, 0.0)
                    self.assertAlmostEqual(orig.offset_s, parsed.offset_s, places=6)
                    self.assertEqual((orig.benchmark, orig.case_id, orig.priority), (parsed.benchmark, parsed.case_id, parsed.priority))

                if scen == "SMOKE4":
                    self.assertEqual(len(rows), 4)
                    expected_fams = [spec[1] for spec in SMOKE4_SPECS]
                    self.assertEqual([r.benchmark for r in rows], expected_fams)
                    self.assertEqual([r.priority for r in rows], ["normal", "normal", "urgent", "urgent"])
                else:
                    # Every M1-M5 scenario with urgent_ratio > 0 / batch_mode='urgent' must include both priorities
                    priorities = {r.priority for r in rows}
                    self.assertEqual(priorities, {"urgent", "normal"}, f"{scen} missing dual priorities: {priorities}")

    def test_m1_and_m3_strict_paired_background_and_probe_batch_invariance(self) -> None:
        for scen in ("M1", "M3", "M6"):
            batch_specs = M1_BATCH_SPECS if scen == "M1" else (M3_BATCH_SPECS if scen == "M3" else M6_BATCH_SPECS)
            n_probes = len(batch_specs)
            for seed, duration_s in ((42, 420.0), (7, 120.0), (999, 20.0)):
                rows_none = build_scenario_arrivals(
                    scen, seed=seed, duration_s=duration_s, urgent_ratio=0.20, batch_mode="none"
                )
                rows_normal = build_scenario_arrivals(
                    scen, seed=seed, duration_s=duration_s, urgent_ratio=0.20, batch_mode="normal"
                )
                rows_urgent = build_scenario_arrivals(
                    scen, seed=seed, duration_s=duration_s, urgent_ratio=0.20, batch_mode="urgent"
                )

                # 1. batch_mode='none' has zero probe tasks; 'normal' and 'urgent' each add exactly n_probes
                self.assertEqual(sum(1 for r in rows_none if _is_probe_row(r.scenario_tag)), 0)
                self.assertEqual(len(rows_normal), len(rows_none) + n_probes)
                self.assertEqual(len(rows_urgent), len(rows_none) + n_probes)

                # 2. Background streams across 'none', 'normal', and 'urgent' must match identically!
                def _bg_signature(rows_list: list) -> list[tuple]:
                    return [
                        (
                            r.offset_s,
                            r.benchmark,
                            r.case_id,
                            r.priority,
                            r.is_scored,
                            r.solo_agent_s,
                            r.scenario_tag,
                        )
                        for r in rows_list
                        if not _is_probe_row(r.scenario_tag)
                    ]

                bg_none = _bg_signature(rows_none)
                bg_normal = _bg_signature(rows_normal)
                bg_urgent = _bg_signature(rows_urgent)
                self.assertEqual(
                    bg_none,
                    bg_normal,
                    f"{scen} (seed={seed}) background stream changed between batch_mode='none' and 'normal'",
                )
                self.assertEqual(
                    bg_none,
                    bg_urgent,
                    f"{scen} (seed={seed}) background stream changed between batch_mode='none' and 'urgent'",
                )
                # Both M1 and M3 have orthogonal urgent background tasks inside the scored window, and normal unscored warmup/guard/shock
                self.assertTrue(any(item[3] == "urgent" and item[4] == 1 for item in bg_none))
                self.assertTrue(all(item[3] == "normal" for item in bg_none if item[4] == 0))
                self.assertNotIn("qa-escalate-emergency", {item[2] for item in bg_none})
                if scen == "M1":
                    self.assertEqual(sum(1 for item in bg_none if item[6] == "M1:prefill_shock"), 4)

                # 3. Comparing 'normal' vs 'urgent' row-by-row: identical seq_id, run_task_id, offset_s,
                #    benchmark, case_id, solo_agent_s, scenario_tag; probes differ ONLY in priority!
                probes_normal = []
                probes_urgent = []
                for rn, ru in zip(rows_normal, rows_urgent):
                    self.assertEqual(rn.seq_id, ru.seq_id)
                    self.assertEqual(rn.run_task_id, ru.run_task_id)
                    self.assertEqual(rn.offset_s, ru.offset_s)
                    self.assertEqual(rn.benchmark, ru.benchmark)
                    self.assertEqual(rn.case_id, ru.case_id)
                    self.assertEqual(rn.is_scored, ru.is_scored)
                    self.assertEqual(rn.solo_agent_s, ru.solo_agent_s)
                    self.assertEqual(rn.scenario_tag, ru.scenario_tag)

                    if _is_probe_row(rn.scenario_tag):
                        self.assertEqual(rn.priority, "normal")
                        self.assertEqual(ru.priority, "urgent")
                        self.assertEqual(rn.is_scored, 1)
                        probes_normal.append(rn)
                        probes_urgent.append(ru)
                    else:
                        self.assertEqual(rn.priority, ru.priority)

                self.assertEqual(len(probes_normal), n_probes)
                self.assertEqual(len(probes_urgent), n_probes)
                if scen in ("M1", "M6"):
                    w_frac, g_frac = 60.0 / 360.0, 60.0 / 360.0
                else:
                    w_frac, g_frac = 120.0 / 420.0, 60.0 / 420.0
                t_star = round(
                    (round(duration_s * w_frac, 4) + round(duration_s - round(duration_s * g_frac, 4), 4)) / 2.0,
                    4,
                )
                expected_tags = [f"{scen}:{u[0]}" for u in batch_specs]
                self.assertEqual([p.scenario_tag for p in probes_urgent], expected_tags)
                for p in probes_urgent:
                    self.assertGreaterEqual(p.offset_s, t_star)
                    self.assertLessEqual(p.offset_s, t_star + 5.0)

        # Verify default 360s M1 structure (60s warmup + 240s scored + 60s guard, 4 shock tasks before t*=180s, zero SWE)
        m1_std = build_scenario_arrivals("M1", seed=42, rate_per_min=12.0, urgent_ratio=0.20, batch_mode="urgent")
        m1_warm = [r for r in m1_std if r.offset_s < 60.0]
        m1_scored_win = [r for r in m1_std if 60.0 <= r.offset_s < 300.0]
        m1_guard = [r for r in m1_std if r.offset_s >= 300.0]
        self.assertTrue(all(r.is_scored == 0 and r.priority == "normal" for r in m1_warm))
        self.assertTrue(all(r.is_scored == 0 and r.priority == "normal" for r in m1_guard))
        self.assertEqual(sum(1 for r in m1_scored_win if r.scenario_tag == "M1:prefill_shock" and r.is_scored == 0), 4)
        self.assertEqual({r.benchmark for r in m1_std}, {"sab", "tac", "bfcl", "tau"})
        self.assertNotIn("swe", {r.benchmark for r in m1_std})
        m1_scored_bg = [r for r in m1_scored_win if r.is_scored == 1 and not _is_probe_row(r.scenario_tag)]
        for tier_prefix in ("M1:heavy_", "M1:med_", "M1:agile_"):
            tier_u = [r for r in m1_scored_bg if r.scenario_tag.startswith(tier_prefix) and r.priority == "urgent"]
            self.assertGreaterEqual(len(tier_u), 1, f"Missing orthogonal urgent task in {tier_prefix}")

        # Verify default 420s 3-stage M3 schedule structure and stratified orthogonal Urgent across all 3 tiers
        m3_std = build_scenario_arrivals("M3", seed=42, rate_per_min=12.0, urgent_ratio=0.20, batch_mode="urgent")
        warmup_rows = [r for r in m3_std if r.offset_s < 120.0]
        scored_rows = [r for r in m3_std if 120.0 <= r.offset_s < 360.0]
        guard_rows = [r for r in m3_std if r.offset_s >= 360.0]
        self.assertGreater(len(warmup_rows), 5)
        self.assertGreater(len(scored_rows), 20)
        self.assertGreater(len(guard_rows), 2)
        self.assertTrue(all(r.is_scored == 0 and r.priority == "normal" for r in warmup_rows))
        self.assertTrue(all(r.is_scored == 1 for r in scored_rows))
        self.assertTrue(all(r.is_scored == 0 and r.priority == "normal" for r in guard_rows))
        self.assertEqual({r.benchmark for r in m3_std}, {"swe", "tac", "bfcl", "tau"})
        scored_bg = [r for r in scored_rows if not _is_probe_row(r.scenario_tag)]
        for tier_prefix in ("M3:heavy_", "M3:med_", "M3:agile_"):
            tier_urgent = [r for r in scored_bg if r.scenario_tag.startswith(tier_prefix) and r.priority == "urgent"]
            self.assertGreaterEqual(len(tier_urgent), 1, f"Missing orthogonal urgent task in {tier_prefix}")

        # Verify default 360s M6 structure (60s warmup + 240s scored + 60s guard, HotPotQA non-replacement, coupled monotonicity)
        m6_std = build_scenario_arrivals("M6", seed=42, rate_per_min=12.0, urgent_ratio=0.20, batch_mode="urgent")
        m6_warm = [r for r in m6_std if r.offset_s < 60.0]
        m6_scored_win = [r for r in m6_std if 60.0 <= r.offset_s < 300.0]
        m6_guard = [r for r in m6_std if r.offset_s >= 300.0]
        self.assertTrue(all(r.is_scored == 0 and r.priority == "normal" for r in m6_warm))
        self.assertTrue(all(r.is_scored == 0 and r.priority == "normal" for r in m6_guard))
        self.assertEqual(sum(1 for r in m6_scored_win if r.scenario_tag == "M6:lats_branch_shock" and r.is_scored == 0), 4)
        self.assertEqual({r.benchmark for r in m6_std}, {"hotpotqa", "bfcl", "swe"})

        # Non-replacement _NoReplacementDeck guarantee for HotPotQA (<= 61 draws must have 0 duplicates)
        hp_ids = [r.case_id for r in m6_std if r.benchmark == "hotpotqa"]
        self.assertGreater(len(hp_ids), 15)
        if len(hp_ids) <= 61:
            self.assertEqual(len(hp_ids), len(set(hp_ids)), f"Duplicate HotPotQA case_ids found: {len(hp_ids)} vs {len(set(hp_ids))}")

        # Coupled Poisson rate monotonicity for M6
        m6_r6 = build_scenario_arrivals("M6", seed=42, rate_per_min=6.0, batch_mode="none")
        m6_r12 = build_scenario_arrivals("M6", seed=42, rate_per_min=12.0, batch_mode="none")
        m6_r18 = build_scenario_arrivals("M6", seed=42, rate_per_min=18.0, batch_mode="none")
        self.assertLessEqual(len(m6_r6), len(m6_r12))
        self.assertLessEqual(len(m6_r12), len(m6_r18))

    def test_invalid_inputs_and_cli_build_arrivals(self) -> None:
        with self.assertRaises(ValueError):
            build_scenario_arrivals("UNKNOWN_SCENARIO")
        with self.assertRaises(ValueError):
            build_scenario_arrivals("M3", batch_mode="invalid_mode")
        with self.assertRaises(ValueError):
            build_scenario_arrivals("M2", duration_s=0.0)
        with self.assertRaises(ValueError):
            build_scenario_arrivals("M2", urgent_ratio=1.5)
        with self.assertRaises(ValueError):
            build_scenario_arrivals("M2", rate_per_min=-3.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rows = build_scenario_arrivals("SMOKE4")
            dup_rows = [rows[0], rows[0]]
            with self.assertRaises(ValueError):
                write_arrivals_csv(tmp_dir / "dup.csv", dup_rows)
            with self.assertRaises(ValueError):
                write_arrivals_csv(tmp_dir / "empty.csv", [])

            cli_csv = tmp_dir / "cli_m3.csv"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "bench.harness.cli",
                    "build-arrivals",
                    "--scenario",
                    "M3",
                    "--batch-mode",
                    "urgent",
                    "--duration-s",
                    "60",
                    "--seed",
                    "11",
                    "--out-csv",
                    str(cli_csv),
                ],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                check=True,
            )
            cli_out = json.loads(proc.stdout)
            self.assertEqual(cli_out["scenario"], "M3")
            self.assertGreaterEqual(cli_out["urgent_rows"], 6)
            self.assertGreater(cli_out["scored_rows"], 5)
            self.assertTrue(cli_csv.is_file())


if __name__ == "__main__":
    unittest.main()
