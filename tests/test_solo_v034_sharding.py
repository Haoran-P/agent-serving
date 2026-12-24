from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from bench.contracts import SOLO_PROFILES_PATH
from scripts.run_nscc_full_solo import (
    build_full_roster,
    finalize_outputs,
    load_merged_raw_runs,
    select_roster_slice,
    wait_at_barrier,
)


class TestSoloV034Sharding(unittest.TestCase):
    def test_6family_roster_and_6gpu_partition_bijection(self) -> None:
        roster, _ = build_full_roster(SOLO_PROFILES_PATH)
        self.assertEqual(len(roster), 450)
        pool_385 = [it for it in roster if it["in_385_pool"]]
        shared_65 = [it for it in roster if not it["in_385_pool"]]
        self.assertEqual(len(pool_385), 385)
        self.assertEqual(len(shared_65), 65)

        worker_specs = [
            "swe:0/1,tac_isolated:0/1",     # nscc  GPU 0 -> 16 + 88 = 104
            "sab:0/1",                      # nscc2 GPU 0 -> 41
            "bfcl:0/2",                     # nscc3 GPU 0 -> 54
            "bfcl:1/2",                     # nscc3 GPU 1 -> 54
            "hotpotqa:0/2,tau:0/2",         # nscc3 GPU 2 -> 54 + 12 = 66
            "hotpotqa:1/2,tau:1/2",         # nscc3 GPU 3 -> 54 + 12 = 66
            "tac_shared:0/1",               # Phase B nscc3 GPU 0 -> 65
        ]
        expected_sizes = [104, 41, 54, 54, 66, 66, 65]

        seen: set[tuple[str, str]] = set()
        for spec, exp_len in zip(worker_specs, expected_sizes):
            part = select_roster_slice(roster, spec)
            self.assertEqual(len(part), exp_len, f"Slice {spec} length mismatch")
            keys = {(it["benchmark"], it["case_id"]) for it in part}
            self.assertEqual(len(keys), exp_len)
            self.assertTrue(seen.isdisjoint(keys), f"Overlap detected in slice {spec}")
            seen |= keys

        all_keys = {(it["benchmark"], it["case_id"]) for it in roster}
        self.assertEqual(seen, all_keys)

    def test_barrier_and_merged_raw_runs_without_clobbering_repo(self) -> None:
        roster, origin_by_key = build_full_roster(SOLO_PROFILES_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            bdir = base / "barrier"
            w = wait_at_barrier(bdir, "step1", "w0", 1, timeout_s=2.0)
            self.assertEqual(w, 0.0)

            r1 = base / "s1/raw_runs"
            r2 = base / "s2/raw_runs"
            r1.mkdir(parents=True)
            r2.mkdir(parents=True)

            sample_base = {
                "utc": "2026-12-04T00:00:00+00:00",
                "seq_id": 1,
                "run_task_id": "seq_00001",
                "batch_name": "batch2_bfcl",
                "benchmark": "bfcl",
                "case_id": "multi_turn_base_108",
                "in_277_pool": True,
                "in_385_pool": True,
                "online_status": "completed",
                "grade_status": "graded",
                "score": 1.0,
                "passed": True,
                "solo_agent_s": 10.5,
                "wall_online_s": 10.6,
                "solo_e2e_s": 11.0,
                "prepare_s": 0.1,
                "grade_s": 0.1,
                "llm_calls": 12,
                "total_requests_all_roles": 12,
                "tool_calls": 10,
                "first_turn_prompt_tokens": 1000,
                "max_prompt_tokens": 5265,
                "max_prompt_jump_tokens": 1000,
                "total_input_tokens": 30000,
                "total_output_tokens": 1200,
                "tool_wait_s": 0.05,
                "tool_wait_ratio": 0.005,
                "peak_kv_cache_pct": 1.14,
                "solo_preemptions": 0,
                "trace_audit": {"audit_passed": True, "median_ttft_ms": 42.0, "median_itl_ms": 11.5},
                "online_metadata": {},
                "prepare_mode": "local",
                "error": None,
            }
            (r1 / "bfcl__multi_turn_base_108__pass1.json").write_text(json.dumps({**sample_base, "pass_idx": 1}))
            (r2 / "bfcl__multi_turn_base_108__pass2.json").write_text(json.dumps({**sample_base, "pass_idx": 2, "solo_agent_s": 10.7}))

            raw_by_key, done_keys, _ = load_merged_raw_runs([r1, r2])
            self.assertEqual(len(done_keys), 2)
            self.assertEqual(len(raw_by_key[("bfcl", "multi_turn_base_108")]), 2)

            out_dir = base / "merged_out"
            cold_dir = base / "cold_out"
            summary = finalize_outputs(
                out_dir,
                cold_dir,
                roster,
                origin_by_key,
                raw_by_key,
                SOLO_PROFILES_PATH,
                write_repo_profiles=False,
            )
            self.assertEqual(summary["unique_tasks_calibrated"], 1)
            self.assertTrue((out_dir / "solo_profiles_6family_nscc_native.json").is_file())
            self.assertTrue((out_dir / "solo_profiles_5family_nscc_native.json").is_file())


if __name__ == "__main__":
    unittest.main()
