from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from bench.contracts import ArrivalRow, DEFAULT_MODEL_ID, DEFAULT_MODEL_PATH
from bench.harness.scenario_builder import write_arrivals_csv
from bench.replay.storage_layout import (
    RESERVED_EXP_SUBDIRS,
    RESERVED_REPLAYS_TOP_DIRS,
    VALID_AUX_BUCKETS,
    VALID_CATEGORIES,
    VALID_ENGINES,
    WORKSPACES_LEGACY_CUTOFF_UTC,
    audit_export_dir,
    audit_replays_tree,
    build_arrivals_dir,
    build_aux_dir,
    build_engine_root,
    build_experiment_root,
    build_run_export_dir,
    generate_replays_index,
    init_replay_experiment,
    normalize_engine_slug,
    resolve_model_slug,
    validate_slug,
)
from scripts.run_multi_engine_scenario_replay import (
    build_replay_cli_parser,
    main as replay_cli_main,
    resolve_cli_export_and_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STORAGE_LAYOUT_SCRIPT = REPO_ROOT / "bench" / "replay" / "storage_layout.py"


class TestModelAndSlugValidation(unittest.TestCase):
    def test_resolve_model_slug_all_7_checkpoints_and_paths(self) -> None:
        self.assertEqual(resolve_model_slug("Qwen3.6-35B-A3B"), "qwen3.6")
        self.assertEqual(resolve_model_slug("qwen36"), "qwen3.6")
        self.assertEqual(resolve_model_slug("Qwen4-35B-A3B"), "qwen4")
        self.assertEqual(resolve_model_slug("DeepSeek-V4.1-Flash-1017"), "dsv41")
        self.assertEqual(resolve_model_slug("DeepSeek-V4-Flash-0731"), "dsv4")
        self.assertEqual(resolve_model_slug("GLM-5.3-Flash"), "glm53")
        self.assertEqual(resolve_model_slug("MiniMax-M3.1-Flash"), "minimax3.1")

        # Qwen3.8 must resolve to qwen3.8 even when HF model_type/arch_family is qwen4_exp!
        self.assertEqual(resolve_model_slug("Qwen3.8-Flash-Next", arch_family="qwen4_exp"), "qwen3.8")
        self.assertEqual(resolve_model_slug(model_id="Qwen3.8-Flash-Next", arch_family="qwen4_exp"), "qwen3.8")
        self.assertEqual(resolve_model_slug(arch_family="qwen4_exp"), "qwen3.8")

        # Full checkpoint path inputs & case insensitivity
        self.assertEqual(
            resolve_model_slug("/tmp/h100_model_stage/DeepSeek-V4.1-Flash-1017"),
            "dsv41",
        )
        self.assertEqual(
            resolve_model_slug(model_path="/XYAIFS00/HDD_POOL/models/DeepSeek-V4-Flash-0731"),
            "dsv4",
        )
        self.assertEqual(resolve_model_slug("QWEN4-35B-A3B"), "qwen4")
        self.assertEqual(resolve_model_slug("dsv4.1"), "dsv41")

        # Invalid / empty inputs
        for bad in ("", "   ", "qwen3,6", "模型", "../escape", "a/b/unknown_xyz"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    resolve_model_slug(bad)
        with self.assertRaises(ValueError):
            resolve_model_slug()

    def test_validate_slug_and_normalize_engine(self) -> None:
        # Valid slugs across kinds
        self.assertEqual(validate_slug("qwen3.6", kind="model"), "qwen3.6")
        self.assertEqual(validate_slug("baseline", kind="category"), "baseline")
        self.assertEqual(validate_slug("m0_m6", kind="experiment"), "m0_m6")
        self.assertEqual(validate_slug("m1_pure_v3", kind="experiment"), "m1_pure_v3")
        self.assertEqual(validate_slug("vllm", kind="engine"), "vllm")
        self.assertEqual(validate_slug("M0", kind="scenario"), "M0")
        self.assertEqual(validate_slug("archived", kind="aux_bucket"), "archived")
        self.assertEqual(validate_slug("m0-live-vllm-m0_t01", kind="run_id"), "m0-live-vllm-m0_t01")

        # Reconciled constants
        self.assertEqual(VALID_CATEGORIES, ("baseline", "stress", "ablations", "policies"))
        self.assertEqual(VALID_ENGINES, ("vllm", "sglang", "lmdeploy", "trtllm"))
        self.assertEqual(VALID_AUX_BUCKETS, ("warmup", "calib", "failed", "jit_contaminated", "archived"))
        self.assertEqual(RESERVED_REPLAYS_TOP_DIRS, frozenset({"analysis", "_archive"}))
        self.assertEqual(
            RESERVED_EXP_SUBDIRS,
            frozenset({"arrivals", "reports", "scripts", "monitors", "logs", "_aux"}),
        )

        # Rejections
        bad_cases = [
            ("M3压测", "experiment"),
            ("废弃数据备份", "model"),
            ("sglang参数调整版", "experiment"),
            ("qwen3,6_sglang", "model"),
            ("qwen3.6_sglang_m0_m6", "model"),
            ("analysis", "model"),
            ("_archive", "model"),
            ("my exp", "experiment"),
            ("others", "experiment"),
            ("misc", "experiment"),
            ("../escape", "experiment"),
            ("a/b", "experiment"),
            ("M3_Stress", "experiment"),
            ("random", "category"),
            ("v034", "engine"),
            ("vllm035", "engine"),
            ("junk", "aux_bucket"),
            ("m0", "scenario"),
        ]
        for val, kind in bad_cases:
            with self.subTest(val=val, kind=kind):
                with self.assertRaises(ValueError):
                    validate_slug(val, kind=kind)

        # normalize_engine_slug strict vs non-strict
        self.assertEqual(normalize_engine_slug("vllm", strict=True), "vllm")
        with self.assertRaises(ValueError):
            normalize_engine_slug("v034", strict=True)
        self.assertEqual(normalize_engine_slug("v034", strict=False), "vllm")
        self.assertEqual(normalize_engine_slug("vllm-qwen4", strict=False), "vllm")
        self.assertEqual(normalize_engine_slug("v035", strict=False), "vllm")


class TestPathBuilders(unittest.TestCase):
    def test_builders_flat_and_by_scenario(self) -> None:
        root = Path("/tmp/test_replays_root")
        self.assertEqual(
            build_experiment_root("Qwen3.6-35B-A3B", "stress", "m3_stress", replays_root=root),
            root / "qwen3.6" / "stress" / "m3_stress",
        )
        self.assertEqual(
            build_arrivals_dir("qwen3.6", "stress", "m3_stress", replays_root=root),
            root / "qwen3.6" / "stress" / "m3_stress" / "arrivals",
        )
        self.assertEqual(
            build_arrivals_dir("qwen4", "baseline", "m0_m6", scenario_subdir="M2", replays_root=root),
            root / "qwen4" / "baseline" / "m0_m6" / "arrivals" / "M2",
        )
        self.assertEqual(
            build_engine_root("qwen3.6", "baseline", "m0_m6", "trtllm", scenario_subdir="M0", replays_root=root),
            root / "qwen3.6" / "baseline" / "m0_m6" / "trtllm" / "M0",
        )
        self.assertEqual(
            build_run_export_dir("qwen3.6", "stress", "m3_stress", "vllm", "m3x_t01", replays_root=root),
            root / "qwen3.6" / "stress" / "m3_stress" / "vllm" / "runs" / "m3x_t01",
        )
        self.assertEqual(
            build_run_export_dir(
                "qwen4", "baseline", "m0_m6", "sglang", "m0_t01", scenario_subdir="M0", replays_root=root
            ),
            root / "qwen4" / "baseline" / "m0_m6" / "sglang" / "M0" / "runs" / "m0_t01",
        )
        self.assertEqual(
            build_run_export_dir(
                "dsv41", "stress", "m3_pilot", "vllm", "D3_WARMUP128", aux_bucket="warmup", replays_root=root
            ),
            root / "dsv41" / "stress" / "m3_pilot" / "vllm" / "_aux" / "warmup" / "D3_WARMUP128",
        )
        self.assertEqual(
            build_run_export_dir(
                "qwen3.6", "stress", "m3_stress", "sglang", "v2_2wave__t01", aux_bucket="archived", replays_root=root
            ),
            root / "qwen3.6" / "stress" / "m3_stress" / "sglang" / "_aux" / "archived" / "v2_2wave__t01",
        )
        self.assertEqual(
            build_aux_dir(
                "qwen3.6",
                "baseline",
                "m0_m6",
                "sglang",
                "failed",
                scenario_subdir="M2",
                run_id="bad_run",
                replays_root=root,
            ),
            root / "qwen3.6" / "baseline" / "m0_m6" / "sglang" / "M2" / "_aux" / "failed" / "bad_run",
        )


class TestAuditExportDir(unittest.TestCase):
    def test_all_audit_export_dir_classifications(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cold = Path(td) / "agent_serving"
            replays = cold / "replays"

            # Outside managed root -> zero warnings
            for ext in (Path("/tmp/some_run"), Path("/dev/shm/r_test"), Path(td) / "other_tmp" / "run1"):
                a = audit_export_dir(ext, cold_root=cold)
                self.assertEqual(a.status, "outside_managed_root")
                self.assertFalse(a.is_canonical)
                self.assertEqual(a.warnings, ())

            # Workspaces & legacy campaigns
            a_ws = audit_export_dir(cold / "workspaces" / "alice" / "results" / "r1", cold_root=cold)
            self.assertEqual(a_ws.status, "warn_workspace_export")
            self.assertTrue(len(a_ws.warnings) > 0)

            a_camp = audit_export_dir(cold / "campaigns" / "c1" / "r1", cold_root=cold)
            self.assertEqual(a_camp.status, "warn_legacy_campaigns")
            self.assertTrue(len(a_camp.warnings) > 0)

            # Reserved top dirs under replays/
            for bad_top in ("_archive/old/r1", "analysis/r1"):
                a_res = audit_export_dir(replays / bad_top, cold_root=cold)
                self.assertEqual(a_res.status, "warn_non_canonical_replays")

            # Valid flat canonical
            a_flat = audit_export_dir(replays / "qwen3.6/stress/m3_stress/vllm/runs/m3x_t01", cold_root=cold)
            self.assertEqual(a_flat.status, "canonical")
            self.assertTrue(a_flat.is_canonical)
            self.assertEqual(a_flat.warnings, ())
            self.assertEqual(a_flat.parsed["model"], "qwen3.6")
            self.assertEqual(a_flat.parsed["category"], "stress")
            self.assertEqual(a_flat.parsed["experiment"], "m3_stress")
            self.assertEqual(a_flat.parsed["engine"], "vllm")
            self.assertEqual(a_flat.parsed["container"], "runs")
            self.assertEqual(a_flat.parsed["run_id"], "m3x_t01")

            # Valid by_scenario canonical
            a_sc = audit_export_dir(replays / "qwen4/baseline/m0_m6/sglang/M0/runs/m0_t01", cold_root=cold)
            self.assertEqual(a_sc.status, "canonical")
            self.assertEqual(a_sc.parsed["scenario_subdir"], "M0")

            # Valid _aux canonical (flat & by_scenario, incl. archived)
            a_aux1 = audit_export_dir(replays / "dsv41/stress/m3_pilot/vllm/_aux/warmup/D3_WARMUP128", cold_root=cold)
            self.assertEqual(a_aux1.status, "canonical")
            self.assertEqual(a_aux1.parsed["aux_bucket"], "warmup")

            a_aux2 = audit_export_dir(replays / "qwen3.6/baseline/m0_m6/sglang/M2/_aux/archived/old_t01", cold_root=cold)
            self.assertEqual(a_aux2.status, "canonical")
            self.assertEqual(a_aux2.parsed["scenario_subdir"], "M2")
            self.assertEqual(a_aux2.parsed["aux_bucket"], "archived")

            # Invalid non-canonical in replays/
            invalid_rel_paths = [
                "qwen3.6_sglang_m0_m6/M0/runs/r1",
                "qwen3.6/stress/M3压测/vllm/runs/r1",
                "qwen3.6/stress/others/vllm/runs/r1",
                "qwen3.6/stress/m3_stress/v034/runs/r1",
                "qwen3,6/stress/m3_stress/vllm/runs/r1",
                "qwen3.6/stress/m3_stress/vllm/_aux/bogus/r1",
            ]
            for rel in invalid_rel_paths:
                with self.subTest(rel=rel):
                    a_bad = audit_export_dir(replays / rel, cold_root=cold)
                    self.assertEqual(a_bad.status, "warn_non_canonical_replays")
                    self.assertFalse(a_bad.is_canonical)
                    self.assertTrue(len(a_bad.warnings) > 0)


class TestInitReplayAndIndexer(unittest.TestCase):
    def test_init_flat_by_scenario_and_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            replays = Path(td) / "replays"
            res1 = init_replay_experiment(
                "Qwen3.6-35B-A3B",
                "stress",
                "m3_stress",
                engines=("vllm", "sglang"),
                owner="alice",
                description="M3 KV saturation",
                replays_root=replays,
            )
            exp = Path(res1["experiment_root"])
            self.assertEqual(exp, replays / "qwen3.6" / "stress" / "m3_stress")
            self.assertTrue((exp / "manifest.json").is_file())
            self.assertTrue((exp / "README.md").is_file())
            for b in VALID_AUX_BUCKETS:
                self.assertTrue((exp / "vllm" / "_aux" / b).is_dir())
                self.assertTrue((exp / "sglang" / "_aux" / b).is_dir())

            # Idempotent extend adding trtllm preserves existing owner/description/created_utc
            orig_created = res1["manifest"]["created_utc"]
            res2 = init_replay_experiment(
                "qwen3.6",
                "stress",
                "m3_stress",
                engines=("trtllm",),
                replays_root=replays,
            )
            self.assertEqual(res2["manifest"]["engines"], ["vllm", "sglang", "trtllm"])
            self.assertEqual(res2["manifest"]["owner"], "alice")
            self.assertEqual(res2["manifest"]["description"], "M3 KV saturation")
            self.assertEqual(res2["manifest"]["created_utc"], orig_created)
            self.assertTrue((exp / "trtllm" / "runs").is_dir())

            # by_scenario mode
            res_sc = init_replay_experiment(
                "qwen4",
                "baseline",
                "m0_m6",
                engines=("vllm",),
                scenarios=("M0", "M1"),
                owner="bob",
                replays_root=replays,
            )
            exp_sc = Path(res_sc["experiment_root"])
            self.assertEqual(res_sc["manifest"]["layout_mode"], "by_scenario")
            self.assertTrue((exp_sc / "arrivals" / "M0").is_dir())
            self.assertTrue((exp_sc / "vllm" / "M1" / "runs").is_dir())
            self.assertTrue((exp_sc / "vllm" / "M1" / "_aux" / "archived").is_dir())

    def test_indexer_ignores_regular_json_files_in_runs_and_computes_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            replays = Path(td) / "replays"
            init_replay_experiment("qwen3.6", "stress", "m3_stress", engines=("vllm",), replays_root=replays)
            init_replay_experiment("qwen4", "baseline", "m0_m6", engines=("sglang",), scenarios=("M0",), replays_root=replays)

            # Populate flat runs + regular JSON metadata files in runs/ (BLOCKER-3!)
            v_runs = replays / "qwen3.6/stress/m3_stress/vllm/runs"
            (v_runs / "live_batch_progress.json").write_text('{"done": 2}\n', encoding="utf-8")
            (v_runs / "monitor_window.json").write_text('{"start": 0}\n', encoding="utf-8")
            (v_runs / "r_pass").mkdir()
            (v_runs / "r_pass/multi-engine-replay-summary.json").write_text(
                json.dumps(
                    {
                        "audit_passed": True,
                        "worker_replay_audit": {
                            "output_token_drift_mismatches": 0,
                            "replay_moe_fallback_rows": 0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            # Real summaries store output_token_drift_mismatches as [] (empty list = 0 drift)
            (v_runs / "r_pass_list").mkdir()
            (v_runs / "r_pass_list/multi-engine-replay-summary.json").write_text(
                json.dumps(
                    {
                        "audit_passed": True,
                        "worker_replay_audit": {
                            "output_token_drift_mismatches": [],
                            "replay_moe_fallback_rows": 0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            # Non-empty list must NOT count as zero drift
            (v_runs / "r_fail_list").mkdir()
            (v_runs / "r_fail_list/multi-engine-replay-summary.json").write_text(
                json.dumps(
                    {
                        "audit_passed": False,
                        "worker_replay_audit": {
                            "output_token_drift_mismatches": ["req1"],
                            "replay_moe_fallback_rows": 0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            # Boolean False must NOT count as integer 0 drift
            (v_runs / "r_fail_bool").mkdir()
            (v_runs / "r_fail_bool/multi-engine-replay-summary.json").write_text(
                json.dumps(
                    {
                        "audit_passed": False,
                        "worker_replay_audit": {
                            "output_token_drift_mismatches": False,
                            "replay_moe_fallback_rows": False,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (v_runs / "r_fail").mkdir()
            (v_runs / "r_fail/multi-engine-replay-summary.json").write_text(
                json.dumps({"audit_passed": False, "worker_replay_audit": {"output_token_drift_mismatches": 2}}),
                encoding="utf-8",
            )
            # Nested 1-level reports subdirs (e.g. reports/vllm/unified_metrics_M3X.csv & reports/sglang/report.md)
            (replays / "qwen3.6/stress/m3_stress/reports/vllm").mkdir(parents=True)
            (replays / "qwen3.6/stress/m3_stress/reports/vllm/unified_metrics_M3X.csv").write_text("k,v\n", encoding="utf-8")
            (replays / "qwen3.6/stress/m3_stress/reports/sglang").mkdir(parents=True)
            (replays / "qwen3.6/stress/m3_stress/reports/sglang/report.md").write_text("# sglang\n", encoding="utf-8")
            (replays / "qwen3.6/stress/m3_stress/vllm/_aux/warmup/w1").mkdir()
            (replays / "qwen3.6/stress/m3_stress/vllm/_aux/warmup/progress.json").write_text("{}\n", encoding="utf-8")
            (replays / "qwen3.6/stress/m3_stress/vllm/_aux/archived/old1").mkdir()
            (replays / "qwen3.6/stress/m3_stress/vllm/monitors/nscc2_starlight.json").write_text("{}\n", encoding="utf-8")
            (replays / "qwen3.6/stress/m3_stress/vllm/waveforms/r_pass.html").write_text("<html></html>", encoding="utf-8")

            # Populate by_scenario run + Chinese .md report filename
            s_runs = replays / "qwen4/baseline/m0_m6/sglang/M0/runs"
            (s_runs / "m0_t01").mkdir()
            (s_runs / "m0_t01/multi-engine-replay-summary.json").write_text(
                json.dumps({"audit_passed": True, "worker_replay_audit": {"token_drift_mismatches": [], "replay_moe_fallback_rows": 0}}),
                encoding="utf-8",
            )
            (replays / "qwen4/baseline/m0_m6/reports/sglang_M0_M6数据汇总分析.md").write_text("# report\n", encoding="utf-8")

            # analysis/, _archive/, and one non-canonical top dir
            (replays / "analysis").mkdir()
            (replays / "analysis/cross_model.md").write_text("# analysis\n", encoding="utf-8")
            (replays / "_archive/qwen3.6_deprecated_m8_m12/vllm/M8/runs/old_run").mkdir(parents=True)
            (replays / "qwen3.6_sglang_m0_m6").mkdir()

            idx = generate_replays_index(replays_root=replays, write_files=True)
            self.assertEqual(idx["experiment_count"], 2)
            # 6 actual run dirs (r_pass, r_pass_list, r_fail_list, r_fail_bool, r_fail, m0_t01) — JSON files & _archive/ excluded!
            self.assertEqual(idx["total_runs"], 6)
            self.assertEqual(idx["total_summary_present"], 6)
            self.assertEqual(idx["total_audit_passed"], 3)
            # Zero drift: r_pass (0), r_pass_list ([]), m0_t01 ([]) => 3! (r_fail_list ["req1"], r_fail_bool False, r_fail 2 excluded!)
            self.assertEqual(idx["total_zero_output_drift"], 3)
            # Zero moe fallback: r_pass (0), r_pass_list (0), r_fail_list (0), m0_t01 (0) => 4! (r_fail_bool False excluded!)
            self.assertEqual(idx["total_zero_moe_fallback"], 4)
            self.assertEqual(idx["total_aux_runs"], 2)  # w1 + old1 (progress.json ignored!)
            self.assertEqual(idx["non_canonical_top_dirs"], ["qwen3.6_sglang_m0_m6"])
            self.assertEqual(idx["analysis_reports"], ["cross_model.md"])
            self.assertEqual(len(idx["archive_entries"]), 1)
            m3_exp = next(e for e in idx["experiments"] if e["experiment"] == "m3_stress")
            self.assertEqual(m3_exp["reports"], ["sglang/report.md", "vllm/unified_metrics_M3X.csv"])
            self.assertEqual(m3_exp["total_zero_output_drift"], 2)
            self.assertTrue((replays / "index.json").is_file())
            self.assertTrue((replays / "INDEX.md").is_file())
            md = (replays / "INDEX.md").read_text(encoding="utf-8")
            self.assertIn("WARNING", md)
            self.assertIn("qwen3.6_sglang_m0_m6", md)
            self.assertIn("m3_stress", md)
            self.assertIn("| 2 |", md)

    def test_audit_replays_tree_clean_migrated_features_and_per_artifact_cutoff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cold = Path(td) / "agent_serving"
            replays = cold / "replays"
            ws = cold / "workspaces"

            init_replay_experiment("qwen3.6", "baseline", "m1_pure_v3", engines=("vllm",), replays_root=replays)
            exp = replays / "qwen3.6/baseline/m1_pure_v3"
            # BLOCKER-3 valid migrated structures:
            # 1. Experiment-level <exp>/_aux/{calib_arrivals,queue,claims,failed_logs_20261215} exempt from VALID_AUX_BUCKETS
            for sub in ("calib_arrivals", "queue", "claims", "failed_logs_20261215"):
                (exp / "_aux" / sub).mkdir(parents=True)
            # 2. Experiment-level monitors/ and logs/
            (exp / "monitors").mkdir()
            (exp / "logs").mkdir()
            # 3. scripts/_historical/vllm/
            (exp / "scripts/_historical/vllm").mkdir(parents=True)
            # 4. Chinese .md report filename inside reports/
            (exp / "reports/vllm_M0_M6数据汇总分析.md").write_text("# cn report\n", encoding="utf-8")
            # 5. Regular JSON inside runs/
            (exp / "vllm/runs/live_batch_progress.json").write_text("{}\n", encoding="utf-8")
            (exp / "vllm/runs/m1p-live-vllm-t01").mkdir()

            # BLOCKER-1 per-artifact mtime cutoff test:
            # Workspace 'lyh' has an OLD summary (2026-12-08) AND a FRESH __pycache__/x.pyc (2026-12-16T05:00:00Z)!
            old_ts = 1796700000.0  # 2026-12-08
            cutoff_iso = WORKSPACES_LEGACY_CUTOFF_UTC  # 2026-12-16T00:00:00Z
            fresh_ts = time.time()
            if fresh_ts < 1797400000.0:
                fresh_ts = 1797400000.0  # Ensure >= 2026-12-16T00:00:00Z regardless of host clock

            lyh_sum = ws / "lyh/results/phase1_smoke5/replay_run/multi-engine-replay-summary.json"
            lyh_sum.parent.mkdir(parents=True)
            lyh_sum.write_text('{"audit_passed": true}\n', encoding="utf-8")
            os.utime(lyh_sum, (old_ts, old_ts))
            lyh_pyc = ws / "lyh/__pycache__/mod.pyc"
            lyh_pyc.parent.mkdir(parents=True)
            lyh_pyc.write_bytes(b"pyc")
            os.utime(lyh_pyc, (fresh_ts, fresh_ts))

            clean_rep = audit_replays_tree(replays_root=replays, cold_root=cold, workspace_cutoff_utc=cutoff_iso)
            self.assertTrue(clean_rep["ok"])
            self.assertTrue(clean_rep["strict_ok"])
            self.assertEqual(clean_rep["error_count"], 0)
            self.assertEqual(clean_rep["warning_count"], 0)
            self.assertEqual(len(clean_rep["active_workspace_replay_leaks"]), 0)
            self.assertEqual(len(clean_rep["legacy_workspace_replays"]), 1)
            self.assertEqual(clean_rep["legacy_workspace_replays"][0]["workspace"], "lyh")

            # Now introduce a post-cutoff workspace leak -> strict_ok MUST become False!
            new_leak = ws / "bob/results/new_exp/multi-engine-replay-summary.json"
            new_leak.parent.mkdir(parents=True)
            new_leak.write_text('{"audit_passed": true}\n', encoding="utf-8")
            os.utime(new_leak, (fresh_ts, fresh_ts))

            leak_rep = audit_replays_tree(replays_root=replays, cold_root=cold, workspace_cutoff_utc=cutoff_iso)
            self.assertTrue(leak_rep["ok"])  # replays/ itself still valid
            self.assertFalse(leak_rep["strict_ok"])  # strict fails on active workspace leak!
            self.assertEqual(len(leak_rep["active_workspace_replay_leaks"]), 1)
            self.assertEqual(leak_rep["active_workspace_replay_leaks"][0]["workspace"], "bob")

            # Now introduce structural violations inside replays/
            (replays / "qwen3.6/baseline/m1_pure_v3/workloads").mkdir()
            (replays / "qwen3.6/baseline/m1_pure_v3/vllm/_aux/bogus_bucket").mkdir()
            (replays / "qwen3.6/stress/M3压测").mkdir(parents=True)
            (replays / "qwen3.6/stress/no_manifest_exp").mkdir(parents=True)
            (replays / "qwen3.6/stress/no_manifest_exp/v034").mkdir()
            bad_rep = audit_replays_tree(replays_root=replays, cold_root=cold, check_workspaces=False)
            self.assertFalse(bad_rep["ok"])
            codes = {v["code"] for v in bad_rep["violations"]}
            self.assertIn("invalid_experiment_subdir", codes)
            self.assertIn("invalid_aux_bucket", codes)
            self.assertIn("invalid_experiment_dir", codes)
            self.assertIn("missing_manifest", codes)


class TestReplayCliStorageLayoutIntegration(unittest.TestCase):
    def _make_fake_run_benchmark(self, called_flag: list[bool]):
        def _fake_run_benchmark(*args, **kwargs):
            called_flag.append(True)
            rdir = Path(args[0]) if args else Path(kwargs["run_dir"])
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / "run-config.json").write_text(
                json.dumps({"engine": kwargs.get("engine", "vllm")}), encoding="utf-8"
            )
            (rdir / "data-path-audit.json").write_text(
                json.dumps(
                    {
                        "audit_passed": True,
                        "audit_mode": "3-way",
                        "privacy_boundary_verified": True,
                        "three_way_id_match_http200": True,
                        "token_usage_match_http200": True,
                        "requests_vllm_http200": 1,
                        "worker_steps": 1,
                    }
                ),
                encoding="utf-8",
            )
            (rdir / "slo-evaluation.json").write_text(json.dumps({"urgent": {}, "normal": {}}), encoding="utf-8")
            tdir = rdir.parent / "trace_bundle"
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "WORKER_FLUSH_DONE_replay_non_moe").write_text(
                json.dumps({"token_drift_mismatches": [], "token_verified_count": 1, "replay_moe_fallback_rows": 0}),
                encoding="utf-8",
            )
            return {"service_cleanup": {"ok": True}}

        return _fake_run_benchmark

    def test_structured_flags_end_to_end_and_aux_bucket(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            replays = root / "replays"
            csv_path = root / "M3_stress.csv"
            write_arrivals_csv(
                csv_path,
                [
                    ArrivalRow(
                        seq_id=1,
                        run_task_id="seq_0001",
                        offset_s=0.0,
                        benchmark="bfcl",
                        case_id="multi_turn_miss_param_150",
                        priority="urgent",
                        is_scored=1,
                        solo_agent_s=10.0,
                        deadline_s=20.0,
                        scenario_tag="M3:U1",
                    )
                ],
            )
            (root / "M3_stress_meta.json").write_text(
                json.dumps({"scenario": "M3", "rate_per_min": 6.0, "batch_mode": "urgent"}),
                encoding="utf-8",
            )

            called: list[bool] = []
            with mock.patch("bench.probes.vllm_runtime.apply_nonintrusive_64k_runtime_patches"), \
                 mock.patch("bench.replay.trajectory_loader.unpack_trajectories_to_replay_bundle", return_value={"seq_0001": {}}), \
                 mock.patch("bench.replay.orchestrator.run_benchmark", side_effect=self._make_fake_run_benchmark(called)), \
                 mock.patch("sys.stdout", new_callable=io.StringIO):
                rc = replay_cli_main(
                    [
                        "--engine", "vllm",
                        "--replay-mode", "replay_non_moe",
                        "--arrivals-csv", str(csv_path),
                        "--shm-work-dir", str(root / "shm1"),
                        "--replays-root", str(replays),
                        "--replay-category", "stress",
                        "--replay-exp", "m3_stress",
                        "--run-id", "t01",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(called), 1)
            expected_export = replays / "qwen3.6/stress/m3_stress/vllm/runs/t01"
            self.assertTrue((expected_export / "cli_result.json").is_file())
            rcfg = json.loads((expected_export / "run-config.json").read_text(encoding="utf-8"))
            summary = json.loads((expected_export / "multi-engine-replay-summary.json").read_text(encoding="utf-8"))
            self.assertEqual(rcfg["storage_layout"]["status"], "canonical")
            self.assertEqual(summary["storage_layout"]["status"], "canonical")

            # --aux-bucket warmup routing
            ap = build_replay_cli_parser()
            args_w = ap.parse_args(
                [
                    "--engine", "sglang",
                    "--replays-root", str(replays),
                    "--replay-category", "stress",
                    "--replay-exp", "m3_pilot",
                    "--replay-model", "dsv41",
                    "--aux-bucket", "warmup",
                    "--run-id", "D3_WARMUP128",
                ]
            )
            exp_w, out_w, aud_w = resolve_cli_export_and_audit(args_w)
            self.assertEqual(exp_w, replays / "dsv41/stress/m3_pilot/sglang/_aux/warmup/D3_WARMUP128")
            self.assertEqual(out_w, exp_w / "cli_result.json")
            self.assertEqual(aud_w.status, "canonical")

    def test_blocker4_export_dir_conflicts_scenario_none_and_model_override(self) -> None:
        ap = build_replay_cli_parser()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            replays = root / "replays"

            # BLOCKER-4 #1: --export-dir combined with ANY of the 6 structured flags -> ValueError
            conflict_pairs = [
                ["--replay-model", "qwen3.6"],
                ["--replay-category", "stress"],
                ["--replay-exp", "m3_stress"],
                ["--replay-scenario-subdir", "M0"],
                ["--run-id", "t01"],
                ["--aux-bucket", "warmup"],
            ]
            for extra in conflict_pairs:
                with self.subTest(extra=extra):
                    args = ap.parse_args(["--export-dir", str(root / "out")] + extra)
                    with self.assertRaises(ValueError):
                        resolve_cli_export_and_audit(args)

            # --export-dir WITH --replays-root and --strict-storage-layout is ALLOWED
            canon_dir = replays / "qwen3.6/stress/m3_stress/vllm/runs/t01"
            args_ok = ap.parse_args(
                ["--export-dir", str(canon_dir), "--replays-root", str(replays), "--strict-storage-layout"]
            )
            exp_ok, _, aud_ok = resolve_cli_export_and_audit(args_ok)
            self.assertEqual(exp_ok, canon_dir)
            self.assertEqual(aud_ok.status, "canonical")

            # BLOCKER-4 #2: --arrivals-csv WITHOUT --scenario AND WITHOUT --run-id must NOT crash with AttributeError!
            csv_m3 = root / "M3X_T01.csv"
            csv_m3.write_text("arrival_time_s,task_id\n", encoding="utf-8")
            (root / "M3X_T01_meta.json").write_text(json.dumps({"scenario": "M3"}), encoding="utf-8")
            args_no_sc = ap.parse_args(
                [
                    "--engine", "sglang",
                    "--tool-exec-mode", "live",
                    "--arrivals-csv", str(csv_m3),
                    "--replays-root", str(replays),
                    "--replay-category", "stress",
                    "--replay-exp", "m3_stress",
                ]
            )
            exp_no_sc, _, aud_no_sc = resolve_cli_export_and_audit(args_no_sc)
            self.assertEqual(aud_no_sc.status, "canonical")
            self.assertEqual(exp_no_sc.name, "m3-live-sglang-M3X_T01")

            # Without companion meta -> falls back to m0 cleanly
            csv_nometa = root / "custom_table.csv"
            csv_nometa.write_text("arrival_time_s,task_id\n", encoding="utf-8")
            args_nometa = ap.parse_args(
                [
                    "--engine", "vllm",
                    "--arrivals-csv", str(csv_nometa),
                    "--replays-root", str(replays),
                    "--replay-category", "baseline",
                    "--replay-exp", "m0_test",
                ]
            )
            exp_nometa, _, _ = resolve_cli_export_and_audit(args_nometa)
            self.assertEqual(exp_nometa.name, "m0-simulated-vllm-custom_table")

            # BLOCKER-4 #3: --model-path override WITHOUT --model-id must NOT misroute to qwen3.6!
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("BENCH_MODEL_ID", None)
                ap_clean = build_replay_cli_parser()
                args_q4_path = ap_clean.parse_args(
                    [
                        "--model-path", "/XYAIFS00/HDD_POOL/models/Qwen4-35B-A3B",
                        "--replays-root", str(replays),
                        "--replay-category", "baseline",
                        "--replay-exp", "m0_m6",
                        "--replay-scenario-subdir", "M0",
                        "--run-id", "t01",
                    ]
                )
                self.assertEqual(args_q4_path.model_id, DEFAULT_MODEL_ID)
                exp_q4, _, _ = resolve_cli_export_and_audit(args_q4_path)
                self.assertEqual(exp_q4, replays / "qwen4/baseline/m0_m6/vllm/M0/runs/t01")

                # --model-id override WITHOUT --model-path routes to dsv41
                args_ds_id = ap_clean.parse_args(
                    [
                        "--model-id", "DeepSeek-V4.1-Flash-1017",
                        "--replays-root", str(replays),
                        "--replay-category", "stress",
                        "--replay-exp", "m3_pilot",
                        "--run-id", "D3_T01",
                    ]
                )
                self.assertEqual(args_ds_id.model_path, DEFAULT_MODEL_PATH)
                exp_ds, _, _ = resolve_cli_export_and_audit(args_ds_id)
                self.assertEqual(exp_ds, replays / "dsv41/stress/m3_pilot/vllm/runs/D3_T01")

                # Conflicting overrides to BOTH --model-path and --model-id raise ValueError
                args_conflict = ap_clean.parse_args(
                    [
                        "--model-path", "/XYAIFS00/HDD_POOL/models/Qwen4-35B-A3B",
                        "--model-id", "DeepSeek-V4.1-Flash-1017",
                        "--replays-root", str(replays),
                        "--replay-category", "stress",
                        "--replay-exp", "m3_pilot",
                        "--run-id", "D3_T01",
                    ]
                )
                with self.assertRaises(ValueError):
                    resolve_cli_export_and_audit(args_conflict)

            # Partial structured flags without --export-dir -> ValueError
            args_partial = ap.parse_args(["--replay-category", "stress"])
            with self.assertRaises(ValueError):
                resolve_cli_export_and_audit(args_partial)

    def test_workspace_warning_strict_rejection_and_tmp_silence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cold = root / "agent_serving"
            ws_export = cold / "workspaces/bob/results/r1"
            csv_path = root / "arr.csv"
            write_arrivals_csv(
                csv_path,
                [
                    ArrivalRow(
                        seq_id=1,
                        run_task_id="seq_0001",
                        offset_s=0.0,
                        benchmark="bfcl",
                        case_id="multi_turn_miss_param_150",
                        priority="normal",
                        is_scored=1,
                        solo_agent_s=10.0,
                        deadline_s=20.0,
                        scenario_tag="M0:N1",
                    )
                ],
            )

            # Default mode: warns on stderr, succeeds, records warn_workspace_export
            called: list[bool] = []
            stderr_buf = io.StringIO()
            with mock.patch.dict(os.environ, {"BENCH_COLD_ROOT": str(cold)}, clear=False), \
                 mock.patch("bench.probes.vllm_runtime.apply_nonintrusive_64k_runtime_patches"), \
                 mock.patch("bench.replay.trajectory_loader.unpack_trajectories_to_replay_bundle", return_value={"seq_0001": {}}), \
                 mock.patch("bench.replay.orchestrator.run_benchmark", side_effect=self._make_fake_run_benchmark(called)), \
                 mock.patch("sys.stderr", stderr_buf), \
                 mock.patch("sys.stdout", new_callable=io.StringIO):
                rc = replay_cli_main(
                    [
                        "--engine", "vllm",
                        "--replay-mode", "replay_non_moe",
                        "--arrivals-csv", str(csv_path),
                        "--shm-work-dir", str(root / "shm_ws"),
                        "--export-dir", str(ws_export),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(called), 1)
            self.assertIn("[WARN][storage-layout]", stderr_buf.getvalue())
            rcfg = json.loads((ws_export / "run-config.json").read_text(encoding="utf-8"))
            self.assertEqual(rcfg["storage_layout"]["status"], "warn_workspace_export")

            # Strict flag raises ValueError BEFORE run_benchmark
            called_strict: list[bool] = []
            with mock.patch.dict(os.environ, {"BENCH_COLD_ROOT": str(cold)}, clear=False), \
                 mock.patch("bench.replay.orchestrator.run_benchmark", side_effect=self._make_fake_run_benchmark(called_strict)), \
                 mock.patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(ValueError):
                    replay_cli_main(
                        [
                            "--engine", "vllm",
                            "--arrivals-csv", str(csv_path),
                            "--shm-work-dir", str(root / "shm_strict"),
                            "--export-dir", str(ws_export),
                            "--strict-storage-layout",
                        ]
                    )
            self.assertEqual(len(called_strict), 0)

            # Strict env var BENCH_STRICT_STORAGE_LAYOUT=1 also raises ValueError BEFORE run_benchmark
            with mock.patch.dict(
                os.environ,
                {"BENCH_COLD_ROOT": str(cold), "BENCH_STRICT_STORAGE_LAYOUT": "1"},
                clear=False,
            ), mock.patch("bench.replay.orchestrator.run_benchmark", side_effect=self._make_fake_run_benchmark(called_strict)), \
               mock.patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(ValueError):
                    replay_cli_main(
                        [
                            "--engine", "vllm",
                            "--arrivals-csv", str(csv_path),
                            "--shm-work-dir", str(root / "shm_env_strict"),
                            "--export-dir", str(ws_export),
                        ]
                    )
            self.assertEqual(len(called_strict), 0)

            # Explicit /tmp export -> ZERO stderr warnings even with --strict-storage-layout!
            tmp_out = root / "outside_tmp_export"
            stderr_tmp = io.StringIO()
            called_tmp: list[bool] = []
            with mock.patch.dict(os.environ, {"BENCH_COLD_ROOT": str(cold)}, clear=False), \
                 mock.patch("bench.probes.vllm_runtime.apply_nonintrusive_64k_runtime_patches"), \
                 mock.patch("bench.replay.trajectory_loader.unpack_trajectories_to_replay_bundle", return_value={"seq_0001": {}}), \
                 mock.patch("bench.replay.orchestrator.run_benchmark", side_effect=self._make_fake_run_benchmark(called_tmp)), \
                 mock.patch("sys.stderr", stderr_tmp), \
                 mock.patch("sys.stdout", new_callable=io.StringIO):
                rc_tmp = replay_cli_main(
                    [
                        "--engine", "vllm",
                        "--replay-mode", "replay_non_moe",
                        "--arrivals-csv", str(csv_path),
                        "--shm-work-dir", str(root / "shm_tmp"),
                        "--export-dir", str(tmp_out),
                        "--strict-storage-layout",
                    ]
                )
            self.assertEqual(rc_tmp, 0)
            self.assertEqual(stderr_tmp.getvalue(), "")


class TestStorageLayoutCliEntrypoint(unittest.TestCase):
    def test_zero_top_level_bench_imports_and_direct_script_speed(self) -> None:
        # BLOCKER-2 static AST verification: zero top-level bench.* imports in storage_layout.py!
        tree = ast.parse(STORAGE_LAYOUT_SCRIPT.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(
                        alias.name == "bench" or alias.name.startswith("bench."),
                        f"Forbidden bench.* import in storage_layout.py: {alias.name}",
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertFalse(
                    mod == "bench" or mod.startswith("bench."),
                    f"Forbidden bench.* from-import in storage_layout.py: {mod}",
                )

        # Direct script invocation with stripped PYTHONPATH (exact pattern used by bin/benchctl!)
        with tempfile.TemporaryDirectory() as td:
            replays = Path(td) / "replays"
            replays.mkdir()
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            t0 = time.monotonic()
            proc = subprocess.run(
                [sys.executable, str(STORAGE_LAYOUT_SCRIPT), "status-line", "--replays-root", str(replays)],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            elapsed_s = time.monotonic() - t0
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("index.json", proc.stdout)
            # Generous CI threshold (actual is ~25ms on A800; <0.35s catches any numpy/bench.replay regression!)
            self.assertLess(elapsed_s, 0.35, msg=f"Direct status-line too slow: {elapsed_s:.3f}s")

    def test_cli_subcommands_end_to_end_direct_and_module(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cold = Path(td) / "agent_serving"
            replays = cold / "replays"

            # Direct script: init
            p_init = subprocess.run(
                [
                    sys.executable,
                    str(STORAGE_LAYOUT_SCRIPT),
                    "init",
                    "--model", "Qwen3.6-35B-A3B",
                    "--category", "baseline",
                    "--exp", "m0_m6",
                    "--engines", "vllm,sglang",
                    "--scenarios", "M0,M1",
                    "--by", "tester",
                    "--replays-root", str(replays),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_init.returncode, 0, msg=p_init.stderr)
            init_doc = json.loads(p_init.stdout)
            self.assertEqual(init_doc["manifest"]["layout_mode"], "by_scenario")

            # Direct script: resolve-path
            p_res = subprocess.run(
                [
                    sys.executable,
                    str(STORAGE_LAYOUT_SCRIPT),
                    "resolve-path",
                    "--model", "qwen3.6",
                    "--category", "baseline",
                    "--exp", "m0_m6",
                    "--engine", "vllm",
                    "--scenario-subdir", "M0",
                    "--aux-bucket", "archived",
                    "--run-id", "t01",
                    "--replays-root", str(replays),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_res.returncode, 0, msg=p_res.stderr)
            self.assertEqual(
                Path(p_res.stdout.strip()),
                replays / "qwen3.6/baseline/m0_m6/vllm/M0/_aux/archived/t01",
            )

            # Direct script: index
            p_idx = subprocess.run(
                [sys.executable, str(STORAGE_LAYOUT_SCRIPT), "index", "--replays-root", str(replays), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_idx.returncode, 0, msg=p_idx.stderr)
            idx_doc = json.loads(p_idx.stdout)
            self.assertEqual(idx_doc["experiment_count"], 1)

            # Direct script: status-line (after index.json exists)
            p_st = subprocess.run(
                [sys.executable, str(STORAGE_LAYOUT_SCRIPT), "status-line", "--replays-root", str(replays)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_st.returncode, 0, msg=p_st.stderr)
            self.assertIn("1 canonical experiments", p_st.stdout)

            # Module invocation (-m bench.replay.storage_layout): audit --strict
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)
            p_aud = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "bench.replay.storage_layout",
                    "audit",
                    "--replays-root", str(replays),
                    "--cold-root", str(cold),
                    "--strict",
                    "--json",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(p_aud.returncode, 0, msg=p_aud.stderr)
            aud_doc = json.loads(p_aud.stdout)
            self.assertTrue(aud_doc["strict_ok"])


if __name__ == "__main__":
    unittest.main()
