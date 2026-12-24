from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest import mock

from bench.contracts import ArrivalRow, BenchmarkPlugin, GradeResult, OnlineRunResult, atomic_write_json
from bench.harness.adapters.base import BaseEngineAdapter, VllmEngineAdapter
from bench.harness.engine_manager import EngineManager
from bench.harness.scenario_builder import write_arrivals_csv
from bench.replay import LiveToolReplayPluginWrapper, ScenarioReplayPlugin, validate_replay_audits
from scripts.run_multi_engine_scenario_replay import build_replay_cli_parser, main as replay_cli_main


class _FakeInnerPlugin(BenchmarkPlugin):
    def __init__(self, family: str, *, fail_online: bool = False, fail_cleanup: bool = False) -> None:
        self.family = family
        self.fail_online = fail_online
        self.fail_cleanup = fail_cleanup
        self.prepare_calls: list[tuple[str, Path, bool]] = []
        self.online_calls: list[tuple[str, str]] = []
        self.grade_calls: list[tuple[str, str]] = []
        self.cleanup_calls: list[tuple[str, Path]] = []
        self.teardown_calls: int = 0

    def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
        oracle_present = (workdir / "tac_plane_uuid_oracle.json").is_file()
        self.prepare_calls.append((case_id, workdir, oracle_present))
        return {"prepared": True, "family": self.family, "oracle_seen": oracle_present}

    def run_online(
        self,
        run_task_id: str,
        case_id: str,
        priority: str,
        workdir: Path,
        gateway_url: str,
        timeout_s: float = 1800.0,
    ) -> OnlineRunResult:
        self.online_calls.append((run_task_id, case_id))
        if self.fail_online:
            raise RuntimeError("inner online failure")
        res = OnlineRunResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=case_id,
            priority=priority,
            status="completed",
            online_start_ns=100,
            agent_start_ns=110,
            agent_end_ns=200,
            online_end_ns=210,
            requests=[],
            tools=[{"name": "bash", "ok": True}],
            events=[],
            tools_complete=True,
            error=None,
            metadata={"inner_key": "preserved"},
        )
        atomic_write_json(workdir / "online-result.json", res.to_dict())
        return res

    def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
        self.grade_calls.append((run_task_id, case_id))
        gres = GradeResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=case_id,
            grade_status="graded",
            score=1.0,
            passed=True,
            grade_start_ns=300,
            grade_end_ns=400,
            details={"live_native_grade": True},
        )
        atomic_write_json(workdir / "grade-result.json", gres.to_dict())
        return gres

    def cleanup(self, case_id: str, workdir: Path) -> dict[str, Any]:
        self.cleanup_calls.append((case_id, workdir))
        if self.fail_cleanup:
            raise OSError("simulated cleanup disk error")
        return {"cleaned": True, "family": self.family}

    def teardown_run(self) -> dict[str, Any]:
        self.teardown_calls += 1
        return {"teardown": True, "family": self.family}


class _FakeFallbackPlugin(BenchmarkPlugin):
    def __init__(self, family: str) -> None:
        self.family = family
        self.prepare_calls: list[tuple[str, Path]] = []
        self.online_calls: list[tuple[str, str]] = []
        self.cleanup_calls: list[tuple[str, Path]] = []

    def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
        workdir.mkdir(parents=True, exist_ok=True)
        self.prepare_calls.append((case_id, workdir))
        return {"replayed_prepare": True, "family": self.family}

    def run_online(
        self,
        run_task_id: str,
        case_id: str,
        priority: str,
        workdir: Path,
        gateway_url: str,
        timeout_s: float = 1800.0,
    ) -> OnlineRunResult:
        self.online_calls.append((run_task_id, case_id))
        res = OnlineRunResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=case_id,
            priority=priority,
            status="completed",
            online_start_ns=10,
            agent_start_ns=15,
            agent_end_ns=50,
            online_end_ns=55,
            requests=[],
            tools=[],
            events=[],
            tools_complete=True,
            error=None,
            metadata={"replay": True},
        )
        atomic_write_json(workdir / "online-result.json", res.to_dict())
        return res

    def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
        raise AssertionError("Wrapper should handle fallback grading via archived solo grade")

    def cleanup(self, case_id: str, workdir: Path) -> dict[str, Any]:
        self.cleanup_calls.append((case_id, workdir))
        return {"cleaned": True, "family": self.family}


def _sample_data_audit(
    *,
    audit_mode: str = "4-way",
    four_way: bool = True,
    requests_vllm_http200: int = 4,
    engine: str | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "audit_passed": True,
        "audit_mode": audit_mode,
        "privacy_boundary_verified": True,
        "three_way_id_match_http200": True,
        "token_usage_match_http200": True,
        "four_way_id_match_http200": four_way,
        "requests_vllm_http200": requests_vllm_http200,
        "worker_steps": 12,
    }
    if engine is not None:
        doc["engine"] = engine
    return doc


class TestLiveToolReplayPluginWrapper(unittest.TestCase):
    def test_forwarding_metadata_rolling_cleanup_and_solo_grade(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wdir = root / "seq_0001"
            inner = _FakeInnerPlugin("swe")
            tasks_plan = {
                "seq_0001": {
                    "grade_result": {"passed": True, "score": 0.75},
                }
            }
            wrapper = LiveToolReplayPluginWrapper(
                family="swe",
                inner_plugin=inner,
                tasks_plan=tasks_plan,
                prompt_replay_mode="live",
                live_grade=False,
                rolling_cleanup=True,
                skip_swe_baseline_pytest=True,
            )

            prep_meta = wrapper.prepare("sympy__sympy-1234", wdir)
            self.assertTrue(prep_meta["prepared"])
            self.assertEqual(len(inner.prepare_calls), 1)

            ores = wrapper.run_online(
                "seq_0001", "sympy__sympy-1234", "urgent", wdir, "http://127.0.0.1:18210"
            )
            self.assertEqual(ores.status, "completed")
            self.assertEqual(ores.metadata["inner_key"], "preserved")
            self.assertTrue(ores.metadata["replay"])
            self.assertEqual(ores.metadata["tool_exec_mode"], "live")
            self.assertEqual(ores.metadata["prompt_replay_mode"], "live")
            self.assertFalse(ores.metadata["live_grade"])

            # Verify online-result.json on disk reflects merged metadata
            disk_online = json.loads((wdir / "online-result.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_online["metadata"]["tool_exec_mode"], "live")
            self.assertEqual(disk_online["metadata"]["inner_key"], "preserved")

            # Rolling cleanup ran immediately after run_online
            self.assertEqual(len(inner.cleanup_calls), 1)

            # Stage 3 cleanup is an idempotent no-op
            c_info = wrapper.cleanup("sympy__sympy-1234", wdir)
            self.assertTrue(c_info["cleaned"])
            self.assertTrue(c_info["already_cleaned"])
            self.assertEqual(len(inner.cleanup_calls), 1)

            # Grade replays archived solo grade (inner.grade NOT called)
            gres = wrapper.grade("seq_0001", "sympy__sympy-1234", wdir)
            self.assertEqual(len(inner.grade_calls), 0)
            self.assertTrue(gres.passed)
            self.assertEqual(gres.score, 0.75)
            self.assertEqual(gres.grade_status, "graded")
            self.assertTrue(gres.details["replayed_from_solo_64k"])
            self.assertEqual(gres.details["tool_exec_mode"], "live")
            self.assertEqual(gres.details["grade_mode"], "replayed_from_solo")
            self.assertTrue((wdir / "grade-result.json").is_file())

            # Teardown forwards to inner plugin
            td_res = wrapper.teardown_run()
            self.assertTrue(td_res["teardown"])
            self.assertEqual(inner.teardown_calls, 1)

    def test_live_grade_defers_cleanup_and_calls_inner_grade(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "seq_0002"
            inner = _FakeInnerPlugin("sab")
            wrapper = LiveToolReplayPluginWrapper(
                family="sab",
                inner_plugin=inner,
                tasks_plan={"seq_0002": {"grade_result": {"passed": False, "score": 0.0}}},
                prompt_replay_mode="live",
                live_grade=True,
                rolling_cleanup=True,
            )

            wrapper.prepare("42", wdir)
            ores = wrapper.run_online("seq_0002", "42", "normal", wdir, "http://127.0.0.1:18210")
            self.assertTrue(ores.metadata["live_grade"])
            # Rolling cleanup MUST NOT run when live_grade=True
            self.assertEqual(len(inner.cleanup_calls), 0)

            gres = wrapper.grade("seq_0002", "42", wdir)
            self.assertEqual(len(inner.grade_calls), 1)
            self.assertTrue(gres.passed)
            self.assertTrue(gres.details["live_native_grade"])

            # Stage 3 cleanup now runs once
            wrapper.cleanup("42", wdir)
            self.assertEqual(len(inner.cleanup_calls), 1)
            wrapper.cleanup("42", wdir)
            self.assertEqual(len(inner.cleanup_calls), 1)

    def test_rolling_cleanup_error_logged_without_overwriting_result_and_retries_in_stage3(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "seq_0003"
            inner = _FakeInnerPlugin("swe", fail_cleanup=True)
            wrapper = LiveToolReplayPluginWrapper(
                family="swe",
                inner_plugin=inner,
                tasks_plan={"seq_0003": {"grade_result": {"passed": True, "score": 1.0}}},
                live_grade=False,
                rolling_cleanup=True,
            )
            wrapper.prepare("case-x", wdir)
            res = wrapper.run_online("seq_0003", "case-x", "normal", wdir, "http://127.0.0.1:18210")
            self.assertEqual(res.status, "completed")
            self.assertEqual(len(inner.cleanup_calls), 1)

            # Because first cleanup raised, key was discarded so Stage 3 retries cleanly once fixed
            inner.fail_cleanup = False
            c_res = wrapper.cleanup("case-x", wdir)
            self.assertTrue(c_res["cleaned"])
            self.assertEqual(len(inner.cleanup_calls), 2)

    def test_grade_gates_on_online_completed_status(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "seq_0004"
            wdir.mkdir(parents=True)
            atomic_write_json(wdir / "online-result.json", {"status": "timeout"})
            inner = _FakeInnerPlugin("tau")
            wrapper = LiveToolReplayPluginWrapper(
                family="tau",
                inner_plugin=inner,
                tasks_plan={"seq_0004": {"grade_result": {"passed": True, "score": 1.0}}},
                live_grade=False,
            )
            gres = wrapper.grade("seq_0004", "retail-1", wdir)
            self.assertEqual(gres.grade_status, "ungraded")
            self.assertFalse(gres.passed)
            self.assertEqual(gres.score, 0.0)
            self.assertIsNotNone(gres.error)

    def test_tac_shared_simulated_fallback_routes_only_shared_tac(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            trace_dir = root / "trace_bundle"
            (trace_dir / "tac_plane_uuid_oracles").mkdir(parents=True)
            oracle_payload = {"plane_uuids": ["11111111-2222-3333-4444-555555555555"]}
            (trace_dir / "tac_plane_uuid_oracles" / "seq_iso.json").write_text(
                json.dumps(oracle_payload), encoding="utf-8"
            )

            inner_tac = _FakeInnerPlugin("tac")
            fallback_tac = _FakeFallbackPlugin("tac")
            tasks_plan = {
                "seq_shared": {
                    "uses_shared_tac": True,
                    "grade_result": {"passed": True, "score": 1.0},
                },
                "seq_iso": {
                    "uses_shared_tac": False,
                    "grade_result": {"passed": True, "score": 1.0},
                },
                "seq_inv_shared": {
                    # Intentionally omit uses_shared_tac to test _tac_inventory fallback lookup
                    "grade_result": {"passed": True, "score": 1.0},
                },
                "seq_inv_iso": {
                    "grade_result": {"passed": True, "score": 1.0},
                },
            }
            tac_wrapper = LiveToolReplayPluginWrapper(
                family="tac",
                inner_plugin=inner_tac,
                tasks_plan=tasks_plan,
                live_grade=True,
                rolling_cleanup=True,
                tac_shared_mode="simulated_fallback",
                trace_dir=trace_dir,
                simulated_fallback_plugin=fallback_tac,
            )

            # 1) Shared TAC task -> routed exclusively to fallback plugin
            w_shared = root / "seq_shared"
            p_sh = tac_wrapper.prepare("pm-copy-plane-issues-to-gitlab", w_shared)
            self.assertTrue(p_sh["tac_shared_fallback"])
            r_sh = tac_wrapper.run_online(
                "seq_shared", "pm-copy-plane-issues-to-gitlab", "normal", w_shared, "http://127.0.0.1:18210"
            )
            self.assertTrue(r_sh.metadata["tac_shared_fallback"])
            g_sh = tac_wrapper.grade("seq_shared", "pm-copy-plane-issues-to-gitlab", w_shared)
            self.assertTrue(g_sh.passed)
            self.assertTrue(g_sh.details["tac_shared_fallback"])
            self.assertEqual(g_sh.details["grade_mode"], "replayed_from_solo_due_to_fallback")
            c_sh = tac_wrapper.cleanup("pm-copy-plane-issues-to-gitlab", w_shared)
            self.assertTrue(c_sh["tac_shared_fallback"])
            self.assertEqual(len(inner_tac.prepare_calls), 0)
            self.assertEqual(len(inner_tac.online_calls), 0)
            self.assertEqual(len(inner_tac.grade_calls), 0)
            self.assertEqual(len(inner_tac.cleanup_calls), 0)
            self.assertEqual(len(fallback_tac.prepare_calls), 1)
            self.assertEqual(len(fallback_tac.online_calls), 1)
            self.assertEqual(len(fallback_tac.cleanup_calls), 1)

            # 2) Isolated TAC task -> stays live via inner plugin & stages tac_plane_uuid_oracle.json
            w_iso = root / "seq_iso"
            p_iso = tac_wrapper.prepare("ds-sql-exercise", w_iso)
            self.assertTrue(p_iso["tac_plane_uuid_oracle_staged"])
            self.assertEqual(
                json.loads((w_iso / "tac_plane_uuid_oracle.json").read_text(encoding="utf-8")),
                oracle_payload,
            )
            self.assertEqual(len(inner_tac.prepare_calls), 1)
            self.assertTrue(inner_tac.prepare_calls[0][2])  # oracle existed before inner.prepare()
            r_iso = tac_wrapper.run_online("seq_iso", "ds-sql-exercise", "normal", w_iso, "http://127.0.0.1:18210")
            self.assertEqual(r_iso.metadata["tool_exec_mode"], "live")
            self.assertNotIn("tac_shared_fallback", r_iso.metadata)
            g_iso = tac_wrapper.grade("seq_iso", "ds-sql-exercise", w_iso)
            self.assertEqual(len(inner_tac.grade_calls), 1)
            self.assertTrue(g_iso.details["live_native_grade"])

            # 3) Inventory lookup fallback when uses_shared_tac omitted from tasks_plan
            def _fake_spec(cid: str) -> dict[str, Any]:
                if cid == "pm-copy-plane-issues-to-gitlab":
                    return {"services": ["gitlab", "plane"], "concurrency_safe": False}
                return {"services": ["owncloud"], "concurrency_safe": True}

            fake_inv = types.SimpleNamespace(get_tac_task_spec=_fake_spec)
            fake_pkg = types.SimpleNamespace(_tac_inventory=fake_inv)
            with mock.patch.dict(sys.modules, {"bench.plugins": fake_pkg, "bench.plugins._tac_inventory": fake_inv}):
                self.assertTrue(
                    tac_wrapper._uses_simulated_fallback("pm-copy-plane-issues-to-gitlab", "seq_inv_shared")
                )
                self.assertFalse(
                    tac_wrapper._uses_simulated_fallback("owncloud-only-task", "seq_inv_iso")
                )

            # 4) Non-TAC family is NEVER routed to simulated fallback
            inner_swe = _FakeInnerPlugin("swe")
            swe_wrapper = LiveToolReplayPluginWrapper(
                family="swe",
                inner_plugin=inner_swe,
                tasks_plan={"seq_shared": {"uses_shared_tac": True}},
                tac_shared_mode="simulated_fallback",
                trace_dir=trace_dir,
            )
            self.assertFalse(swe_wrapper._uses_simulated_fallback("any-swe-case", "seq_shared"))

    def test_tac_plane_uuid_oracle_staged_in_live_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            trace_dir = root / "trace_bundle"
            (trace_dir / "tac_plane_uuid_oracles").mkdir(parents=True)
            oracle = {"calls": [{"uuid": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"}]}
            (trace_dir / "tac_plane_uuid_oracles" / "seq_0010.json").write_text(
                json.dumps(oracle), encoding="utf-8"
            )
            inner = _FakeInnerPlugin("tac")
            wrapper = LiveToolReplayPluginWrapper(
                family="tac",
                inner_plugin=inner,
                tasks_plan={"seq_0010": {"uses_shared_tac": True}},
                tac_shared_mode="live",
                trace_dir=trace_dir,
            )
            wdir = root / "seq_0010"
            meta = wrapper.prepare("pm-update-plane-issue-from-gitlab-status", wdir)
            self.assertTrue(meta["tac_plane_uuid_oracle_staged"])
            self.assertTrue((wdir / "tac_plane_uuid_oracle.json").is_file())
            self.assertEqual(json.loads((wdir / "tac_plane_uuid_oracle.json").read_text(encoding="utf-8")), oracle)


class TestReplayAuditGateAndEnvPropagation(unittest.TestCase):
    def test_audit_gate_override_vs_live_modes(self) -> None:
        da = _sample_data_audit(audit_mode="4-way", four_way=True)

        # Override mode: clean audit passes
        ok_ov = validate_replay_audits(
            engine="vllm",
            scenario="M0",
            replay_mode="replay_moe",
            prompt_replay_mode="override",
            data_audit=_sample_data_audit(audit_mode="4-way", four_way=True, requests_vllm_http200=20, engine="vllm"),
            worker_audit={
                "token_drift_mismatches": [],
                "output_token_drift_mismatches": [],
                "token_verified_count": 20,
                "output_verified_count": 20,
                "replay_moe_steps": 100,
                "replay_moe_fallback_rows": 0,
            },
        )
        self.assertTrue(ok_ov["audit_passed"])

        # Override mode: token_drift_mismatches fails hard
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="vllm",
                scenario="M0",
                replay_mode="replay_moe",
                prompt_replay_mode="override",
                data_audit=da,
                worker_audit={
                    "token_drift_mismatches": [{"req": "r1"}],
                    "token_verified_count": 20,
                    "replay_moe_fallback_rows": 0,
                },
            )

        # Override mode: output_token_drift_mismatches fails hard
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="vllm",
                scenario="M0",
                replay_mode="replay_moe",
                prompt_replay_mode="override",
                data_audit=da,
                worker_audit={
                    "token_drift_mismatches": [],
                    "output_token_drift_mismatches": [{"req": "r1", "pos": 2}],
                    "token_verified_count": 20,
                    "replay_moe_fallback_rows": 0,
                },
            )

        # Live mode: prompt_drift_count > 0 PASSES when output_token_drift_mismatches == []
        ok_live = validate_replay_audits(
            engine="sglang",
            scenario="M2",
            replay_mode="replay_moe",
            prompt_replay_mode="live",
            data_audit=_sample_data_audit(audit_mode="4-way", four_way=True, requests_vllm_http200=20, engine="sglang"),
            worker_audit={
                "prompt_replay_mode": "live",
                "prompt_exact_match_count": 14,
                "prompt_drift_count": 6,
                "prompt_drift_details": [{"req": "r3", "delta_tokens": 11}],
                "output_verified_count": 20,
                "output_token_drift_mismatches": [],
                "token_verified_count": 20,
                "token_drift_mismatches": [{"legacy_prompt_note": "ignored_in_live"}],
                "replay_moe_steps": 200,
                "replay_moe_fallback_rows": 0,
            },
        )
        self.assertTrue(ok_live["audit_passed"])
        self.assertEqual(ok_live["prompt_exact_match_count"], 14)
        self.assertEqual(ok_live["prompt_drift_count"], 6)

        # Live mode: output_token_drift_mismatches != [] FAILS HARD
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="sglang",
                scenario="M2",
                replay_mode="replay_moe",
                prompt_replay_mode="live",
                data_audit=da,
                worker_audit={
                    "prompt_replay_mode": "live",
                    "prompt_exact_match_count": 19,
                    "prompt_drift_count": 1,
                    "output_verified_count": 20,
                    "output_token_drift_mismatches": [{"req": "r3", "step": 4}],
                    "token_verified_count": 20,
                    "replay_moe_steps": 200,
                    "replay_moe_fallback_rows": 0,
                },
            )

        # Live mode: data_audit 4-way failure still fails hard
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="vllm",
                scenario="M2",
                replay_mode="replay_moe",
                prompt_replay_mode="live",
                data_audit=_sample_data_audit(audit_mode="4-way", four_way=False),
                worker_audit={
                    "output_token_drift_mismatches": [],
                    "token_verified_count": 10,
                    "replay_moe_fallback_rows": 0,
                },
            )

        # Fallback row gate: vllm and trtllm default to 0.0; explicit max_moe_fallback_rate uses replay_moe_total_tokens
        da10 = _sample_data_audit(audit_mode="4-way", four_way=True, requests_vllm_http200=10)
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="vllm",
                scenario="M0",
                replay_mode="replay_moe",
                prompt_replay_mode="live",
                data_audit=da10,
                worker_audit={
                    "output_token_drift_mismatches": [],
                    "token_verified_count": 10,
                    "output_verified_count": 10,
                    "replay_moe_steps": 1000,
                    "replay_moe_total_tokens": 1000,
                    "replay_moe_fallback_rows": 1,
                },
            )
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="trtllm",
                scenario="M0",
                replay_mode="replay_moe",
                prompt_replay_mode="live",
                data_audit=da10,
                worker_audit={
                    "output_token_drift_mismatches": [],
                    "token_verified_count": 10,
                    "output_verified_count": 10,
                    "replay_moe_steps": 98,
                    "replay_moe_total_tokens": 100,
                    "replay_moe_fallback_rows": 2,
                },
            )
        ok_trt = validate_replay_audits(
            engine="trtllm",
            scenario="M0",
            replay_mode="replay_moe",
            prompt_replay_mode="live",
            data_audit=da10,
            worker_audit={
                "output_token_drift_mismatches": [],
                "token_verified_count": 10,
                "output_verified_count": 10,
                "replay_moe_steps": 98,
                "replay_moe_total_tokens": 100,
                "replay_moe_fallback_rows": 2,
            },
            max_moe_fallback_rate=0.03,
        )
        self.assertTrue(ok_trt["audit_passed"])
        with self.assertRaises(RuntimeError):
            validate_replay_audits(
                engine="trtllm",
                scenario="M0",
                replay_mode="replay_moe",
                prompt_replay_mode="live",
                data_audit=da10,
                worker_audit={
                    "output_token_drift_mismatches": [],
                    "token_verified_count": 10,
                    "output_verified_count": 10,
                    "replay_moe_steps": 90,
                    "replay_moe_total_tokens": 100,
                    "replay_moe_fallback_rows": 10,
                },
                max_moe_fallback_rate=0.03,
            )

    def test_engine_manager_and_adapter_replay_env_propagation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "run"
            run_dir.mkdir()
            fake_model = root / "Qwen3.6-35B-A3B"
            fake_model.mkdir()
            mgr = EngineManager(run_dir, engine="vllm", model_path=fake_model)
            with mock.patch.dict(
                os.environ,
                {
                    "BENCH_LIVE_TOOL_REPLAY": "1",
                    "BENCH_GATEWAY_REPLAY_MAP": "/tmp/router.json",
                    "BENCH_GATEWAY_REPLAY_STATS_OUT": "/tmp/stats.json",
                    "MOE_PROMPT_REPLAY_MODE": "live",
                    "MOE_PROBE_MODE": "replay_moe",
                    "MOE_TRACE_DIR": "/tmp/trace",
                },
                clear=False,
            ):
                gw_env = mgr.build_gateway_env()
                self.assertEqual(gw_env["BENCH_LIVE_TOOL_REPLAY"], "1")
                self.assertEqual(gw_env["BENCH_GATEWAY_REPLAY_MAP"], "/tmp/router.json")
                self.assertEqual(gw_env["BENCH_GATEWAY_REPLAY_STATS_OUT"], "/tmp/stats.json")

                gw_env_override = mgr.build_gateway_env(extra_env={"BENCH_CUSTOM_FLAG": "yes"})
                self.assertEqual(gw_env_override["BENCH_CUSTOM_FLAG"], "yes")

                eng_env: dict[str, str] = {"OTHER": "1"}
                BaseEngineAdapter.propagate_replay_env(eng_env)
                self.assertEqual(eng_env["MOE_PROMPT_REPLAY_MODE"], "live")
                self.assertEqual(eng_env["MOE_PROBE_MODE"], "replay_moe")
                self.assertEqual(eng_env["MOE_TRACE_DIR"], "/tmp/trace")

                mgr.gpu_info = {"gpu_index": 0, "gpu_uuid": "GPU-0000", "gpu_name": "NVIDIA A800 80GB PCIe"}
                mgr.gpu_infos = [mgr.gpu_info]
                fake_conda = root / "conda_env"
                (fake_conda / "bin").mkdir(parents=True)
                with mock.patch("bench.harness.adapters.base.CONDA_ENV_DIR", fake_conda), mock.patch(
                    "bench.harness.adapters.base.VLLM_BIN", fake_conda / "bin/vllm"
                ):
                    _, vllm_env = VllmEngineAdapter().build_launch_cmd_and_env(
                        mgr, run_dir / "http.jsonl", run_dir / "worker.jsonl"
                    )
                self.assertEqual(vllm_env["MOE_PROMPT_REPLAY_MODE"], "live")


class TestLiveToolReplayCLIAndOrchestrator(unittest.TestCase):
    def test_cli_parser_defaults_and_live_flags(self) -> None:
        parser = build_replay_cli_parser()

        defaults = parser.parse_args([])
        self.assertEqual(defaults.tool_exec_mode, "simulated")
        self.assertIsNone(defaults.prompt_replay_mode)
        self.assertFalse(defaults.live_grade)
        self.assertEqual(defaults.tac_shared_mode, "live")
        self.assertFalse(defaults.run_swe_baseline_pytest)
        self.assertEqual(defaults.prepare_workers, 4)

        live_args = parser.parse_args(
            [
                "--tool-exec-mode",
                "live",
                "--prompt-replay-mode",
                "override",
                "--live-grade",
                "--tac-shared-mode",
                "simulated_fallback",
                "--run-swe-baseline-pytest",
                "--prepare-workers",
                "8",
            ]
        )
        self.assertEqual(live_args.tool_exec_mode, "live")
        self.assertEqual(live_args.prompt_replay_mode, "override")
        self.assertTrue(live_args.live_grade)
        self.assertEqual(live_args.tac_shared_mode, "simulated_fallback")
        self.assertTrue(live_args.run_swe_baseline_pytest)
        self.assertEqual(live_args.prepare_workers, 8)

    def test_orchestrator_live_tool_mode_env_wrapper_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_path = root / "M0_live.csv"
            row = ArrivalRow(
                seq_id=1,
                run_task_id="seq_0001",
                offset_s=0.0,
                benchmark="tac",
                case_id="ds-sql-exercise",
                priority="normal",
                is_scored=1,
                solo_agent_s=10.0,
                deadline_s=None,
                scenario_tag="M0",
            )
            write_arrivals_csv(csv_path, [row])
            (root / "M0_live_meta.json").write_text(
                json.dumps({"scenario": "M0", "rate_per_min": 4.0, "warmup_s": 0.0, "scored_s": 60.0, "guard_s": 0.0}),
                encoding="utf-8",
            )

            captured: dict[str, Any] = {}
            fake_tac_inner = _FakeInnerPlugin("tac")
            gw_stats = {"routed_requests": 3, "exact_role_matches": 3, "fallback_matches": 0}

            def _fake_run_benchmark(run_dir: Path, **kwargs: Any) -> dict[str, Any]:
                captured["prepare_workers"] = kwargs["prepare_workers"]
                captured["env"] = {
                    k: os.environ.get(k)
                    for k in (
                        "MOE_PROMPT_REPLAY_MODE",
                        "BENCH_LIVE_TOOL_REPLAY",
                        "BENCH_GATEWAY_REPLAY_MAP",
                        "BENCH_GATEWAY_REPLAY_STATS_OUT",
                        "BENCH_SWE_SKIP_BASELINE_PYTEST",
                    )
                }
                plugin = kwargs["plugin_getter"]("tac")
                captured["plugin_obj"] = plugin
                captured["plugin_obj_cached"] = kwargs["plugin_getter"]("tac")

                (run_dir / "run-config.json").write_text("{}", encoding="utf-8")
                (run_dir / "data-path-audit.json").write_text(
                    json.dumps(_sample_data_audit(audit_mode="4-way", four_way=True, requests_vllm_http200=3, engine="sglang")),
                    encoding="utf-8",
                )
                (run_dir / "slo-evaluation.json").write_text(
                    json.dumps({"urgent": {"count": 0}, "normal": {"count": 1}}),
                    encoding="utf-8",
                )
                (run_dir / "gateway-replay-router-stats.json").write_text(
                    json.dumps(gw_stats),
                    encoding="utf-8",
                )
                tdir = run_dir.parent / "trace_bundle"
                (tdir / "WORKER_FLUSH_DONE_replay_moe").write_text(
                    json.dumps(
                        {
                            "prompt_replay_mode": "live",
                            "prompt_exact_match_count": 2,
                            "prompt_drift_count": 1,
                            "prompt_drift_details": [{"req": "r1"}],
                            "output_verified_count": 3,
                            "output_token_drift_mismatches": [],
                            "token_verified_count": 3,
                            "token_drift_mismatches": [],
                            "replay_moe_steps": 30,
                            "replay_moe_fallback_rows": 0,
                        }
                    ),
                    encoding="utf-8",
                )
                return {"service_cleanup": {"ok": True}}

            export_dir = root / "exported"
            out_json = root / "out.json"
            fake_plugins_pkg = types.SimpleNamespace(get_plugin=lambda _fam: fake_tac_inner)
            with mock.patch.dict(sys.modules, {"bench.plugins": fake_plugins_pkg}), mock.patch(
                "bench.replay.trajectory_loader.unpack_trajectories_to_replay_bundle",
                return_value={"seq_0001": {"uses_shared_tac": False, "grade_result": {"passed": True, "score": 1.0}}},
            ), mock.patch("bench.replay.orchestrator.run_benchmark", side_effect=_fake_run_benchmark):
                rc = replay_cli_main(
                    [
                        "--engine",
                        "sglang",
                        "--replay-mode",
                        "replay_moe",
                        "--arrivals-csv",
                        str(csv_path),
                        "--tool-exec-mode",
                        "live",
                        "--tac-shared-mode",
                        "simulated_fallback",
                        "--prepare-workers",
                        "6",
                        "--shm-work-dir",
                        str(root / "shm_live"),
                        "--export-dir",
                        str(export_dir),
                        "--out-json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(captured["prepare_workers"], 6)
            self.assertEqual(captured["env"]["MOE_PROMPT_REPLAY_MODE"], "live")
            self.assertEqual(captured["env"]["BENCH_LIVE_TOOL_REPLAY"], "1")
            self.assertTrue(captured["env"]["BENCH_GATEWAY_REPLAY_MAP"].endswith("gateway_replay_router.json"))
            self.assertTrue(
                captured["env"]["BENCH_GATEWAY_REPLAY_STATS_OUT"].endswith("gateway-replay-router-stats.json")
            )
            self.assertEqual(captured["env"]["BENCH_SWE_SKIP_BASELINE_PYTEST"], "1")

            # Env vars cleaned up after run completes
            self.assertIsNone(os.environ.get("BENCH_LIVE_TOOL_REPLAY"))
            self.assertIsNone(os.environ.get("BENCH_GATEWAY_REPLAY_MAP"))
            self.assertIsNone(os.environ.get("BENCH_GATEWAY_REPLAY_STATS_OUT"))

            # Cached LiveToolReplayPluginWrapper with simulated fallback plugin
            self.assertIsInstance(captured["plugin_obj"], LiveToolReplayPluginWrapper)
            self.assertIs(captured["plugin_obj"], captured["plugin_obj_cached"])
            self.assertIsInstance(captured["plugin_obj"].simulated_fallback_plugin, ScenarioReplayPlugin)

            # Summary, run-config, and exported stats JSON verified
            summary = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(summary["tool_exec_mode"], "live")
            self.assertEqual(summary["prompt_replay_mode"], "live")
            self.assertFalse(summary["live_grade"])
            self.assertEqual(summary["tac_shared_mode"], "simulated_fallback")
            self.assertEqual(summary["gateway_replay_router_stats"], gw_stats)

            rcfg = json.loads((export_dir / "run-config.json").read_text(encoding="utf-8"))
            self.assertEqual(rcfg["tool_exec_mode"], "live")
            self.assertEqual(rcfg["prompt_replay_mode"], "live")
            self.assertFalse(rcfg["live_grade"])
            self.assertEqual(rcfg["tac_shared_mode"], "simulated_fallback")
            self.assertEqual(rcfg["gateway_replay_router_stats"], gw_stats)
            self.assertTrue((export_dir / "gateway-replay-router-stats.json").is_file())

    def test_orchestrator_simulated_mode_backward_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_path = root / "M0_sim.csv"
            row = ArrivalRow(
                seq_id=1,
                run_task_id="seq_0001",
                offset_s=0.0,
                benchmark="bfcl",
                case_id="multi_turn_base_0",
                priority="normal",
                is_scored=1,
                solo_agent_s=5.0,
                deadline_s=None,
                scenario_tag="M0",
            )
            write_arrivals_csv(csv_path, [row])
            (root / "M0_sim_meta.json").write_text(
                json.dumps({"scenario": "M0", "rate_per_min": 4.0, "warmup_s": 0.0, "scored_s": 60.0, "guard_s": 0.0}),
                encoding="utf-8",
            )

            captured: dict[str, Any] = {}

            def _fake_run_benchmark(run_dir: Path, **kwargs: Any) -> dict[str, Any]:
                captured["plugin_obj"] = kwargs["plugin_getter"]("bfcl")
                captured["prompt_mode_env"] = os.environ.get("MOE_PROMPT_REPLAY_MODE")
                captured["live_tool_env"] = os.environ.get("BENCH_LIVE_TOOL_REPLAY")
                (run_dir / "run-config.json").write_text("{}", encoding="utf-8")
                (run_dir / "data-path-audit.json").write_text(
                    json.dumps(_sample_data_audit(audit_mode="3-way", four_way=True, requests_vllm_http200=2)),
                    encoding="utf-8",
                )
                (run_dir / "slo-evaluation.json").write_text(
                    json.dumps({"urgent": {"count": 0}, "normal": {"count": 1}}),
                    encoding="utf-8",
                )
                tdir = run_dir.parent / "trace_bundle"
                (tdir / "WORKER_FLUSH_DONE_replay_non_moe").write_text(
                    json.dumps({"token_drift_mismatches": [], "token_verified_count": 2, "replay_moe_fallback_rows": 0}),
                    encoding="utf-8",
                )
                return {"service_cleanup": {"ok": True}}

            out_json = root / "sim_out.json"
            with mock.patch(
                "bench.replay.trajectory_loader.unpack_trajectories_to_replay_bundle",
                return_value={"seq_0001": {}},
            ), mock.patch("bench.replay.orchestrator.run_benchmark", side_effect=_fake_run_benchmark):
                rc = replay_cli_main(
                    [
                        "--engine",
                        "sglang",
                        "--replay-mode",
                        "replay_non_moe",
                        "--arrivals-csv",
                        str(csv_path),
                        "--shm-work-dir",
                        str(root / "shm_sim"),
                        "--out-json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIsInstance(captured["plugin_obj"], ScenarioReplayPlugin)
            self.assertEqual(captured["prompt_mode_env"], "override")
            self.assertIsNone(captured["live_tool_env"])
            summary = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(summary["tool_exec_mode"], "simulated")
            self.assertEqual(summary["prompt_replay_mode"], "override")
            self.assertIsNone(summary["gateway_replay_router_stats"])


if __name__ == "__main__":
    unittest.main()
