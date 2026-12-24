from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import unittest
from unittest import mock

from bench.contracts import ArrivalRow, GatewayRequestRecord, SchedulerPolicy, TaskContext
from bench.gateway.policy import POLICY_CONFIG_ENV_VAR, NoOpPolicy, load_policy, parse_policy_config
from bench.harness.scenario_builder import write_arrivals_csv
from bench.replay.orchestrator import (
    export_replay_artifacts,
    resolve_companion_arrivals_meta,
)
from scripts.run_multi_engine_scenario_replay import build_replay_cli_parser, main as replay_cli_main


class SampleKwargsPolicy(SchedulerPolicy):
    def __init__(self, max_inflight: int = 8, urgent_boost: float = 1.0) -> None:
        self.max_inflight = max_inflight
        self.urgent_boost = urgent_boost

    async def on_task_start(self, ctx: TaskContext) -> None:
        return None

    async def before_llm_request(
        self, ctx: TaskContext, payload: dict[str, Any], headers: dict[str, str]
    ) -> tuple[dict[str, Any], dict[str, str]]:
        return payload, headers

    async def after_llm_response(self, ctx: TaskContext, record: GatewayRequestRecord) -> None:
        return None

    async def on_task_end(self, ctx: TaskContext, status: str) -> None:
        return None


class SampleDictPolicy(SchedulerPolicy):
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

    async def on_task_start(self, ctx: TaskContext) -> None:
        return None

    async def before_llm_request(
        self, ctx: TaskContext, payload: dict[str, Any], headers: dict[str, str]
    ) -> tuple[dict[str, Any], dict[str, str]]:
        return payload, headers

    async def after_llm_response(self, ctx: TaskContext, record: GatewayRequestRecord) -> None:
        return None

    async def on_task_end(self, ctx: TaskContext, status: str) -> None:
        return None


class TestL2ScriptableContracts(unittest.TestCase):
    def test_companion_arrivals_meta_discovery_and_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stem_csv = root / "M3_urgent.csv"
            stem_csv.write_text("seq_id,run_task_id\n", encoding="utf-8")
            (root / "M3_urgent_meta.json").write_text(
                json.dumps(
                    {
                        "scenario": "M3",
                        "rate_per_min": 7.5,
                        "batch_mode": "urgent",
                        "warmup_s": 90.0,
                        "scored_s": 240.0,
                        "guard_s": 60.0,
                    }
                ),
                encoding="utf-8",
            )
            (root / "arrivals_meta.json").write_text(
                json.dumps({"scenario": "M0", "warmup_s": 10.0}),
                encoding="utf-8",
            )
            meta1, path1 = resolve_companion_arrivals_meta(stem_csv)
            self.assertEqual(path1, root / "M3_urgent_meta.json")
            self.assertEqual(meta1["scenario"], "M3")
            self.assertEqual(meta1["warmup_s"], 90.0)

            generic_csv = root / "custom.csv"
            generic_csv.write_text("seq_id,run_task_id\n", encoding="utf-8")
            meta2, path2 = resolve_companion_arrivals_meta(generic_csv)
            self.assertEqual(path2, root / "arrivals_meta.json")
            self.assertEqual(meta2["scenario"], "M0")

    def test_load_policy_hyperparameter_injection(self) -> None:
        p0 = load_policy("noop", '{"alpha": 0.5}')
        self.assertIsInstance(p0, NoOpPolicy)
        self.assertEqual(getattr(p0, "policy_config"), {"alpha": 0.5})

        p_kw = load_policy(
            f"{__name__}:SampleKwargsPolicy",
            '{"max_inflight": 16, "urgent_boost": 2.5}',
        )
        self.assertIsInstance(p_kw, SampleKwargsPolicy)
        self.assertEqual(p_kw.max_inflight, 16)
        self.assertEqual(p_kw.urgent_boost, 2.5)

        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "pol.json"
            cfg_file.write_text(json.dumps({"custom_key": "ok", "threshold": 42}), encoding="utf-8")
            with mock.patch.dict(os.environ, {POLICY_CONFIG_ENV_VAR: str(cfg_file)}):
                p_dict = load_policy(f"{__name__}:SampleDictPolicy")
                self.assertIsInstance(p_dict, SampleDictPolicy)
                self.assertEqual(p_dict.cfg["threshold"], 42)
                self.assertEqual(parse_policy_config(cfg_file)["custom_key"], "ok")

    def test_export_replay_artifacts_keep_raw_traces(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            run_dir = base / "run"
            exp_no_raw = base / "exp_no_raw"
            exp_raw = base / "exp_raw"
            run_dir.mkdir()
            for f in ("arrivals.csv", "SUMMARY.md", "gpu-worker-steps.jsonl", "gateway-requests.jsonl"):
                (run_dir / f).write_text("test\n", encoding="utf-8")

            export_replay_artifacts(run_dir, exp_no_raw, keep_raw_traces=False)
            self.assertTrue((exp_no_raw / "SUMMARY.md").is_file())
            self.assertFalse((exp_no_raw / "gpu-worker-steps.jsonl").exists())
            self.assertFalse((exp_no_raw / "gateway-requests.jsonl").exists())

            export_replay_artifacts(run_dir, exp_raw, keep_raw_traces=True)
            self.assertTrue((exp_raw / "gpu-worker-steps.jsonl").is_file())
            self.assertTrue((exp_raw / "gateway-requests.jsonl").is_file())

    def test_cli_passthrough_and_lineage_recording(self) -> None:
        parser = build_replay_cli_parser()
        args = parser.parse_args(
            [
                "--engine",
                "sglang",
                "--arrivals-csv",
                "/tmp/a.csv",
                "--user",
                "alice",
                "--policy",
                f"{__name__}:SampleKwargsPolicy",
                "--policy-config",
                '{"max_inflight": 12}',
                "--max-num-seqs",
                "32",
                "--max-num-batched-tokens",
                "4096",
                "--gpu-memory-utilization",
                "0.85",
                "--extra-engine-arg=--schedule-conservativeness=0.3",
                "--extra-engine-arg=--enable-dp-attention",
                "--keep-raw-traces",
            ]
        )
        self.assertEqual(args.engine, "sglang")
        self.assertIsNone(args.scenario)
        self.assertIsNone(args.rate)
        self.assertIsNone(args.batch_mode)
        self.assertEqual(args.user, "alice")
        self.assertEqual(args.max_num_seqs, 32)
        self.assertEqual(args.max_num_batched_tokens, 4096)
        self.assertEqual(args.gpu_memory_utilization, 0.85)
        self.assertEqual(
            args.extra_engine_args,
            ["--schedule-conservativeness=0.3", "--enable-dp-attention"],
        )
        self.assertTrue(args.keep_raw_traces)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_path = root / "M6_urgent.csv"
            row = ArrivalRow(
                seq_id=1,
                run_task_id="seq_0001",
                offset_s=60.0,
                benchmark="bfcl",
                case_id="multi_turn_miss_param_150",
                priority="urgent",
                is_scored=1,
                solo_agent_s=4.2591,
                deadline_s=None,
                scenario_tag="M6:U1",
            )
            write_arrivals_csv(csv_path, [row])
            expected_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
            (root / "M6_urgent_meta.json").write_text(
                json.dumps(
                    {
                        "scenario": "M6",
                        "rate_per_min": 9.0,
                        "batch_mode": "urgent",
                        "warmup_s": 60.0,
                        "scored_s": 240.0,
                        "guard_s": 60.0,
                    }
                ),
                encoding="utf-8",
            )

            captured_kwargs: dict[str, Any] = {}

            def _fake_run_benchmark(run_dir: Path, **kwargs: Any) -> dict[str, Any]:
                captured_kwargs["run_dir"] = run_dir
                captured_kwargs.update(kwargs)
                captured_kwargs["env_policy_cfg"] = os.environ.get(POLICY_CONFIG_ENV_VAR)
                rdir: Path = run_dir
                (rdir / "run-config.json").write_text("{}", encoding="utf-8")
                (rdir / "data-path-audit.json").write_text(
                    json.dumps(
                        {
                            "audit_passed": True,
                            "audit_mode": "3-way",
                            "privacy_boundary_verified": True,
                            "three_way_id_match_http200": True,
                            "token_usage_match_http200": True,
                            "requests_vllm_http200": 3,
                            "worker_steps": 10,
                        }
                    ),
                    encoding="utf-8",
                )
                (rdir / "slo-evaluation.json").write_text(
                    json.dumps({"urgent": {"count": 1}, "normal": {"count": 0}}),
                    encoding="utf-8",
                )
                (rdir / "gpu-worker-steps.jsonl").write_text('{"step": 1}\n', encoding="utf-8")
                (rdir / "gateway-requests.jsonl").write_text('{"req": 1}\n', encoding="utf-8")
                tdir = rdir.parent / "trace_bundle"
                (tdir / "WORKER_FLUSH_DONE_replay_non_moe").write_text(
                    json.dumps({"token_drift_mismatches": [], "token_verified_count": 3, "replay_moe_fallback_rows": 0}),
                    encoding="utf-8",
                )
                return {"service_cleanup": {"ok": True}}

            export_out = root / "exported"
            out_json = root / "cli_out.json"
            with mock.patch("bench.replay.trajectory_loader.unpack_trajectories_to_replay_bundle", return_value={"seq_0001": {}}), \
                 mock.patch("bench.replay.orchestrator.run_benchmark", side_effect=_fake_run_benchmark):
                rc = replay_cli_main(
                    [
                        "--engine",
                        "sglang",
                        "--replay-mode",
                        "replay_non_moe",
                        "--arrivals-csv",
                        str(csv_path),
                        "--warmup-s",
                        "45",
                        "--user",
                        "bob",
                        "--policy",
                        f"{__name__}:SampleKwargsPolicy",
                        "--policy-config",
                        '{"max_inflight": 24}',
                        "--max-num-seqs",
                        "64",
                        "--max-num-batched-tokens",
                        "16384",
                        "--gpu-memory-utilization",
                        "0.90",
                        "--extra-engine-arg=--chunked-prefill-size=16384",
                        "--keep-raw-traces",
                        "--shm-work-dir",
                        str(root / "shm_work"),
                        "--export-dir",
                        str(export_out),
                        "--out-json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(captured_kwargs["warmup_s"], 45.0)
            self.assertEqual(captured_kwargs["guard_s"], 60.0)
            self.assertEqual(captured_kwargs["duration_s"], 45.0 + 240.0 + 60.0)
            self.assertEqual(captured_kwargs["rate_per_min"], 9.0)
            self.assertEqual(captured_kwargs["batch_mode"], "urgent")
            self.assertEqual(captured_kwargs["max_num_seqs"], 64)
            self.assertEqual(captured_kwargs["max_num_batched_tokens"], 16384)
            self.assertEqual(captured_kwargs["gpu_memory_utilization"], 0.90)
            self.assertEqual(captured_kwargs["extra_vllm_args"], ["--chunked-prefill-size=16384"])
            self.assertEqual(json.loads(captured_kwargs["env_policy_cfg"]), {"max_inflight": 24})

            summary_doc = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(summary_doc["user"], "bob")
            self.assertEqual(summary_doc["scenario"], "M6")
            self.assertEqual(summary_doc["arrivals_sha256"], expected_sha)
            self.assertEqual(summary_doc["policy_config"], {"max_inflight": 24})
            self.assertTrue((export_out / "gpu-worker-steps.jsonl").is_file())
            self.assertTrue((export_out / "gateway-requests.jsonl").is_file())
            rcfg_doc = json.loads((export_out / "run-config.json").read_text(encoding="utf-8"))
            self.assertEqual(rcfg_doc["user"], "bob")
            self.assertEqual(rcfg_doc["arrivals_sha256"], expected_sha)
            self.assertEqual(rcfg_doc["policy_config"], {"max_inflight": 24})

    def test_m5_high_rate_unscored_refill_zero_scored_duplicates(self) -> None:
        from bench.replay.scenario_v2 import build_v2_replay_arrivals

        traj_root = Path(
            "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving/trajectories_v034_qwen36_64k"
        )
        if not (traj_root / "all_646_solo_64k_summary.csv").is_file():
            self.skipTest("Shared 646 trajectory catalog not mounted")
        with tempfile.TemporaryDirectory() as td:
            out_csv = Path(td) / "m5_high.csv"
            rows, meta = build_v2_replay_arrivals("M5", rate_per_min=18.0, out_csv=out_csv, seed=42, traj_root=traj_root)
            scored_keys = [(r.benchmark, r.case_id) for r in rows if r.is_scored == 1]
            self.assertEqual(len(scored_keys), len(set(scored_keys)))
            self.assertGreater(meta["total_arrivals"], 100)


    def test_vllm_runtime_double_stage_readonly_source(self) -> None:
        from bench.probes import vllm_runtime

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stock_dir = root / "stock"
            overlay_dir = root / "overlay"
            sub_dir = stock_dir / "nested"
            sub_dir.mkdir(parents=True)
            overlay_dir.mkdir(parents=True)

            (stock_dir / "helper.py").write_text("X = 1\n", encoding="utf-8")
            (sub_dir / "sub.py").write_text("Y = 2\n", encoding="utf-8")
            (overlay_dir / "serving_batch_worker.py").write_text("WORKER = 1\n", encoding="utf-8")
            (overlay_dir / "serving_probe.py").write_text("PROBE = 1\n", encoding="utf-8")

            # Simulate chmod -R a-w on L1 repo directories & files
            for p in (stock_dir / "helper.py", sub_dir / "sub.py", overlay_dir / "serving_batch_worker.py", overlay_dir / "serving_probe.py"):
                os.chmod(p, 0o444)
            os.chmod(sub_dir, 0o555)
            os.chmod(stock_dir, 0o555)
            os.chmod(overlay_dir, 0o555)

            target_dir = root / "staged_wf_v3"
            try:
                with mock.patch.object(vllm_runtime, "STOCK_WAVEFORM_DIR", stock_dir), \
                     mock.patch.object(vllm_runtime, "V3_OVERLAY_DIR", overlay_dir):
                    # First staging call
                    out1 = vllm_runtime.stage_vllm_waveform_v3_dir(target_dir)
                    self.assertEqual(out1, target_dir)
                    self.assertEqual((target_dir / "serving_batch_worker.py").stat().st_mode & 0o777, 0o644)
                    # Second staging call onto the exact same directory must NOT raise PermissionError
                    out2 = vllm_runtime.stage_vllm_waveform_v3_dir(target_dir)
                    self.assertEqual(out2, target_dir)
                    self.assertEqual((target_dir / "nested" / "sub.py").read_text(encoding="utf-8"), "Y = 2\n")
                    self.assertEqual((target_dir / "serving_probe.py").read_text(encoding="utf-8"), "PROBE = 1\n")
            finally:
                for p in (stock_dir, sub_dir, overlay_dir):
                    os.chmod(p, 0o755)
                for p in (stock_dir / "helper.py", sub_dir / "sub.py", overlay_dir / "serving_batch_worker.py", overlay_dir / "serving_probe.py"):
                    os.chmod(p, 0o644)

    def test_python_l1_lock_guard_enforcement(self) -> None:
        from bench.harness.lock_guard import verify_cluster_execution_lock

        with tempfile.TemporaryDirectory() as td:
            locks_dir = Path(td) / "locks"
            locks_dir.mkdir()

            # 1) Off-cluster host is bypassed cleanly
            res_off = verify_cluster_execution_lock(locks_dir=locks_dir, hostname="dev-workstation", pid=100, env={})
            self.assertFalse(res_off["enforced"])

            # 2) Excluded 8-GPU node nscc4 is strictly blocked
            with self.assertRaises(RuntimeError) as ctx_nscc4:
                verify_cluster_execution_lock(locks_dir=locks_dir, hostname="deeplearni-4125031-pvm4k", pid=100, env={})
            self.assertIn("nscc4", str(ctx_nscc4.exception))

            # 3) Bare execution without NODE_nscc3.lock is blocked
            with self.assertRaises(RuntimeError) as ctx_nolock:
                verify_cluster_execution_lock(
                    locks_dir=locks_dir,
                    hostname="deeplearni-12122927-56kph",
                    pid=200,
                    ancestor_pids={200, 150},
                    env={"BENCH_USER": "alice"},
                )
            self.assertIn("NODE_nscc3.lock", str(ctx_nolock.exception))

            # 4) Foreign NODE_nscc3.lock (non-ancestor PID) is blocked
            nlock = locks_dir / "NODE_nscc3.lock"
            nlock.mkdir()
            (nlock / "meta.env").write_text('LOCK_USER="bob"\nLOCK_PID="999"\n', encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx_foreign:
                verify_cluster_execution_lock(
                    locks_dir=locks_dir,
                    hostname="deeplearni-12122927-56kph",
                    pid=200,
                    ancestor_pids={200, 150},
                    env={"BENCH_USER": "alice"},
                )
            self.assertIn("NOT an ancestor", str(ctx_foreign.exception))

            # 5) Foreign EDIT.lock blocks even if NODE lock matches ancestor
            (nlock / "meta.env").write_text('LOCK_USER="alice"\nLOCK_PID="150"\n', encoding="utf-8")
            elock = locks_dir / "EDIT.lock"
            elock.mkdir()
            (elock / "meta.env").write_text('LOCK_USER="maintainer"\nLOCK_REASON="upgrade"\n', encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx_edit:
                verify_cluster_execution_lock(
                    locks_dir=locks_dir,
                    hostname="deeplearni-12122927-56kph",
                    pid=200,
                    ancestor_pids={200, 150},
                    env={"BENCH_USER": "alice"},
                )
            self.assertIn("EDIT.lock", str(ctx_edit.exception))

            # 6) Valid EDIT-owner smoke test passes
            (nlock / "meta.env").write_text('LOCK_USER="maintainer"\nLOCK_PID="150"\n', encoding="utf-8")
            res_smoke = verify_cluster_execution_lock(
                locks_dir=locks_dir,
                hostname="deeplearni-12122927-56kph",
                pid=200,
                ancestor_pids={200, 150},
                env={"BENCH_USER": "maintainer"},
            )
            self.assertTrue(res_smoke["enforced"])
            self.assertEqual(res_smoke["lock_user"], "maintainer")

            # 7) Normal valid benchctl run (no EDIT.lock, ancestor LOCK_PID matches) passes
            (elock / "meta.env").unlink()
            elock.rmdir()
            (nlock / "meta.env").write_text('LOCK_USER="alice"\nLOCK_PID="150"\n', encoding="utf-8")
            res_ok = verify_cluster_execution_lock(
                locks_dir=locks_dir,
                hostname="deeplearni-12122927-56kph",
                pid=200,
                ancestor_pids={200, 150},
                env={"BENCH_USER": "alice"},
            )
            self.assertTrue(res_ok["enforced"])
            self.assertEqual(res_ok["node"], "nscc3")
            self.assertEqual(res_ok["lock_pid"], 150)

if __name__ == "__main__":
    unittest.main()
