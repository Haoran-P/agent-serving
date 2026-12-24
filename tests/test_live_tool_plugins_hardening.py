"""Unit tests for 6-family live-tool replay & TAC/Plane hardening (Engineer 3)."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_BUNDLE_DIR = REPO_ROOT / "external_glue/tac/worker_bundle"
if str(WORKER_BUNDLE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_BUNDLE_DIR))

import plane_tools  # noqa: E402
from bench.plugins import _tac_services  # noqa: E402
from bench.plugins.hotpotqa_plugin import _HOTPOT_ONLINE_RUNNER  # noqa: E402
from bench.plugins.swe_plugin import (  # noqa: E402
    _SWE_STAGE_SCRIPT,
    _compute_swe_token_budget,
    _should_skip_baseline_pytest,
)


class TestPlaneReplayUuidRewriter(unittest.TestCase):
    """Verify PlaneReplayUuidRewriter cascade rewriting, learning, and no-op safety."""

    def test_noop_when_env_unset_or_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evidence = Path(tmp) / "evidence.jsonl"
            ep = {"port": 28091, "workspace": "tac", "token": "tok-1"}
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("BENCH_TAC_PLANE_UUID_ORACLE", None)
                self.assertIsNone(plane_tools.PlaneReplayUuidRewriter.from_env())
                pt = plane_tools.PlaneTools(ep, evidence)
                self.assertIsNone(pt.uuid_rewriter)

            missing = str(Path(tmp) / "does_not_exist.json")
            with mock.patch.dict(os.environ, {"BENCH_TAC_PLANE_UUID_ORACLE": missing}):
                self.assertIsNone(plane_tools.PlaneReplayUuidRewriter.from_env())
                pt2 = plane_tools.PlaneTools(ep, evidence)
                self.assertIsNone(pt2.uuid_rewriter)

    def test_pm_assign_issues_full_uuid_cascade_and_stats(self) -> None:
        rec_existing_proj = "f04e5c07-8fa2-4eaf-a35b-5cacf3f1d025"
        rec_proj = "303ba1de-fedd-4500-b54f-359f80233a4b"
        live_proj = "aaaaaaaa-1111-4222-8333-bbbbbbbbbbbb"

        rec_state_backlog = "42289306-5709-415d-951f-fe22b2a869e0"
        live_state_backlog = "11111111-2222-4333-8444-555555555555"
        rec_state_todo = "2adba413-2619-444b-b792-163a570349d1"
        live_state_todo = "66666666-7777-4888-8999-aaaaaaaaaaaa"

        rec_issue = "2a28cd74-9358-4840-a1ca-1e433c29ebf8"
        live_issue = "cccccccc-dddd-4eee-8fff-1234567890ab"

        rec_cycle = "47d00cb0-096b-4184-be07-1639689601ac"
        live_cycle = "99999999-8888-4777-8666-555544443333"

        seed_member = "8e15a7e6-635a-4ca9-a273-eb1c7a692c23"
        rec_membership = "21a6b9a7-3a79-4230-951d-c5a596796f07"
        live_membership = "77777777-6666-4555-8444-333322221111"

        oracle_payload = {
            "plane_calls": [
                {
                    "seq": 1,
                    "method": "GET",
                    "path": "projects",
                    "recorded_response_json": [
                        {"id": rec_existing_proj, "name": "JanusGraph", "identifier": "JANUS"}
                    ],
                },
                {
                    "seq": 2,
                    "method": "POST",
                    "path": "projects/",
                    "recorded_response_json": {
                        "id": rec_proj,
                        "name": "Backend Development",
                        "identifier": "BACKEND",
                    },
                    "recorded_uuids": [rec_proj],
                },
                {
                    "seq": 3,
                    "method": "POST",
                    "path": f"projects/{rec_proj}/members",
                    "recorded_response_json": [
                        {"id": rec_membership, "role": 15, "member": seed_member, "project": rec_proj}
                    ],
                },
                {
                    "seq": 4,
                    "method": "GET",
                    "path": f"projects/{rec_proj}/states",
                    "recorded_response_json": {
                        "results": [
                            {"id": rec_state_backlog, "name": "Backlog", "group": "backlog"},
                            {"id": rec_state_todo, "name": "Todo", "group": "unstarted"},
                        ]
                    },
                },
                {
                    "seq": 5,
                    "method": "POST",
                    "path": f"projects/{rec_proj}/issues/",
                    "recorded_response_json": {
                        "id": rec_issue,
                        "name": "Implement new navigation bar for the frontend",
                        "project": rec_proj,
                        "state": rec_state_todo,
                    },
                },
                {
                    "seq": 6,
                    "method": "POST",
                    "path": f"projects/{rec_proj}/cycles/",
                    "recorded_response_json": {
                        "id": rec_cycle,
                        "name": "Sprint 1",
                        "project": rec_proj,
                    },
                },
                {
                    "seq": 7,
                    "method": "PATCH",
                    "path": f"projects/{rec_proj}/issues/{rec_issue}/",
                    "recorded_response_json": {
                        "id": rec_issue,
                        "project": rec_proj,
                        "state": rec_state_backlog,
                    },
                },
                {
                    "seq": 8,
                    "method": "POST",
                    "path": f"projects/{rec_proj}/cycles/{rec_cycle}/cycle-issues",
                    "recorded_response_json": [
                        {"id": "00000001-0002-4003-8004-000000000005", "issue": rec_issue, "cycle": rec_cycle}
                    ],
                },
            ]
        }

        with tempfile.TemporaryDirectory() as tmp:
            oracle_path = Path(tmp) / "tac_plane_uuid_oracle.json"
            oracle_path.write_text(json.dumps(oracle_payload), encoding="utf-8")
            evidence = Path(tmp) / "evidence.jsonl"

            captured_http: list[tuple[str, str, dict | None]] = []

            def fake_http(self_pt, method, port, target, headers, body=None, opener=None):
                parsed_body = json.loads(body.decode("utf-8")) if body else None
                captured_http.append((method, target, parsed_body))

                if method == "GET" and target == "/api/v1/workspaces/tac/projects/":
                    return 200, json.dumps(
                        {"results": [{"id": rec_existing_proj, "name": "JanusGraph", "identifier": "JANUS"}]}
                    ).encode()
                if method == "POST" and target == "/api/v1/workspaces/tac/projects/":
                    return 201, json.dumps(
                        {"id": live_proj, "name": "Backend Development", "identifier": "BACKEND"}
                    ).encode()
                if method == "POST" and target == f"/api/workspaces/tac/projects/{live_proj}/members/":
                    return 201, json.dumps(
                        [{"id": live_membership, "role": 15, "member": seed_member, "project": live_proj}]
                    ).encode()
                if method == "POST" and target == f"/api/v1/workspaces/tac/projects/{live_proj}/issues/":
                    if parsed_body and parsed_body.get("state") == "6bba8f73-3c9b-4a44-a4b7-0c8e3e3e3e3e":
                        return 400, json.dumps({"state": ["Invalid pk"]}).encode()
                    self.assertEqual(parsed_body["state"], live_state_todo)
                    return 201, json.dumps(
                        {
                            "id": live_issue,
                            "name": parsed_body["name"],
                            "project": live_proj,
                            "state": live_state_todo,
                        }
                    ).encode()
                if method == "GET" and target == f"/api/v1/workspaces/tac/projects/{live_proj}/states/":
                    # Return states in REVERSED order to verify semantic-key alignment!
                    return 200, json.dumps(
                        {
                            "results": [
                                {"id": live_state_todo, "name": "Todo", "group": "unstarted"},
                                {"id": live_state_backlog, "name": "Backlog", "group": "backlog"},
                            ]
                        }
                    ).encode()
                if method == "POST" and target == f"/api/v1/workspaces/tac/projects/{live_proj}/cycles/":
                    return 201, json.dumps({"id": live_cycle, "name": "Sprint 1", "project": live_proj}).encode()
                if method == "PATCH" and target == f"/api/v1/workspaces/tac/projects/{live_proj}/issues/{live_issue}/":
                    self.assertEqual(parsed_body["state"], live_state_backlog)
                    return 200, json.dumps(
                        {"id": live_issue, "project": live_proj, "state": live_state_backlog}
                    ).encode()
                if (
                    method == "POST"
                    and target == f"/api/v1/workspaces/tac/projects/{live_proj}/cycles/{live_cycle}/cycle-issues/"
                ):
                    self.assertEqual(parsed_body, {"issues": [live_issue]})
                    return 201, json.dumps(
                        [{"id": "90000001-0002-4003-8004-000000000005", "issue": live_issue, "cycle": live_cycle}]
                    ).encode()
                raise AssertionError(f"Unexpected HTTP call: {method} {target} body={parsed_body}")

            ep = {"port": 28091, "workspace": "tac", "token": "tok-1", "native_app_session": True}
            with mock.patch.dict(os.environ, {"BENCH_TAC_PLANE_UUID_ORACLE": str(oracle_path)}):
                pt = plane_tools.PlaneTools(ep, evidence)
                self.assertIsNotNone(pt.uuid_rewriter)
                pt.app_opener = object()
                pt.csrf_token = "csrf-tok"

                with mock.patch.object(plane_tools.PlaneTools, "_http", fake_http):
                    # Turn 1: list existing projects (deterministic -> no bogus map)
                    projs = pt.plane_list_projects()
                    self.assertEqual(projs[0]["id"], rec_existing_proj)
                    self.assertEqual(pt.uuid_rewriter.uuid_map, {})

                    # Turn 2: POST projects/ -> learns rec_proj -> live_proj
                    created_proj = pt.plane_request(
                        "POST", "projects/", body={"name": "Backend Development", "identifier": "BACKEND"}
                    )
                    self.assertEqual(created_proj["id"], live_proj)
                    self.assertEqual(pt.uuid_rewriter.uuid_map[rec_proj], live_proj)

                    # Turn 2b: plane_add_project_members uses _app_call -> must rewrite rec_proj!
                    pt.plane_add_project_members(rec_proj, [seed_member])
                    self.assertEqual(captured_http[-1][1], f"/api/workspaces/tac/projects/{live_proj}/members/")

                    # Turn 2c: HTTP 400 error call -> rewrites project UUID, does NOT consume 2xx issue entry
                    with self.assertRaises(ValueError):
                        pt.plane_request(
                            "POST",
                            f"projects/{rec_proj}/issues/",
                            body={
                                "name": "Bad state attempt",
                                "state": "6bba8f73-3c9b-4a44-a4b7-0c8e3e3e3e3e",
                            },
                        )

                    # Turn 2d: list project states -> learns both state UUIDs despite reversed order!
                    pt.plane_list_project_records(rec_proj, "states")
                    self.assertEqual(pt.uuid_rewriter.uuid_map[rec_state_todo], live_state_todo)
                    self.assertEqual(pt.uuid_rewriter.uuid_map[rec_state_backlog], live_state_backlog)

                    # Turn 3: POST projects/{rec_proj}/issues/ -> rewrites project URL & state body, learns live_issue!
                    created_issue = pt.plane_request(
                        "POST",
                        f"projects/{rec_proj}/issues/",
                        body={
                            "name": "Implement new navigation bar for the frontend",
                            "state": rec_state_todo,
                            "assignees": [seed_member],
                        },
                    )
                    self.assertEqual(created_issue["id"], live_issue)
                    self.assertEqual(pt.uuid_rewriter.uuid_map[rec_issue], live_issue)

                    # Turn 3b: POST cycle -> learns rec_cycle -> live_cycle
                    pt.plane_request("POST", f"projects/{rec_proj}/cycles/", body={"name": "Sprint 1"})
                    self.assertEqual(pt.uuid_rewriter.uuid_map[rec_cycle], live_cycle)

                    # Turn 4: PATCH projects/{rec_proj}/issues/{rec_issue}/ -> rewrites BOTH URL UUIDs + body state!
                    pt.plane_request(
                        "PATCH",
                        f"projects/{rec_proj}/issues/{rec_issue}/",
                        body={"state": rec_state_backlog},
                    )
                    self.assertEqual(
                        captured_http[-1][1],
                        f"/api/v1/workspaces/tac/projects/{live_proj}/issues/{live_issue}/",
                    )

                    # Turn 5: POST cycle-issues with nested list of recorded issue UUIDs
                    pt.plane_request(
                        "POST",
                        f"projects/{rec_proj}/cycles/{rec_cycle}/cycle-issues",
                        body={"issues": [rec_issue]},
                    )

                    # Verify browser URL rewriting helper too
                    rewritten_url = pt.uuid_rewriter.rewrite_url(
                        f"http://the-agent-company.com:8091/tac/projects/{rec_proj}/issues/{rec_issue}/"
                    )
                    self.assertEqual(
                        rewritten_url,
                        f"http://the-agent-company.com:8091/tac/projects/{live_proj}/issues/{live_issue}/",
                    )

            stats_file = Path(tmp) / "plane_uuid_rewrite_stats.json"
            self.assertTrue(stats_file.is_file())
            stats = json.loads(stats_file.read_text(encoding="utf-8"))
            self.assertGreaterEqual(stats["rewritten_requests"], 6)
            self.assertGreaterEqual(stats["learned_uuid_mappings"], 5)
            self.assertEqual(stats["uuid_map"][rec_proj], live_proj)
            self.assertEqual(stats["uuid_map"][rec_issue], live_issue)

    def test_recorded_uuids_dict_fallback(self) -> None:
        rec_id = "10101010-2020-4030-8040-505050505050"
        live_id = "90909090-8080-4070-8060-505050505050"
        with tempfile.TemporaryDirectory() as tmp:
            oracle_path = Path(tmp) / "oracle.json"
            oracle_path.write_text(
                json.dumps(
                    {
                        "plane_calls": [
                            {
                                "seq": 1,
                                "method": "POST",
                                "path": "projects/",
                                "recorded_response_json": None,
                                "recorded_uuids": {"id": rec_id},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            rw = plane_tools.PlaneReplayUuidRewriter(oracle_path)
            learned = rw.observe_response("POST", "projects/", 201, {"id": live_id})
            self.assertEqual(learned, {rec_id: live_id})
            new_path, _, _ = rw.rewrite_request("GET", f"projects/{rec_id}/issues/")
            self.assertEqual(new_path, f"projects/{live_id}/issues/")


class TestTacServicesHardening(unittest.TestCase):
    """Verify /dev/shm/tac_t snapshot cleanup and Plane UUID oracle env propagation."""

    def test_stop_slot_services_cleans_shm_tac_t_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            fake_shm_tac_t = tmp_root / "shm_tac_t"
            fake_shm_tac_t.mkdir()

            oc_snap = fake_shm_tac_t / "tac-qwen-owncloud.mixed.abcd1234"
            rc_snap = fake_shm_tac_t / "tac-rocketchat-five.retry70.efgh5678"
            unsafe_snap = tmp_root / "outside_dir" / "tac-should-not-delete"
            for d in (oc_snap, rc_snap, unsafe_snap):
                d.mkdir(parents=True)
                (d / "marker.txt").write_text("data", encoding="utf-8")

            workdir = tmp_root / "seq_99"
            (workdir / "slot/services/owncloud").mkdir(parents=True)
            (workdir / "slot/services/rocket/rocket-runtime").mkdir(parents=True)
            (workdir / "slot/services/owncloud/temporary-path.txt").write_text(f"{oc_snap}\n", encoding="utf-8")
            (workdir / "slot/services/rocket/rocket-runtime/temporary-path.txt").write_text(
                f"{rc_snap}\n", encoding="utf-8"
            )

            with (
                mock.patch.object(_tac_services, "_TAC_SLOT_SHM_TMP_DIR", fake_shm_tac_t),
                mock.patch.object(_tac_services, "_terminate_slot_daemons_only", return_value={"owncloud": True}),
                mock.patch.object(_tac_services, "_kill_processes_by_uid", return_value=0),
                mock.patch.object(_tac_services, "release_tac_uid"),
                mock.patch.object(_tac_services, "release_tac_slot_ports"),
                mock.patch.object(_tac_services, "_release_live_slot"),
            ):
                res = _tac_services.stop_slot_services(workdir)

            self.assertFalse(oc_snap.exists())
            self.assertFalse(rc_snap.exists())
            self.assertTrue(unsafe_snap.exists())
            self.assertIn(str(oc_snap), res["released_snapshots"])
            self.assertIn(str(rc_snap), res["released_snapshots"])

    def test_stop_slot_services_recognizes_literal_dev_shm_tac_t_parent(self) -> None:
        src = (REPO_ROOT / "bench/plugins/_tac_services.py").read_text(encoding="utf-8")
        self.assertIn('Path("/dev/shm/tac_t")', src)

    def test_plane_uuid_oracle_resolution_and_stage_subprocess_propagation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp) / "task_wdir"
            wdir.mkdir()
            env_oracle = Path(tmp) / "env_oracle.json"
            env_oracle.write_text('{"plane_calls": []}', encoding="utf-8")

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("BENCH_TAC_PLANE_UUID_ORACLE", None)
                self.assertIsNone(_tac_services._resolve_plane_uuid_oracle_path(wdir))

            with mock.patch.dict(os.environ, {"BENCH_TAC_PLANE_UUID_ORACLE": str(env_oracle)}):
                self.assertEqual(_tac_services._resolve_plane_uuid_oracle_path(wdir), str(env_oracle.resolve()))

                # Per-workdir file takes precedence over global env var
                local_oracle = wdir / "tac_plane_uuid_oracle.json"
                local_oracle.write_text('{"plane_calls": []}', encoding="utf-8")
                self.assertEqual(_tac_services._resolve_plane_uuid_oracle_path(wdir), str(local_oracle.resolve()))

            # Verify _run_stage_subprocess propagates for action=="online" and strips for action=="prepare"
            workers_dir = Path(tmp) / "workers"
            workers_dir.mkdir()
            captured_envs: list[dict[str, str]] = []

            class DummyProc:
                args = ["python"]
                returncode = 0

                def __init__(self, *a, **kw):
                    captured_envs.append(dict(kw.get("env") or {}))

                def wait(self, timeout=None):
                    return 0

            with (
                mock.patch.dict(os.environ, {"BENCH_TAC_PLANE_UUID_ORACLE": str(env_oracle)}),
                mock.patch.object(_tac_services.subprocess, "Popen", DummyProc),
            ):
                _tac_services._run_stage_subprocess(
                    workers_dir,
                    {"action": "prepare"},
                    Path(tmp) / "prep.log",
                    timeout_s=10.0,
                )
                _tac_services._run_stage_subprocess(
                    workers_dir,
                    {"action": "online"},
                    Path(tmp) / "online.log",
                    timeout_s=10.0,
                    env_extra={"BENCH_TAC_PLANE_UUID_ORACLE": str(local_oracle)},
                )

            self.assertNotIn("BENCH_TAC_PLANE_UUID_ORACLE", captured_envs[0])
            self.assertEqual(captured_envs[1]["BENCH_TAC_PLANE_UUID_ORACLE"], str(local_oracle))



    def test_projected_members_and_static_seed_uuids_never_corrupt_uuid_map(self) -> None:
        """Regression: plane_list_workspace_members raw membership PK must never overwrite static user UUIDs."""
        import json
        import os
        import tempfile
        from unittest.mock import patch

        user_uuid_1 = "c8c76e66-f8b2-4b58-9a9c-d779b60b8d15"
        user_uuid_2 = "2148bd98-f9e6-4637-848b-62bc6a63b675"
        membership_pk_1 = "11111111-2222-4333-8444-555555555551"
        membership_pk_2 = "11111111-2222-4333-8444-555555555552"
        rec_proj_uuid = "303ba1de-fedd-4500-b54f-359f80233a4b"
        live_proj_uuid = "feb86a35-1111-4222-8333-444444444444"

        oracle = {
            "plane_calls": [
                {
                    "seq": 1,
                    "tool_name": "plane_list_workspace_members",
                    "method": "GET",
                    "path": "members",
                    "status": 200,
                    "recorded_response_json": [
                        {"id": user_uuid_1, "display_name": "emma.lewis"},
                        {"id": user_uuid_2, "display_name": "alex.turner"},
                    ],
                },
                {
                    "seq": 2,
                    "tool_name": "plane_request",
                    "method": "POST",
                    "path": "projects/",
                    "status": 200,
                    "recorded_response_json": {"id": rec_proj_uuid, "name": "Backend Development"},
                },
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            op = Path(td) / "tac_plane_uuid_oracle.json"
            op.write_text(json.dumps(oracle), encoding="utf-8")
            with patch.dict(os.environ, {"BENCH_TAC_PLANE_UUID_ORACLE": str(op)}):
                pt_inst = plane_tools.PlaneTools(
                    {"port": 18880, "workspace": "tac", "token": "tok", "native_app_session": True},
                    Path(td) / "ev.jsonl",
                )
                raw_members = [
                    {"id": membership_pk_1, "is_active": True, "member": {"id": user_uuid_1, "display_name": "emma.lewis"}},
                    {"id": membership_pk_2, "is_active": True, "member": {"id": user_uuid_2, "display_name": "alex.turner"}},
                ]
                with patch.object(pt_inst, "_app_call", return_value=raw_members) as mock_app:
                    out = pt_inst.plane_list_workspace_members()
                self.assertEqual([m["id"] for m in out], [user_uuid_1, user_uuid_2])
                self.assertEqual(mock_app.call_args.kwargs.get("_observe_oracle"), False)
                self.assertEqual(pt_inst.uuid_rewriter.uuid_map, {})
                # Even if observe_response saw raw_members directly, live_all_uuids guard protects static user UUIDs!
                pt_inst.uuid_rewriter.observe_response("POST", "projects", 201, {"id": live_proj_uuid, "name": "Backend Development"})
                self.assertEqual(pt_inst.uuid_rewriter.uuid_map, {rec_proj_uuid: live_proj_uuid})
                new_path, _, new_body = pt_inst.uuid_rewriter.rewrite_request(
                    "POST", f"projects/{rec_proj_uuid}/members", None,
                    {"members": [{"member_id": user_uuid_1, "role": 15}]},
                )
                self.assertEqual(new_path, f"projects/{live_proj_uuid}/members")
                self.assertEqual(new_body["members"][0]["member_id"], user_uuid_1)


class TestSwePluginHardening(unittest.TestCase):
    """Verify SWE skip-baseline-pytest and live-tool-replay token budget clamping."""

    def test_skip_baseline_pytest_env_flag_parsing(self) -> None:
        self.assertFalse(_should_skip_baseline_pytest({}))
        self.assertFalse(_should_skip_baseline_pytest({"BENCH_SWE_SKIP_BASELINE_PYTEST": "0"}))
        self.assertFalse(_should_skip_baseline_pytest({"BENCH_SWE_SKIP_BASELINE_PYTEST": "false"}))
        for truthy in ("1", "true", "TRUE", "yes", " Yes "):
            self.assertTrue(_should_skip_baseline_pytest({"BENCH_SWE_SKIP_BASELINE_PYTEST": truthy}))

    def test_do_prepare_skips_only_slow_baseline_pytest_when_enabled(self) -> None:
        compile(_SWE_STAGE_SCRIPT, "<_SWE_STAGE_SCRIPT>", "exec")
        self.assertIn("BENCH_SWE_SKIP_BASELINE_PYTEST", _SWE_STAGE_SCRIPT)
        self.assertIn('"baseline_pytest_skipped": True', _SWE_STAGE_SCRIPT)

        # Extract do_prepare function from _SWE_STAGE_SCRIPT and run it in an isolated namespace
        tree = ast.parse(_SWE_STAGE_SCRIPT)
        do_prep_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "do_prepare"
        )
        fn_mod = ast.Module(body=[do_prep_node], type_ignores=[])
        ast.fix_missing_locations(fn_mod)

        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp)
            calls: list[str] = []

            class StubEnv:
                def setup(self):
                    calls.append("setup")

                def execute(self, cmd):
                    calls.append(f"execute:{cmd}")
                    return {"returncode": 1, "output": "54321\nPermissionError: blocked\n"}

                def reset(self):
                    calls.append("reset")

            def fail_eval(*_a, **_kw):
                raise AssertionError("run_swebench_eval MUST NOT be called when skip_baseline_pytest=True")

            def fake_atomic_write(path: Path, payload: dict) -> None:
                path.write_text(json.dumps(payload), encoding="utf-8")

            class FakeSocket:
                connect = None

            class FakeSocketMod:
                socket = FakeSocket

            ns = {
                "socket": FakeSocketMod,
                "Environment": StubEnv,
                "emit_event": lambda *a, **kw: calls.append(f"event:{a[0]}:{a[1]}"),
                "UID": 54321,
                "CONFIG": {"skip_baseline_pytest": True},
                "os": os,
                "CASE_DIR": case_dir,
                "_atomic_write": fake_atomic_write,
                "run_swebench_eval": fail_eval,
            }
            exec(compile(fn_mod, "<do_prepare>", "exec"), ns)
            ns["do_prepare"]()

            self.assertIn("setup", calls)
            self.assertTrue(any(c.startswith("execute:id -u;") for c in calls))
            self.assertNotIn("reset", calls)

            baseline_doc = json.loads((case_dir / "prepare-baseline.json").read_text(encoding="utf-8"))
            self.assertEqual(
                baseline_doc,
                {
                    "uid_verified": 54321,
                    "socket_blocked": True,
                    "baseline_pytest_skipped": True,
                    "baseline_patch_applied": False,
                    "pass_to_pass_failures": 0,
                    "fail_to_pass_failures": 0,
                },
            )

    def test_swe_live_tool_replay_token_budget_clamping(self) -> None:
        # Normal mode: unchanged strict threshold (<512 fails)
        self.assertEqual(_compute_swe_token_budget(1000, 65536, live_tool_replay=False), 8192)
        self.assertEqual(_compute_swe_token_budget(64960, 65536, live_tool_replay=False), 512)
        self.assertIsNone(_compute_swe_token_budget(64961, 65536, live_tool_replay=False))

        # Live tool replay mode: clamps instead of premature ContextLengthExceeded
        self.assertEqual(_compute_swe_token_budget(65000, 65536, live_tool_replay=True), 520)
        self.assertEqual(_compute_swe_token_budget(65480, 65536, live_tool_replay=True), 40)
        self.assertEqual(_compute_swe_token_budget(65519, 65536, live_tool_replay=True), 1)
        # Only fails when max_model_len - count <= 16
        self.assertIsNone(_compute_swe_token_budget(65520, 65536, live_tool_replay=True))
        self.assertIsNone(_compute_swe_token_budget(65536, 65536, live_tool_replay=True))

        # Confirm embedded stage script mirrors the exact env var & clamping logic
        self.assertIn("BENCH_LIVE_TOOL_REPLAY", _SWE_STAGE_SCRIPT)
        self.assertIn("65536 - count - 64", _SWE_STAGE_SCRIPT)
        self.assertIn("budget = eff_rem - 16", _SWE_STAGE_SCRIPT)
        self.assertNotIn("max(64, eff_rem - 16)", _SWE_STAGE_SCRIPT)


class TestHotpotqaResolveModelRaceFix(unittest.TestCase):
    """Verify resolve_model_id() is awaited before asyncio.gather in _run_oracle_free_lats."""

    def test_ast_resolve_model_id_precedes_loop_and_gather(self) -> None:
        tree = ast.parse(_HOTPOT_ONLINE_RUNNER)
        lats_fn = next(
            n
            for n in tree.body
            if isinstance(n, ast.AsyncFunctionDef) and n.name == "_run_oracle_free_lats"
        )

        resolve_lines: list[int] = []
        for stmt in lats_fn.body:
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Await)
                and isinstance(stmt.value.value, ast.Call)
                and isinstance(stmt.value.value.func, ast.Attribute)
                and stmt.value.value.func.attr == "resolve_model_id"
            ):
                resolve_lines.append(stmt.lineno)

        self.assertTrue(resolve_lines, "Expected top-level `await gw.resolve_model_id()` in _run_oracle_free_lats")
        first_resolve = min(resolve_lines)

        gather_lines: list[int] = []
        for node in ast.walk(lats_fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "gather"
            ):
                gather_lines.append(node.lineno)
        self.assertTrue(gather_lines, "Expected asyncio.gather calls in _run_oracle_free_lats")
        self.assertLess(first_resolve, min(gather_lines))

        first_for_line = min(
            stmt.lineno for stmt in lats_fn.body if isinstance(stmt, ast.For)
        )
        self.assertLess(first_resolve, first_for_line)


class TestMountTacSeedsScript(unittest.TestCase):
    """Verify scripts/mount_tac_seeds.sh status, dry-run, and /dev/shm-only safety."""

    SCRIPT = REPO_ROOT / "scripts/mount_tac_seeds.sh"

    def test_script_executable_and_no_bare_df(self) -> None:
        self.assertTrue(self.SCRIPT.is_file())
        self.assertTrue(os.access(self.SCRIPT, os.X_OK), "scripts/mount_tac_seeds.sh must be executable")
        text = self.SCRIPT.read_text(encoding="utf-8")
        # Ensure every `df` invocation passes explicit path(s) (never bare `df -h`)
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            self.assertIsNone(re.search(r"\bdf\s+-[a-zA-Z]+\s*($|[;|&])", stripped), f"Bare df found: {line}")

    def test_status_exits_zero(self) -> None:
        proc = subprocess.run(
            [str(self.SCRIPT), "status"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("isolated", proc.stdout)
        self.assertIn("plane", proc.stdout)
        self.assertIn("gitlab", proc.stdout)
        self.assertIn("/dev/shm", proc.stdout)

    def test_dry_run_non_shm_runtime_stages_into_dev_shm_with_symlinks(self) -> None:
        env = {
            **os.environ,
            "BENCH_FAST_SEEDS_ROOT": "/var/tmp/non_shm_unit_test_seeds",
            "BENCH_SHM_TAC_SEEDS": "/dev/shm/unit_test_tac_seeds_dryrun",
        }
        proc = subprocess.run(
            [str(self.SCRIPT), "--dry-run", "isolated"],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("symlink_mode=1", proc.stdout)
        self.assertIn("/dev/shm/unit_test_tac_seeds_dryrun", proc.stdout)
        self.assertIn("[DRY-RUN]", proc.stdout)
        self.assertFalse(Path("/var/tmp/non_shm_unit_test_seeds").exists())
        self.assertFalse(Path("/dev/shm/unit_test_tac_seeds_dryrun").exists())



class TestBfclAdapterTimeoutAndRetries(unittest.TestCase):
    """Verify external_glue/bfcl/adapter.py defaults (600s timeout, 0 retries) and env overrides."""

    def test_client_kwargs_defaults_and_env_overrides(self) -> None:
        import importlib.util
        import types
        import httpx

        adapter_py = REPO_ROOT / "external_glue/bfcl/adapter.py"
        spec = importlib.util.spec_from_file_location("_test_bfcl_adapter_hardening", str(adapter_py))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        fake_mapping: dict[str, object] = {}

        class _FakeModelConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class _FakeOpenAICompletionsHandler:
            pass

        bfcl_pkg = types.ModuleType("bfcl_eval")
        constants_pkg = types.ModuleType("bfcl_eval.constants")
        model_config_mod = types.ModuleType("bfcl_eval.constants.model_config")
        model_config_mod.MODEL_CONFIG_MAPPING = fake_mapping  # type: ignore[attr-defined]
        model_config_mod.ModelConfig = _FakeModelConfig  # type: ignore[attr-defined]
        mh_pkg = types.ModuleType("bfcl_eval.model_handler")
        api_pkg = types.ModuleType("bfcl_eval.model_handler.api_inference")
        oai_mod = types.ModuleType("bfcl_eval.model_handler.api_inference.openai_completion")
        oai_mod.OpenAICompletionsHandler = _FakeOpenAICompletionsHandler  # type: ignore[attr-defined]

        fake_modules = {
            "bfcl_eval": bfcl_pkg,
            "bfcl_eval.constants": constants_pkg,
            "bfcl_eval.constants.model_config": model_config_mod,
            "bfcl_eval.model_handler": mh_pkg,
            "bfcl_eval.model_handler.api_inference": api_pkg,
            "bfcl_eval.model_handler.api_inference.openai_completion": oai_mod,
        }

        with mock.patch.dict(sys.modules, fake_modules):
            handler_cls = mod.register_model("http://127.0.0.1:18100/v1", 2048)
            handler = handler_cls()

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("BENCH_BFCL_REQUEST_TIMEOUT", None)
                os.environ.pop("BENCH_BFCL_MAX_RETRIES", None)
                kw = handler._build_client_kwargs()
                try:
                    self.assertEqual(kw["timeout"], 600.0)
                    self.assertIsInstance(kw["timeout"], float)
                    self.assertEqual(kw["max_retries"], 0)
                    self.assertIsInstance(kw["max_retries"], int)
                    self.assertIsInstance(kw["http_client"], httpx.Client)
                    self.assertEqual(kw["http_client"].timeout.read, 600.0)
                    self.assertEqual(kw["http_client"].timeout.connect, 600.0)
                finally:
                    kw["http_client"].close()

            with mock.patch.dict(
                os.environ,
                {
                    "BENCH_BFCL_REQUEST_TIMEOUT": "900.5",
                    "BENCH_BFCL_MAX_RETRIES": "2",
                },
                clear=False,
            ):
                kw_override = handler._build_client_kwargs()
                try:
                    self.assertEqual(kw_override["timeout"], 900.5)
                    self.assertEqual(kw_override["max_retries"], 2)
                    self.assertEqual(kw_override["http_client"].timeout.read, 900.5)
                    self.assertEqual(kw_override["http_client"].timeout.connect, 900.5)
                finally:
                    kw_override["http_client"].close()

if __name__ == "__main__":
    unittest.main()
