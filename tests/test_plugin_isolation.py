"""Unit and regression tests for Layer 1 plugin sandbox isolation, reaping, timeouts, and stream error detection."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
from typing import Any
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

import httpx

from bench.contracts import atomic_write_json
from bench.plugins._sandbox_reap import (
    SAB_UID_BASE_MIN,
    SAB_UID_BLOCKS,
    SAB_UID_STRIDE,
    SWE_UID_MIN,
    SWE_UID_SPAN,
    _allocate_sab_uid_base,
    _allocate_swe_uid,
    _kill_processes_by_uid,
)
from bench.plugins.bfcl_plugin import _OFFLINE_GRADE_SOURCE, _ONLINE_RUNNER_SOURCE, BFCLPlugin
from bench.plugins.hotpotqa_plugin import _HOTPOT_ONLINE_RUNNER, HotpotQAPlugin
from bench.plugins.sab_plugin import (
    SABPlugin,
    _call_chat_completion,
    _resolve_sab_uid_base,
)
from bench.plugins.swe_plugin import (
    _CHROOT_EXEC_FALLBACK,
    _SWE_STAGE_SCRIPT,
    SWEPlugin,
    _resolve_swe_sandbox_uid,
    _run_swe_stage,
    _salvage_swe_events,
)
from bench.plugins.tau_plugin import (
    _TAU_OFFLINE_GRADE,
    _TAU_ONLINE_RUNNER,
    TauPlugin,
    _compute_tau_timeouts,
)


def _load_bfcl_hook_factory(gateway_base: str, headers: dict[str, str]):
    """Load `_make_http_hooks` directly from `BFCLPlugin._ONLINE_RUNNER_SOURCE` without running `main()`."""
    marker = "\ndef install_bfcl_tool_probe"
    prefix_src = _ONLINE_RUNNER_SOURCE.split(marker, 1)[0]
    # Strip the top-level CONFIG / sys.argv bootstrap lines before `_atomic_write`
    fn_start = prefix_src.index("def _atomic_write")
    hook_code = prefix_src[fn_start:]
    from time import monotonic_ns
    from urllib.parse import urlsplit

    ns: dict[str, Any] = {
        "Path": Path,
        "json": json,
        "httpx": httpx,
        "monotonic_ns": monotonic_ns,
        "GW_PARSED": urlsplit(gateway_base),
        "HEADERS": headers,
    }
    exec(compile(hook_code, "<bfcl_online_hooks>", "exec"), ns)
    return ns["_make_http_hooks"]


class TestPluginIsolationAndHardening(unittest.TestCase):
    """Regression suite covering [P0-2], [P0-3], [P0-4], [P0-6], [P1-2], [P1-3], [P1-4], [P1-5], [P2-1]."""

    def test_embedded_runner_scripts_compile_cleanly(self) -> None:
        for name, src in (
            ("swe_stage", _SWE_STAGE_SCRIPT),
            ("swe_chroot_fallback", _CHROOT_EXEC_FALLBACK),
            ("tau_online_runner", _TAU_ONLINE_RUNNER),
            ("tau_offline_grade", _TAU_OFFLINE_GRADE),
            ("bfcl_online_runner", _ONLINE_RUNNER_SOURCE),
            ("bfcl_offline_grade", _OFFLINE_GRADE_SOURCE),
            ("hotpot_online_runner", _HOTPOT_ONLINE_RUNNER),
        ):
            compile(src, f"<{name}>", "exec")

    # ------------------------------------------------------------------
    # 1. [P0-2] & [P0-3]: Per-workdir isolated SWE & SAB sandbox UIDs
    # ------------------------------------------------------------------
    def test_swe_and_sab_uid_allocation_disjoint_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tasks_root = Path(tmp) / "tasks"
            w1 = tasks_root / "seq_0001"
            w2 = tasks_root / "seq_0002"
            w1.mkdir(parents=True)
            w2.mkdir(parents=True)

            # Identical case_id="58" inside two concurrent task workdirs MUST get disjoint UIDs / blocks
            swe_uid_1 = _allocate_swe_uid(w1)
            swe_uid_2 = _allocate_swe_uid(w2)
            self.assertNotEqual(swe_uid_1, swe_uid_2)
            self.assertEqual(swe_uid_1, 24000)
            self.assertEqual(swe_uid_2, 24001)
            self.assertEqual(_allocate_swe_uid(w1), swe_uid_1)
            self.assertEqual(_allocate_swe_uid(w2), swe_uid_2)

            sab_base_1 = _allocate_sab_uid_base(w1)
            sab_base_2 = _allocate_sab_uid_base(w2)
            self.assertEqual(sab_base_1, 30000)
            self.assertEqual(sab_base_2, 30032)
            block_1 = set(range(sab_base_1, sab_base_1 + SAB_UID_STRIDE))
            block_2 = set(range(sab_base_2, sab_base_2 + SAB_UID_STRIDE))
            self.assertTrue(block_1.isdisjoint(block_2))
            self.assertEqual(_allocate_sab_uid_base(w1), sab_base_1)
            self.assertEqual(_allocate_sab_uid_base(w2), sab_base_2)

            # Verify zero collisions across 5,000 SWE sequential tasks & 900 SAB sequential tasks
            swe_all = {_allocate_swe_uid(tasks_root / f"seq_{i:04d}") for i in range(1, 5001)}
            self.assertEqual(len(swe_all), 5000)
            self.assertEqual(min(swe_all), SWE_UID_MIN)
            self.assertEqual(max(swe_all), SWE_UID_MIN + SWE_UID_SPAN - 1)

            sab_bases = [_allocate_sab_uid_base(tasks_root / f"seq_{i:04d}") for i in range(1, 901)]
            self.assertEqual(len(set(sab_bases)), SAB_UID_BLOCKS)
            self.assertEqual(min(sab_bases), SAB_UID_BASE_MIN)
            self.assertEqual(max(sab_bases), 58768)
            all_sab_uids = {u for b in sab_bases for u in range(b, b + SAB_UID_STRIDE)}
            self.assertEqual(len(all_sab_uids), SAB_UID_BLOCKS * SAB_UID_STRIDE)
            self.assertTrue(swe_all.isdisjoint(all_sab_uids))

            # Fallback SHA-256 allocation for non-seq workdirs
            custom_a = Path(tmp) / "custom_alpha"
            custom_b = Path(tmp) / "custom_beta"
            custom_a.mkdir()
            custom_b.mkdir()
            self.assertEqual(_allocate_swe_uid(custom_a), _allocate_swe_uid(custom_a))
            self.assertIn(_allocate_swe_uid(custom_a), range(24000, 29000))
            self.assertEqual(_allocate_sab_uid_base(custom_b), _allocate_sab_uid_base(custom_b))
            self.assertIn(_allocate_sab_uid_base(custom_b), range(30000, 58769, 32))

            # Persistence resolution from prepare-meta.json
            atomic_write_json(custom_a / "prepare-meta.json", {"sandbox_uid": 25555})
            self.assertEqual(_resolve_swe_sandbox_uid(custom_a), 25555)
            atomic_write_json(custom_b / "prepare-meta.json", {"sandbox_uid_base": 33200})
            self.assertEqual(_resolve_sab_uid_base(custom_b), 33200)

    # ------------------------------------------------------------------
    # 2. [P0-4]: `_kill_processes_by_uid` safety + orphan PGID reaping
    # ------------------------------------------------------------------
    def test_kill_processes_by_uid_safety_and_proc_scan(self) -> None:
        # Empty, protected (0 / current UID), and unused UID sets must never kill current processes
        self.assertEqual(_kill_processes_by_uid(set()), 0)
        self.assertEqual(_kill_processes_by_uid({0, os.getuid(), os.geteuid()}), 0)
        self.assertEqual(_kill_processes_by_uid({58999}), 0)

        # Synthetic /proc scan verifying real/effective/saved UID matching & error tolerance
        with tempfile.TemporaryDirectory() as tmp:
            fake_proc = Path(tmp) / "proc"
            fake_proc.mkdir()
            (fake_proc / "self").mkdir()
            (fake_proc / "net").mkdir()

            def _write_proc(pid: int, ruid: int, euid: int, suid: int) -> None:
                pdir = fake_proc / str(pid)
                pdir.mkdir()
                (pdir / "status").write_text(
                    f"Name:\tpython3\nPid:\t{pid}\nUid:\t{ruid}\t{euid}\t{suid}\t{suid}\n",
                    encoding="utf-8",
                )

            _write_proc(1001, 0, 0, 0)           # root -> never killed
            _write_proc(2002, 24005, 24005, 24005)  # target SWE UID -> killed
            _write_proc(2003, 0, 24005, 0)       # effective UID matches -> killed
            _write_proc(2004, 24006, 24006, 24006)  # different sandbox UID -> untouched
            _write_proc(2005, 24005, 24005, 24005)  # raises ProcessLookupError -> ignored safely

            killed_calls: list[tuple[int, int]] = []

            def _mock_kill(pid: int, sig: int) -> None:
                if pid == 2005:
                    raise ProcessLookupError(pid)
                killed_calls.append((pid, sig))
                # Simulate process disappearing after SIGKILL
                shutil.rmtree(fake_proc / str(pid), ignore_errors=True)

            import shutil

            count = _kill_processes_by_uid({24005, 0}, proc_root=fake_proc, kill_fn=_mock_kill)
            self.assertEqual(count, 2)
            self.assertEqual(sorted(killed_calls), [(2002, signal.SIGKILL), (2003, signal.SIGKILL)])
            self.assertTrue((fake_proc / "1001").exists())
            self.assertTrue((fake_proc / "2004").exists())

    def test_run_swe_stage_reaps_detached_child_session_on_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            pid_file = wdir / "detached_child.pid"
            stage_stub = wdir / "stub_stage.py"
            # Simulate _swe_stage.py spawning a separate-session child PGID and installing the SIGTERM handler
            stage_stub.write_text(
                "import os, signal, subprocess, sys, time\n"
                "from pathlib import Path\n"
                "_ACTIVE_CHILD_PGIDS = set()\n"
                "def _handler(_sig, _frm):\n"
                "    for pg in list(_ACTIVE_CHILD_PGIDS):\n"
                "        try: os.killpg(pg, signal.SIGKILL)\n"
                "        except OSError: pass\n"
                "    os._exit(143)\n"
                "signal.signal(signal.SIGTERM, _handler)\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
                "_ACTIVE_CHILD_PGIDS.add(child.pid)\n"
                f"Path({str(pid_file)!r}).write_text(str(child.pid))\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            import sys

            # Wait briefly inside a background check by letting stage_stub write pid_file before timeout=0.4s
            rc, timed_out = _run_swe_stage(
                [sys.executable, "-u", str(stage_stub)],
                cwd=wdir,
                log_path=wdir / "stage.log",
                timeout_s=0.5,
                sandbox_uid=28990,
                check=False,
            )
            self.assertTrue(timed_out)
            self.assertTrue(pid_file.is_file())
            detached_pid = int(pid_file.read_text(encoding="utf-8").strip())
            # Detached session child MUST have been reaped by SIGTERM handler!
            deadline = time.monotonic() + 2.0
            alive = True
            while time.monotonic() < deadline:
                try:
                    os.kill(detached_pid, 0)
                    time.sleep(0.05)
                except ProcessLookupError:
                    alive = False
                    break
            if alive:
                try:
                    os.killpg(detached_pid, signal.SIGKILL)
                except OSError:
                    pass
            self.assertFalse(alive, f"Detached child PGID {detached_pid} survived stage timeout!")

    # ------------------------------------------------------------------
    # 3. [P1-2]: TauPlugin --max-retries 0, timeout scaling, and bounds
    # ------------------------------------------------------------------
    def test_tau_runner_cli_flags_timeouts_and_phase_start_bound(self) -> None:
        self.assertIn('"--max-retries"', _TAU_ONLINE_RUNNER)
        idx = _TAU_ONLINE_RUNNER.index('"--max-retries"')
        snippet = _TAU_ONLINE_RUNNER[idx : idx + 60]
        self.assertIn('"0"', snippet)

        # Large production timeout_s=1800 must NOT be capped at 90s/360s
        self.assertEqual(_compute_tau_timeouts(1800.0), (600, 1800))
        # Small unit-test timeout_s=2.0 must NOT be inflated to 30s
        self.assertEqual(_compute_tau_timeouts(2.0), (2, 2))
        self.assertEqual(_compute_tau_timeouts(0.5), (2, 2))
        self.assertEqual(_compute_tau_timeouts(120.0), (120, 120))

        # Verify TauPlugin.run_online writes computed timeouts and keeps earliest agent_phase_start
        tau = TauPlugin()
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp) / "seq_0007"
            tau_root = wdir / "tau"
            (tau_root / "native").mkdir(parents=True)
            atomic_write_json(wdir / "prepare-meta.json", {"benchmark": "tau", "case_id": "17"})

            base_ns = time.monotonic_ns()

            class _FakePopen:
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    self.pid = 999991
                    t0 = time.monotonic_ns()
                    # Emit two agent_phase_start events (simulating a retry/re-entry) + 1 request + 2 ends
                    evs = [
                        {"event": "agent_phase_start", "task_id": "17", "monotonic_ns": t0 + 1_000},
                        {"event": "model_request_start", "task_id": "17", "request_seq": 1, "wire_role": "agent", "monotonic_ns": t0 + 2_000},
                        {"event": "model_request_end", "task_id": "17", "request_seq": 1, "wire_role": "agent", "http_status": 200, "response_id": "chatcmpl-tau-1", "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "monotonic_ns": t0 + 3_000},
                        {"event": "agent_phase_end", "task_id": "17", "monotonic_ns": t0 + 4_000},
                        {"event": "agent_phase_start", "task_id": "17", "monotonic_ns": t0 + 8_000},
                        {"event": "agent_phase_end", "task_id": "17", "monotonic_ns": t0 + 9_000},
                    ]
                    (tau_root / "events.jsonl").write_text(
                        "\n".join(json.dumps(e) for e in evs) + "\n",
                        encoding="utf-8",
                    )
                    atomic_write_json(
                        tau_root / "native/results.json",
                        {"simulations": [{"task_id": "17", "termination_reason": "user_stop"}]},
                    )

                def wait(self, timeout: float | None = None) -> int:
                    return 0

            with patch("bench.plugins.tau_plugin.subprocess.Popen", _FakePopen):
                res = tau.run_online(
                    run_task_id="seq_0007",
                    case_id="17",
                    priority="urgent",
                    workdir=wdir,
                    gateway_url="http://127.0.0.1:18110",
                    timeout_s=1800.0,
                )

            cfg = json.loads((tau_root / "_online_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["step_timeout_s"], 600)
            self.assertEqual(cfg["sim_timeout_s"], 1800)
            self.assertEqual(res.status, "completed")
            # Earliest agent_phase_start (+1_000) is BEFORE model_request_start (+2_000), NOT overwritten by +8_000!
            self.assertGreaterEqual(res.agent_start_ns, base_ns)
            self.assertLessEqual(res.agent_start_ns, res.requests[0].start_ns)
            self.assertGreaterEqual(res.agent_end_ns, res.requests[0].end_ns)

    # ------------------------------------------------------------------
    # 4. [P1-5]: BFCLPlugin mid-stream error detection & malformed JSON guard
    # ------------------------------------------------------------------
    def test_bfcl_observed_stream_marks_midstream_error_and_request_span_error(self) -> None:
        gateway_base = "http://127.0.0.1:18110"
        headers = {
            "X-Task-Id": "seq_0003",
            "X-Task-Priority": "urgent",
            "X-Task-Role": "agent",
        }
        make_hooks = _load_bfcl_hook_factory(gateway_base, headers)

        # Case A: HTTP 200 SSE stream sends 1 chunk + 1 malformed JSON chunk, then raises ReadError mid-body
        class _MidStreamBrokenSSE(httpx.SyncByteStream):
            def __iter__(self):
                yield (
                    b'data: {"id":"chatcmpl-mid","choices":[{"index":0,"delta":{"content":"hello"}}]}\n\n'
                    b"data: {not-valid-json\n\n"
                )
                raise httpx.ReadError("simulated mid-stream socket reset")

        # Case B: HTTP 200 SSE stream completes cleanly with [DONE] and consumer breaks on [DONE] (GeneratorExit)
        class _CleanSSE(httpx.SyncByteStream):
            def __iter__(self):
                yield b'data: {"id":"chatcmpl-ok","choices":[{"index":0,"delta":{"content":"done"}}],"usage":{"prompt_tokens":12,"completion_tokens":4}}\n\n'
                yield b"data: [DONE]\n\n"
                yield b"\n"

        def _transport_handler(request: httpx.Request) -> httpx.Response:
            if request.headers.get("X-Test-Case") == "broken":
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    stream=_MidStreamBrokenSSE(),
                    request=request,
                )
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_CleanSSE(),
                request=request,
            )

        captured_rows: list[dict[str, Any]] = []
        hooks = make_hooks(captured_rows)
        with httpx.Client(
            transport=httpx.MockTransport(_transport_handler),
            event_hooks=hooks,
        ) as client:
            # 1) Trigger mid-stream ReadError after HTTP 200 headers
            with self.assertRaises(httpx.ReadError):
                with client.stream(
                    "POST",
                    f"{gateway_base}/v1/chat/completions",
                    headers={"X-Test-Case": "broken"},
                    json={"model": "m", "messages": [], "stream": True},
                ) as resp:
                    self.assertEqual(resp.status_code, 200)
                    for _ in resp.iter_lines():
                        pass

            # 2) Trigger clean SSE consumption breaking right on [DONE] (OpenAI SDK behavior)
            with client.stream(
                "POST",
                f"{gateway_base}/v1/chat/completions",
                headers={"X-Test-Case": "clean"},
                json={"model": "m", "messages": [], "stream": True},
            ) as resp2:
                for line in resp2.iter_lines():
                    if line.strip() == "data: [DONE]":
                        break

        self.assertEqual(len(captured_rows), 2)
        broken_row, clean_row = captured_rows
        self.assertEqual(broken_row["http_status"], 200)
        self.assertTrue(broken_row.get("stream_error"))
        self.assertEqual(broken_row["request_id"], "chatcmpl-mid")
        self.assertIn("end_ns", broken_row)

        self.assertEqual(clean_row["http_status"], 200)
        self.assertFalse(clean_row.get("stream_error", False))
        self.assertEqual(clean_row["input_tokens"], 12)
        self.assertEqual(clean_row["output_tokens"], 4)

        # Verify BFCLPlugin.run_online maps HTTP 200 + stream_error=True -> RequestSpan.status == "error"
        bfcl = BFCLPlugin()
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp) / "seq_0003"
            bfcl_root = wdir / "bfcl"
            bfcl_root.mkdir(parents=True)
            atomic_write_json(bfcl_root / "input-id.json", {"irrelevance": ["irrelevance_135"]})

            class _FakeBFCLPopen:
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    self.pid = 999992
                    now = time.monotonic_ns()
                    broken_call = dict(broken_row, start_ns=now + 100, end_ns=now + 500)
                    atomic_write_json(
                        bfcl_root / "adapter-http-tools.json",
                        {"requests": [broken_call], "tools": []},
                    )

                def wait(self, timeout: float | None = None) -> int:
                    return 0

            with patch("bench.plugins.bfcl_plugin.subprocess.Popen", _FakeBFCLPopen):
                ores = bfcl.run_online(
                    run_task_id="seq_0003",
                    case_id="irrelevance_135",
                    priority="urgent",
                    workdir=wdir,
                    gateway_url=gateway_base,
                    timeout_s=30.0,
                )

            self.assertEqual(ores.status, "error")
            self.assertEqual(len(ores.requests), 1)
            self.assertEqual(ores.requests[0].status, "error")
            self.assertIn("mid-stream", ores.error or "")

    # ------------------------------------------------------------------
    # 5. [P1-4]: SWEPlugin unclosed span salvage & JobTimeoutError status
    # ------------------------------------------------------------------
    def test_swe_salvage_unclosed_spans_and_job_timeout_status(self) -> None:
        t0 = 1_000_000_000
        t_end = 9_000_000_000
        raw_events = [
            {"kind": "task", "phase": "start", "monotonic_ns": t0 + 100},
            {"kind": "model", "phase": "start", "call": 1, "monotonic_ns": t0 + 200},
            {"kind": "model", "phase": "end", "call": 1, "outcome": "completed", "request_id": "req-1", "usage": {"prompt_tokens": 20, "completion_tokens": 8}, "monotonic_ns": t0 + 300},
            {"kind": "tool", "phase": "start", "event_id": 1, "command": "pytest", "monotonic_ns": t0 + 400},
            {"kind": "tool", "phase": "end", "event_id": 1, "outcome": "completed", "returncode": 0, "monotonic_ns": t0 + 500},
            # Unclosed tool event + unclosed model event when SIGKILL/SIGTERM hits
            {"kind": "tool", "phase": "start", "event_id": 2, "command": "sleep 999", "monotonic_ns": t0 + 600},
            {"kind": "model", "phase": "start", "call": 2, "request_id": "req-unclosed", "monotonic_ns": t0 + 700},
        ]
        reqs, tools, _, _, _, _ = _salvage_swe_events(
            raw_events,
            run_task_id="seq_0009",
            online_start_ns=t0,
            online_end_ns=t_end,
        )
        self.assertEqual(len(tools), 2)
        self.assertEqual(tools[0].status, "ok")
        self.assertEqual(tools[0].end_ns, t0 + 500)
        self.assertEqual(tools[1].name, "bash")
        self.assertIsNone(tools[1].end_ns)
        self.assertEqual(tools[1].status, "error")
        self.assertTrue(tools[1].dispatched)
        self.assertTrue(tools[1].blocking)

        self.assertEqual(len(reqs), 2)
        self.assertEqual(reqs[0].status, "completed")
        self.assertEqual(reqs[1].request_id, "req-unclosed")
        self.assertEqual(reqs[1].end_ns, t_end)
        self.assertEqual(reqs[1].input_tokens, 0)
        self.assertEqual(reqs[1].output_tokens, 0)
        self.assertEqual(reqs[1].status, "error")

        # Verify SWEPlugin.run_online sets tools_complete=False on unclosed tool AND maps JobTimeoutError -> "timeout"
        swe = SWEPlugin()
        fake_task = {"instance_id": "astropy__astropy-12907", "base_commit": "abc123", "problem_statement": "fix"}

        with tempfile.TemporaryDirectory() as tmp:
            # 5a: Crash/kill path with unclosed tool in events.jsonl
            w1 = Path(tmp) / "seq_0010"
            cdir1 = w1 / "swe" / "astropy__astropy-12907"
            (cdir1 / "astropy__astropy-12907" / "rootfs").mkdir(parents=True)
            atomic_write_json(w1 / "prepare-meta.json", {"benchmark": "swe", "sandbox_uid": 24009})

            def _mock_stage_kill(args: list[str], **kwargs: Any) -> tuple[int, bool]:
                now = time.monotonic_ns()
                (cdir1 / "events.jsonl").write_text(
                    "\n".join(
                        [
                            json.dumps({"kind": "task", "phase": "start", "monotonic_ns": now + 10}),
                            json.dumps({"kind": "tool", "phase": "start", "event_id": 1, "monotonic_ns": now + 20}),
                        ]
                    )
                    + "\n",
                    encoding="utf-8",
                )
                return -15, True

            with (
                patch("bench.plugins.swe_plugin._load_swe_task", return_value=fake_task),
                patch("bench.plugins.swe_plugin._run_swe_stage", side_effect=_mock_stage_kill),
            ):
                res_kill = swe.run_online(
                    run_task_id="seq_0010",
                    case_id="astropy__astropy-12907",
                    priority="urgent",
                    workdir=w1,
                    gateway_url="http://127.0.0.1:18110",
                    timeout_s=12.0,
                )

            online_cfg = json.loads((cdir1 / "_online_config.json").read_text(encoding="utf-8"))
            self.assertEqual(online_cfg["uid"], 24009)
            self.assertEqual(online_cfg["job_timeout_s"], 42)  # ceil(12.0) + 30
            self.assertEqual(res_kill.status, "timeout")
            self.assertFalse(res_kill.tools_complete)
            self.assertEqual(len(res_kill.tools), 1)
            self.assertIsNone(res_kill.tools[0].end_ns)
            self.assertEqual(res_kill.tools[0].status, "error")

            # 5b: Trace path where exit_status == "JobTimeoutError" even with rc == 0
            w2 = Path(tmp) / "seq_0011"
            cdir2 = w2 / "swe" / "astropy__astropy-12907"
            (cdir2 / "astropy__astropy-12907" / "rootfs").mkdir(parents=True)
            atomic_write_json(w2 / "prepare-meta.json", {"benchmark": "swe", "sandbox_uid": 24010})

            def _mock_stage_job_timeout(args: list[str], **kwargs: Any) -> tuple[int, bool]:
                now = time.monotonic_ns()
                atomic_write_json(
                    cdir2 / "_online_trace.json",
                    {
                        "agent_start_ns": now + 10,
                        "agent_end_ns": now + 50,
                        "exit_status": "JobTimeoutError",
                        "model_calls": 1,
                        "requests": [],
                        "tools": [],
                        "events": [],
                        "error": None,
                    },
                )
                return 0, False

            with (
                patch("bench.plugins.swe_plugin._load_swe_task", return_value=fake_task),
                patch("bench.plugins.swe_plugin._run_swe_stage", side_effect=_mock_stage_job_timeout),
            ):
                res_jt = swe.run_online(
                    run_task_id="seq_0011",
                    case_id="astropy__astropy-12907",
                    priority="normal",
                    workdir=w2,
                    gateway_url="http://127.0.0.1:18110",
                    timeout_s=20.0,
                )

            self.assertEqual(res_jt.status, "timeout")
            self.assertEqual(res_jt.metadata["agent_exit"], "JobTimeoutError")

    # ------------------------------------------------------------------
    # 6. [P0-6], [P1-3], [P2-1]: Cleanup on failed prepare, no auto-cleanup in grade, HTTPError.close()
    # ------------------------------------------------------------------
    def test_failed_prepare_cleans_partial_rootfs_and_grade_preserves_rootfs(self) -> None:
        swe = SWEPlugin()
        fake_task = {"instance_id": "case_x", "base_commit": "deadbeef"}
        fake_desc = {"digest": "sha256:111", "annotations": {"org.opencontainers.image.ref.name": "img:1"}}

        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp) / "seq_0020"
            wdir.mkdir()

            def _fake_umoci_unpack(cmd: list[str], **kwargs: Any) -> MagicMock:
                bundle = Path(cmd[-1])
                (bundle / "rootfs/testbed").mkdir(parents=True)
                atomic_write_json(bundle / "umoci.json", {"from_descriptor_path": {"descriptor_walk": [fake_desc]}})
                return MagicMock(returncode=0)

            # [P0-6]: Failed baseline check during prepare() MUST remove unpacked rootfs before re-raising
            with (
                patch("bench.plugins.swe_plugin.SWE_PYTHON", Path(__file__)),
                patch("bench.plugins.swe_plugin.UMOCI_BIN", Path(__file__)),
                patch("bench.plugins.swe_plugin.SWE_OCI_DIR", Path(tmp)),
                patch("bench.plugins.swe_plugin._load_swe_task", return_value=fake_task),
                patch("bench.plugins.swe_plugin._resolve_descriptor_path", return_value=Path(tmp) / "desc.json"),
                patch("bench.plugins.swe_plugin.subprocess.run", side_effect=_fake_umoci_unpack),
                patch("bench.plugins.swe_plugin._run_swe_stage", side_effect=RuntimeError("baseline failed")),
            ):
                atomic_write_json(Path(tmp) / "desc.json", {"from_descriptor_path": {"descriptor_walk": [fake_desc]}})
                atomic_write_json(Path(tmp) / "index.json", {"manifests": [fake_desc]})
                with self.assertRaisesRegex(RuntimeError, "baseline failed"):
                    swe.prepare("case_x", wdir)

            self.assertFalse((wdir / "swe/case_x/case_x/rootfs").exists())

            # [P1-3]: SWEPlugin.grade() must NOT delete rootfs so --no-cleanup / re-grading works
            w_grade = Path(tmp) / "seq_0021"
            rootfs = w_grade / "swe/case_x/case_x/rootfs"
            rootfs.mkdir(parents=True)
            (w_grade / "prediction.patch").write_text("diff --git a/a.py b/a.py\n", encoding="utf-8")
            atomic_write_json(w_grade / "prepare-meta.json", {"sandbox_uid": 24020})
            atomic_write_json(w_grade / "swe/case_x/grade-report.json", {"resolved": True})

            with (
                patch("bench.plugins.swe_plugin._load_swe_task", return_value=fake_task),
                patch("bench.plugins.swe_plugin._run_swe_stage", return_value=(0, False)),
            ):
                gres1 = swe.grade("seq_0021", "case_x", w_grade)
                self.assertTrue(gres1.passed)
                self.assertTrue(rootfs.is_dir(), "SWEPlugin.grade() prematurely deleted rootfs!")
                # Idempotent second grade succeeds because rootfs was preserved
                gres2 = swe.grade("seq_0021", "case_x", w_grade)
                self.assertTrue(gres2.passed)

            # Explicit cleanup() removes rootfs
            cinfo = swe.cleanup("case_x", w_grade)
            self.assertTrue(cinfo["cleaned"])
            self.assertTrue(cinfo["removed"])
            self.assertFalse(rootfs.exists())

    def test_sab_failed_prepare_cleans_rootfs_and_http_error_is_closed(self) -> None:
        sab = SABPlugin()
        fake_catalog = MagicMock()
        fake_catalog.task_ids.return_value = {58}
        fake_catalog.get_task.return_value = {"instance_id": 58, "grading_mode": "local_deterministic"}
        fake_runtime = MagicMock()
        fake_runner = MagicMock()

        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp) / "seq_0030"
            wdir.mkdir()

            def _failing_install(sab_dir: Path) -> str:
                (sab_dir / "rootfs/wheels").mkdir(parents=True)
                raise RuntimeError("partial SAB install failure")

            fake_runtime.install.side_effect = _failing_install
            with patch(
                "bench.plugins.sab_plugin._load_sab_modules",
                return_value=(fake_catalog, fake_runtime, fake_runner, MagicMock(), MagicMock()),
            ):
                with self.assertRaisesRegex(RuntimeError, "partial SAB install failure"):
                    sab.prepare("58", wdir)

            self.assertFalse((wdir / "sab/58/rootfs").exists())

            # [P2-1]: Verify HTTPError.close() is explicitly called inside _call_chat_completion
            err_fp = io.BytesIO(b'{"error":"overloaded"}')
            close_spy = MagicMock(wraps=err_fp.close)
            err_fp.close = close_spy  # type: ignore[method-assign]
            http_exc = HTTPError(
                url="http://127.0.0.1:18110/v1/chat/completions",
                code=503,
                msg="Service Unavailable",
                hdrs=None,  # type: ignore[arg-type]
                fp=err_fp,
            )
            fake_opener = MagicMock()
            fake_opener.open.side_effect = http_exc

            attempt_dir = Path(tmp) / "attempt_0"
            rec, span, raw = _call_chat_completion(
                opener=fake_opener,
                chat_url="http://127.0.0.1:18110/v1/chat/completions",
                base_headers={"X-Task-Id": "seq_0030", "X-Task-Priority": "urgent", "X-Task-Role": "agent"},
                run_task_id="seq_0030",
                attempt_idx=0,
                attempt_dir=attempt_dir,
                payload={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                allowed_models={"m"},
                runner_mod=fake_runner,
                timeout_s=10.0,
            )
            self.assertEqual(rec["http_status"], 503)
            self.assertEqual(span.status, "error")
            self.assertIsNone(raw)
            self.assertGreaterEqual(close_spy.call_count, 1)

            # [P0-3] + [P1-3]: SABPlugin.grade() uses sandbox_uid_base + sel_idx*2 + 1 and preserves rootfs
            w_sab = Path(tmp) / "seq_0031"
            sab_dir = w_sab / "sab/58"
            cand_dir = sab_dir / "rootfs/candidate-58-2"
            (cand_dir / "pred_results").mkdir(parents=True)
            out_csv = cand_dir / "pred_results/out.csv"
            out_csv.write_text("x\n1\n", encoding="utf-8")
            att_dir = sab_dir / "tasks/58/attempts/2"
            att_dir.mkdir(parents=True)
            atomic_write_json(w_sab / "prepare-meta.json", {"sandbox_uid_base": 33200})
            atomic_write_json(w_sab / "online-result.json", {"status": "completed"})
            atomic_write_json(sab_dir / "tasks/58/online-summary.json", {"selected_attempt": 2})
            atomic_write_json(
                att_dir / "online-execution.json",
                {
                    "execution": {"returncode": 0, "timed_out": False},
                    "output_present": True,
                    "expected_outputs_present": {"pred_results/out.csv": True},
                    "execution_success": 1,
                    "prediction_sha256": "abc",
                },
            )

            observed_judge_uids: list[int] = []
            fake_eval = MagicMock()
            fake_eval.output_path.return_value = out_csv

            def _fake_official_grade(sdir, fdir, jdir, judge_uid, rdict, outs, grecord):
                observed_judge_uids.append(judge_uid)
                grecord.update(status="graded", native_success=1, judge_detail="ok")

            fake_eval.official_grade.side_effect = _fake_official_grade
            fake_eval.sandbox_dir.side_effect = lambda p, gid, **kw: p.mkdir(parents=True, exist_ok=True)
            fake_eval.writable_dir.side_effect = lambda p, uid: p.mkdir(parents=True, exist_ok=True)
            fake_catalog.get_task.return_value = {
                "instance_id": 58,
                "grading_mode": "local_deterministic",
                "expected_outputs": ["pred_results/out.csv"],
            }

            with patch(
                "bench.plugins.sab_plugin._load_sab_modules",
                return_value=(fake_catalog, fake_runtime, fake_runner, fake_eval, MagicMock()),
            ):
                sab_gres = sab.grade("seq_0031", "58", w_sab)

            self.assertTrue(sab_gres.passed)
            self.assertEqual(sab_gres.score, 1.0)
            # uid = 33200 + 2 * 2 = 33204 -> judge_uid = 33205
            self.assertEqual(observed_judge_uids, [33205])
            self.assertTrue((sab_dir / "rootfs").is_dir(), "SABPlugin.grade() prematurely deleted rootfs!")
            self.assertIn("tasks/58/attempts/2/artifact/out.csv", sab_gres.details.get("retained_artifacts", {}))

            sab_clean = sab.cleanup("58", w_sab)
            self.assertTrue(sab_clean["cleaned"])
            self.assertFalse((sab_dir / "rootfs").exists())

            # [P2-2]: TauPlugin.run_online() & BFCLPlugin.run_online() SIGKILL pgid + wait on BaseException
            tau = TauPlugin()
            w_tau = Path(tmp) / "seq_tau_interrupt"
            (w_tau / "tau").mkdir(parents=True)
            atomic_write_json(w_tau / "prepare-meta.json", {"case_id": "0"})

            fake_tau_proc = MagicMock()
            fake_tau_proc.pid = 999901
            tau_wait_calls = 0

            def _tau_wait(timeout=None):
                nonlocal tau_wait_calls
                tau_wait_calls += 1
                if tau_wait_calls == 1:
                    raise SystemExit(143)
                return -9

            fake_tau_proc.wait.side_effect = _tau_wait
            with (
                patch("bench.plugins.tau_plugin.subprocess.Popen", return_value=fake_tau_proc),
                patch("bench.plugins.tau_plugin.os.killpg") as mock_tau_killpg,
            ):
                with self.assertRaises(SystemExit):
                    tau.run_online("seq_tau_interrupt", "0", "urgent", w_tau, "http://127.0.0.1:18110")
            mock_tau_killpg.assert_called_once_with(999901, signal.SIGKILL)
            self.assertEqual(tau_wait_calls, 2)

            bfcl = BFCLPlugin()
            w_bfcl = Path(tmp) / "seq_bfcl_interrupt"
            (w_bfcl / "bfcl").mkdir(parents=True)
            atomic_write_json(w_bfcl / "bfcl/input-id.json", {"id": "irrelevance_0"})

            fake_bfcl_proc = MagicMock()
            fake_bfcl_proc.pid = 999902
            bfcl_wait_calls = 0

            def _bfcl_wait(timeout=None):
                nonlocal bfcl_wait_calls
                bfcl_wait_calls += 1
                if bfcl_wait_calls == 1:
                    raise KeyboardInterrupt()
                return -9

            fake_bfcl_proc.wait.side_effect = _bfcl_wait
            with (
                patch("bench.plugins.bfcl_plugin.subprocess.Popen", return_value=fake_bfcl_proc),
                patch("bench.plugins.bfcl_plugin.os.killpg") as mock_bfcl_killpg,
            ):
                with self.assertRaises(KeyboardInterrupt):
                    bfcl.run_online(
                        "seq_bfcl_interrupt",
                        "irrelevance_0",
                        "normal",
                        w_bfcl,
                        "http://127.0.0.1:18110",
                    )
            mock_bfcl_killpg.assert_called_once_with(999902, signal.SIGKILL)
            self.assertEqual(bfcl_wait_calls, 2)

    def test_sab_visual_external_offline_grading_and_teardown(self) -> None:
        from PIL import Image
        import bench.plugins.sab_plugin as sab_mod

        sab = SABPlugin()
        with tempfile.TemporaryDirectory(prefix="test-sab-visual-") as tmp:
            w_vis = Path(tmp) / "seq_0040"
            sab_dir = w_vis / "sab/20"
            cand_dir = sab_dir / "rootfs/candidate-20-10"
            (cand_dir / "pred_results").mkdir(parents=True)
            pred_png = cand_dir / "pred_results/tdc_results_visualization.png"
            gold_png = Path(tmp) / "gold_tdc.png"

            Image.new("RGBA", (320, 240), (30, 120, 200, 180)).save(pred_png, format="PNG")
            Image.new("RGB", (320, 240), (30, 120, 200)).save(gold_png, format="PNG")

            att_dir = sab_dir / "tasks/20/attempts/10"
            att_dir.mkdir(parents=True)
            atomic_write_json(
                w_vis / "prepare-meta.json",
                {"sandbox_uid_base": 34000, "grading_mode": "visual_external"},
            )
            atomic_write_json(w_vis / "online-result.json", {"status": "completed"})
            atomic_write_json(sab_dir / "tasks/20/online-summary.json", {"selected_attempt": 10})
            atomic_write_json(
                att_dir / "online-execution.json",
                {
                    "execution": {"returncode": 0, "timed_out": False},
                    "output_present": True,
                    "expected_outputs_present": {"pred_results/tdc_results_visualization.png": True},
                    "execution_success": 1,
                    "prediction_sha256": "vis20",
                },
            )

            fake_catalog = MagicMock()
            fake_catalog.task_ids.return_value = (20,)
            fake_catalog.get_task.return_value = {
                "instance_id": 20,
                "grading_mode": "visual_external",
                "expected_outputs": ["pred_results/tdc_results_visualization.png"],
            }
            fake_catalog.visual_spec.return_value = [
                {
                    "task_id": 20,
                    "part": 1,
                    "instruction": "Plot R2 scores.",
                    "output": "pred_results/tdc_results_visualization.png",
                    "reference": "benchmark/eval_programs/gold_results/tdc_gold.png",
                    "threshold": 60,
                }
            ]
            fake_catalog.verified_asset.return_value = gold_png
            fake_runtime = MagicMock()
            fake_eval = MagicMock()
            fake_eval.output_path.return_value = pred_png

            sab_mod._VISUAL_SCORE_MEMO.clear()
            with (
                patch(
                    "bench.plugins.sab_plugin._load_sab_modules",
                    return_value=(fake_catalog, fake_runtime, MagicMock(), fake_eval, MagicMock()),
                ),
                patch(
                    "bench.plugins.sab_plugin._score_visual_pair_via_judge",
                    return_value=(88, "Good match.\n[FINAL SCORE]: 88"),
                ) as mock_judge_call,
            ):
                gres_pass = sab.grade("seq_0040", "20", w_vis)
                # Second call with identical pixel SHA should hit memo cache without calling judge again
                gres_cached = sab.grade("seq_0040", "20", w_vis)

            self.assertEqual(gres_pass.grade_status, "graded")
            self.assertTrue(gres_pass.passed)
            self.assertEqual(gres_pass.score, 1.0)
            self.assertEqual(gres_pass.details["visual_parts"][0]["score"], 88)
            self.assertTrue(gres_cached.passed)
            self.assertEqual(mock_judge_call.call_count, 1)

            # Judge infrastructure failure must surface as grade_status == 'error' (score=None)
            sab_mod._VISUAL_SCORE_MEMO.clear()
            with (
                patch(
                    "bench.plugins.sab_plugin._load_sab_modules",
                    return_value=(fake_catalog, fake_runtime, MagicMock(), fake_eval, MagicMock()),
                ),
                patch(
                    "bench.plugins.sab_plugin._score_visual_pair_via_judge",
                    side_effect=RuntimeError("Judge unreachable"),
                ),
            ):
                gres_err = sab.grade("seq_0040", "20", w_vis)
            self.assertEqual(gres_err.grade_status, "error")
            self.assertIsNone(gres_err.score)
            self.assertFalse(gres_err.passed)

            with patch(
                "bench.plugins.sab_plugin.stop_tac_judge_server",
                return_value={"stopped": True, "was_running": True},
            ) as mock_stop:
                td = sab.teardown_run()
            mock_stop.assert_called_once()
            self.assertTrue(td["judge_server"]["stopped"])


    def test_sab_execute_candidate_public_only_rootless_vs_root_dispatch(self) -> None:
        import shutil
        from types import SimpleNamespace
        from unittest import mock
        from bench.plugins.sab_plugin import _execute_candidate_public_only

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            sab_dir = troot / "sab/58"
            (sab_dir / "rootfs").mkdir(parents=True)
            attempt_dir = sab_dir / "tasks/58/attempts/0"
            attempt_dir.mkdir(parents=True)
            (attempt_dir / "prediction.py").write_text("print('hi')\n", encoding="utf-8")

            fake_glue = troot / "glue_sab"
            fake_glue.mkdir(parents=True)
            fake_eval_file = fake_glue / "evaluate_attempt.py"
            fake_eval_file.write_text("# stub\n", encoding="utf-8")

            def _stage_asset(member: str, dst: Path) -> Path:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text("a,b\n1,2\n", encoding="utf-8")
                dst.chmod(0o444)
                return dst

            catalog_mod = SimpleNamespace(stage_asset=_stage_asset)
            runner_mod = SimpleNamespace(candidate_log_tail=lambda p, lim: {"text": ""})
            feedback_mod = SimpleNamespace(inspect_outputs=lambda c, r, ip: {"ok": True})
            row = {
                "instance_id": 58,
                "input_members": ["benchmark/datasets/nvc/scripts/indiv_table/models/MMT.csv"],
                "expected_outputs": ["pred_results/individuals.csv"],
                "output_fname": "pred_results/individuals.csv",
            }

            for root_mode in (False, True):
                cand = sab_dir / "rootfs/candidate-58-0"
                if cand.exists():
                    shutil.rmtree(cand)
                eval_mod = SimpleNamespace(
                    __file__=str(fake_eval_file),
                    WALL_SECONDS=30,
                    _is_root_mode=lambda rm=root_mode: rm,
                    sandbox_dir=lambda p, gid, scratch=False: p.mkdir(parents=True, exist_ok=True),
                    writable_dir=lambda p, uid: p.mkdir(parents=True, exist_ok=True),
                    emit=lambda ad, ev, **kw: 1000,
                    output_path=lambda c, name: (c / name) if (c / name).is_file() else None,
                )
                captured_args: list[list[str]] = []

                class _FakeProc:
                    pid = 99999
                    def wait(self, timeout=None):
                        (cand / "pred_results/individuals.csv").write_text("x\n", encoding="utf-8")
                        return 0

                def _fake_popen(argv, **kwargs):
                    captured_args.append(list(argv))
                    return _FakeProc()

                with mock.patch("bench.plugins.sab_plugin.os.chown") as m_chown, mock.patch(
                    "bench.plugins.sab_plugin.subprocess.Popen", side_effect=_fake_popen
                ):
                    rec, _, span = _execute_candidate_public_only(
                        sab_dir=sab_dir,
                        attempt_dir=attempt_dir,
                        row=row,
                        attempt_idx=0,
                        uid_base=31824,
                        initial_prompt="prompt",
                        schema=None,
                        catalog_mod=catalog_mod,
                        eval_mod=eval_mod,
                        runner_mod=runner_mod,
                        feedback_mod=feedback_mod,
                        remaining_s=60.0,
                    )
                self.assertEqual(rec["execution_success"], 1)
                self.assertEqual(span.status, "ok")
                self.assertEqual(len(captured_args), 1)
                if not root_mode:
                    m_chown.assert_not_called()
                    self.assertEqual(Path(captured_args[0][1]).resolve(), (fake_glue / "rootless_sab_python.py").resolve())
                else:
                    self.assertGreater(m_chown.call_count, 0)
                    self.assertEqual(captured_args[0][1], str(sab_dir / "chroot_python.py"))

    def test_bfcl_build_env_exports_official_and_loads_tools(self) -> None:
        import importlib.util
        from unittest import mock
        from bench.plugins import bfcl_plugin

        plugin = bfcl_plugin.BFCLPlugin()
        env = plugin._build_env(Path("/tmp/fake-bfcl-root"))
        self.assertEqual(env["BENCH_BFCL_OFFICIAL"], str(bfcl_plugin.BFCL_OFFICIAL))
        self.assertEqual(env["BENCH_BFCL_GLUE_DIR"], str(bfcl_plugin.BFCL_DIR))
        with mock.patch.dict(os.environ, env, clear=False):
            spec = importlib.util.spec_from_file_location("bfcl_adapter_ut", bfcl_plugin.BFCL_DIR / "adapter.py")
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            tools = mod.documented_tool_names()
            self.assertGreater(len(tools), 100)


if __name__ == "__main__":
    unittest.main()
