"""Regression checks for independent immediate and scheduled task launches."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_agent_metrics


class TaskDispatchTests(unittest.TestCase):
    def test_fast_runner_can_start_before_peer_opens_its_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "gpu-initial.csv").write_text("0, gpu-for-test, 0\n")
            (root / "gpu-samples.jsonl").write_text('{"type":"sample"}\n')
            slow_ready = threading.Event()
            fast_started = threading.Event()
            real_open = Path.open

            def open_log(path, *args, **kwargs):
                if path == root / "slow-case.log":
                    slow_ready.set()
                    self.assertTrue(fast_started.wait(3), "Fast task waited for its peer")
                return real_open(path, *args, **kwargs)

            def run(args, **kwargs):
                if args == ["fast"]:
                    self.assertTrue(slow_ready.wait(3))
                    fast_started.set()
                return subprocess.CompletedProcess(args, 0)

            def response(url, timeout):
                data = b'{"data":[{"id":"qwen"}]}' if url.endswith("/models") else b""
                return io.BytesIO(data)

            manifest = {"model": "qwen", "endpoint": "http://test",
                        "tasks": [{"key": k, "args": [k]} for k in ("slow", "fast")]}
            with patch.object(Path, "open", open_log), patch.object(run_agent_metrics, "urlopen", response), \
                    patch.object(subprocess, "Popen"), patch.object(subprocess, "run", run):
                run_agent_metrics.launch(root, manifest)
            windows = {r["key"]: r for r in json.loads((root / "task-windows.json").read_text())}
            self.assertLess(windows["fast"]["start_ns"], windows["slow"]["start_ns"])
            self.assertTrue(all(r["exit_code"] == 0 for r in windows.values()))

    def test_disagreeing_service_policy_fails_before_submitting_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "serving-policy.json").write_text('{"initial_gate": 2}')
            with self.assertRaisesRegex(ValueError, "first-request policy"):
                run_agent_metrics.launch(root, {"tasks": [{"key": "swe"}], "initial_gate": 0})

    def test_unsorted_schedule_releases_an_equal_time_burst_while_first_task_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "gpu-initial.csv").write_text("0, gpu-for-test, 0\n")
            (root / "gpu-samples.jsonl").write_text('{"type":"sample"}\n')
            # Put the immediate task between two items assigned the same future offset.
            tasks = [
                {"key": "burst-a", "args": ["burst-a"], "offset_s": 0.04},
                {"key": "first", "args": ["first"]},
                {"key": "burst-b", "args": ["burst-b"], "offset_s": 0.04},
            ]
            started = {task["key"]: threading.Event() for task in tasks}

            def run(args, **kwargs):
                started[args[0]].set()
                # A completion-driven producer would block here before it could send the later tasks.
                for name, event in started.items():
                    self.assertTrue(event.wait(3), f"{name} did not start while {args[0]} was running")
                return subprocess.CompletedProcess(args, 0)

            def response(url, timeout):
                data = b'{"data":[{"id":"qwen"}]}' if url.endswith("/models") else b""
                return io.BytesIO(data)

            manifest = {"model": "qwen", "endpoint": "http://test", "tasks": tasks}
            with patch.object(run_agent_metrics, "urlopen", response), \
                    patch.object(subprocess, "Popen"), patch.object(subprocess, "run", run):
                run_agent_metrics.launch(root, manifest)

            origin = json.loads((root / "run-start.json").read_text())["monotonic_ns"]
            records = json.loads((root / "task-windows.json").read_text())
            self.assertEqual([row["key"] for row in records], [task["key"] for task in tasks])
            by_key = {row["key"]: row for row in records}
            for row, task in zip(records, tasks):
                offset = task.get("offset_s", 0)
                self.assertEqual(row["offset_s"], offset)
                self.assertEqual(row["planned_ns"], origin + round(offset * 1_000_000_000))
                self.assertLessEqual(row["planned_ns"], row["submitted_ns"])
                self.assertLessEqual(row["submitted_ns"], row["start_ns"])
                self.assertLessEqual(row["start_ns"], row["end_ns"])
                self.assertEqual(row["exit_code"], 0)
                self.assertEqual(json.loads((root / (task["key"] + "-exit.json")).read_text()), row)
            for key in ("burst-a", "burst-b"):
                self.assertLess(by_key["first"]["submitted_ns"], by_key[key]["submitted_ns"])
                self.assertLess(by_key[key]["start_ns"], by_key["first"]["end_ns"])

    def test_invalid_offsets_are_rejected_before_a_task_can_start(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(run_agent_metrics, "urlopen") as endpoint:
            root = Path(directory)
            for offset in (-0.1, float("nan"), float("inf"), float("-inf"), True, None, "1"):
                with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "offset_s"):
                    run_agent_metrics.launch(root, {"tasks": [{"key": "bad", "offset_s": offset}]})
            endpoint.assert_not_called()
            self.assertFalse((root / "run-start.json").exists())
