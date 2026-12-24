import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


def load_probe():
    path = Path(__file__).resolve().parents[1] / "adapters/tac_worker_probe.py"
    spec = importlib.util.spec_from_file_location("tac_worker_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RecordProbeTest(unittest.TestCase):
    def test_native_arguments_return_value_and_exceptional_restoration(self):
        calls = []
        def record(log_path, event, **data):
            calls.append((log_path, event, data))
            return len(calls)
        def unused(*args):
            raise AssertionError("This test only calls record")
        class Tools:
            invoke = unused
        worker = SimpleNamespace(record=record, model_run=unused, model_call=unused,
                                 DataTools=Tools, score=unused)
        events = []
        with self.assertRaisesRegex(RuntimeError, "exit"):
            with load_probe().instrument(worker, events.append):
                self.assertEqual(worker.record("trace", "webdav", path="/artifact"), 1)
                self.assertEqual(worker.record(log_path="trace", event="tool_call",
                                               name="example", context=3), 2)
                raise RuntimeError("exit")
        self.assertIs(worker.record, record)
        self.assertIs(worker.model_call, unused)
        self.assertEqual(calls, [("trace", "webdav", {"path": "/artifact"}),
                                 ("trace", "tool_call", {"name": "example", "context": 3})])
        self.assertEqual([event["label"] for event in events], ["example"])
