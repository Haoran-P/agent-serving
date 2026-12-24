import gzip
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chrome_trace import load_chrome_trace
from render_waveform import normalize_trace


class ChromeImportTest(unittest.TestCase):
    def test_large_clock_preserves_single_nanosecond_and_named_tracks(self):
        payload = b'''{"traceEvents":[
          {"ph":"M","pid":3,"name":"process_name","args":{"name":"worker"}},
          {"ph":"M","pid":3,"tid":4,"name":"thread_name","args":{"name":"disk"}},
          {"ph":"B","pid":3,"tid":4,"name":"read","ts":1790000000000000.001},
          {"ph":"i","pid":3,"tid":4,"name":"item","ts":1790000000000000.002},
          {"ph":"E","pid":3,"tid":4,"ts":1790000000000000.003},
          {"ph":"B","pid":5,"tid":4,"name":"next","ts":1790000000000000.004}
        ]}'''
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "work.json.gz"
            file.write_bytes(gzip.compress(payload))
            closed, unfinished = normalize_trace(load_chrome_trace(file))["tasks"]
        self.assertEqual((closed["label"], closed["start"], closed["end"]), ("worker", 0, 2))
        self.assertEqual(closed["events"][0]["track"], "disk")
        self.assertEqual(closed["events"][1]["at"], 1)
        self.assertEqual(unfinished["start"], 3)
        self.assertIsNone(unfinished["end"])

    def test_end_from_another_thread_cannot_close_the_span(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "work.json"
            file.write_text('[{"ph":"B","pid":1,"tid":1,"ts":0},'
                            '{"ph":"E","pid":1,"tid":2,"ts":10}]', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "end without matching begin"):
                load_chrome_trace(file)
