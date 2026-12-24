"""Boundary cases shared by arbitrary task timelines."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import render_waveform as wave


def trace(tasks, unit="ns"):
    return {"schema_version": 1, "title": "trace", "time_unit": unit, "tasks": tasks}


def task(name, start, end, events=()):
    return {"id": name, "label": name, "start": start, "end": end, "events": list(events)}


class TimelineTest(unittest.TestCase):
    def test_integer_origin_and_open_ends(self):
        origin = 1_900_000_000_000_000_000
        event = {"type": "span", "label": "wait", "category": "external", "start": str(origin + 2), "end": None}
        marker = {"type": "marker", "label": "arrived", "category": "external", "at": origin + 3}
        raw = trace([task("first", str(origin), None, [event, marker]), task("second", origin + 1, origin + 4)])
        result = wave.normalize_trace(raw)
        first, second = result["tasks"]
        self.assertEqual((first["start"], first["end"]), (0, None))
        self.assertEqual((second["start"], second["end"], second["events"]), (1, 4, []))
        self.assertEqual((first["events"][0]["start"], first["events"][0]["end"]), (2, None))
        self.assertEqual(first["events"][1]["at"], 3)
        self.assertEqual(raw["tasks"][0]["start"], str(origin))

    def test_csv_event_before_its_task_and_units(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "cold-chain.csv")
            source.write_text(
                'type,task_id,label,category,start,end,at,track,metadata\n'
                'marker,A,unsealed,door,,,-2,,\n'
                'span,A,cooling,fridge,-2,,,,\n'
                'task,A,crate,,-3,4,,,"{""batch"":2}"\n',
                encoding="utf-8-sig",
            )
            data = wave.normalize_trace(wave.read_csv(source, "ms"))
        lane = data["tasks"][0]
        self.assertEqual((lane["start"], lane["end"]), (0, 7_000_000))
        self.assertEqual(lane["events"][0]["at"], 1_000_000)
        self.assertIsNone(lane["events"][1]["end"])
        self.assertEqual(lane["metadata"]["batch"], 2)

    def test_rejects_invalid_envelopes_conflicting_ids_and_inexact_ranges(self):
        marker = {"type": "marker", "category": "build", "label": "done", "at": 3}
        for tasks in (
            [], [task("a", 2, 1)], [task("a", True, 1)], [task("a", 1, 2, [marker])],
            [task("a", 0, 0), task("a", 1, 2)], [task("a", 0, wave.MAX_SAFE_INTEGER + 1)],
            [task("a", 0, 0, [dict(marker, type="bad")])],
        ):
            with self.subTest(tasks=tasks), self.assertRaises(ValueError):
                wave.normalize_trace(trace(tasks))

    def test_payload_stays_data_when_it_contains_script_delimiters(self):
        value = '</script><script>alert(1)</script>&\u2028'
        template = '<script type="application/json">__WAVEFORM_DATA__</script>'
        html = wave.render_html({"x": value}, template)
        self.assertEqual(html.count("</script>"), 1)
        self.assertNotIn("<script>alert", html)
        self.assertEqual(json.loads(html.split(">", 1)[1].rsplit("<", 1)[0]), {"x": value})


if __name__ == "__main__":
    unittest.main()
