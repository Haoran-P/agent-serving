import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from merge_gpu_metrics import join
from render_waveform import normalize_trace


class GpuMetricsTest(unittest.TestCase):
    def setUp(self):
        self.base = 25_922_437_643_486_135
        self.task = {"schema_version": 1, "title": "fresh", "time_unit": "ns", "tasks": [
            {"id": "t", "label": "t", "start": 0, "end": 1_000, "events": []}],
            "metadata": {"origin_monotonic_ns": str(self.base)}}
        self.identity = {"gpu_uuid": "GPU-a", "boot_id": "boot-a", "hostname": "host-a"}
        self.header = dict(self.identity, type="header", interval_ns=10, metrics=[
            {"id": "bw", "label": "DRAM", "unit": "GB/s"}])

    def samples(self):
        yield self.header
        for offset, value in [(-10, 8), (5, 0), (15, None), (35, 9.5), (1100, 2)]:
            yield {"type": "sample", "monotonic_ns": self.base + offset, "values": {"bw": value}}

    def test_join_clips_the_exact_run_and_preserves_missing_values(self):
        merged = join(self.task, self.samples(), self.identity)
        self.assertEqual(merged["metrics"][0]["samples"],
                         [{"at": 5, "value": 0}, {"at": 15, "value": None}, {"at": 35, "value": 9.5}])
        self.assertEqual(merged["metadata"]["gpu_capture"]["sample_counts"],
                         {"before": 1, "inside": 3, "after": 1})

    def test_explicit_origin_keeps_gpu_measurements_before_task_launch(self):
        self.task["observation_start"]=0
        self.task["tasks"][0]["start"]=30
        result=normalize_trace(join(self.task,self.samples(),self.identity))
        self.assertEqual(result["tasks"][0]["start"],30)
        self.assertEqual([p["at"] for p in result["metrics"][0]["samples"]],[5,15,35])

    def test_rejects_wrong_gpu_boot_and_host(self):
        for key in self.identity:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                join(self.task, self.samples(), dict(self.identity, **{key: "elsewhere"}))

    def test_old_data_and_mixed_clock_normalization(self):
        self.assertNotIn("metrics", normalize_trace(self.task))
        doc = copy.deepcopy(self.task)
        doc.update(time_unit="us", metrics=[{"id": "bw", "label": "DRAM", "unit": "GB/s",
                   "interval_ns": 500, "samples": [{"at": str(self.base - 1), "value": 7}]}])
        doc["tasks"][0].update(start=str(self.base), end=str(self.base + 50))
        output = normalize_trace(doc)
        self.assertEqual(output["tasks"][0]["start"], 1000)
        self.assertEqual(output["metrics"][0]["samples"][0]["at"], 0)
        self.assertEqual(output["metrics"][0]["interval_ns"], 500)

    def test_rejects_duplicate_sample_times(self):
        doc = join(self.task, self.samples(), self.identity)
        doc["metrics"][0]["samples"][1]["at"] = doc["metrics"][0]["samples"][0]["at"]
        with self.assertRaisesRegex(ValueError, "increase strictly"):
            normalize_trace(doc)
