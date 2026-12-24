"""Verify units, windows and device attribution with in-memory gauge fixtures."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sample_gpu


class ExporterMetricsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "metrics"
        self.config = {"rates": {
            "hbm_read": {"metric": "reads", "unit": "B/s"},
            "hbm_write": {"metric": "writes", "unit": "B/s"},
            "flops": {"metric": "operations", "unit": "FLOP/s"},
        }}

    def gauge(self, name, value, end="30", gpu="GPU-A", start="20"):
        return f'{name}{{UUID="{gpu}",window_start_ns="{start}",window_end_ns="{end}"}} {value}\n'

    def metrics(self, rows):
        self.path.write_text("".join(rows), encoding="utf-8")
        return sample_gpu.Exporter(self.path.as_uri(), self.config, "GPU-A", 1)

    def test_decimal_rate_conversion_and_matched_ratio(self):
        reader = self.metrics([self.gauge("reads", 5e9), self.gauge("writes", 3e9),
                               self.gauge("operations", 12e12),
                               self.gauge("DCGM_FI_PROF_SM_ACTIVE", 0.25)])
        values, windows, repeated = reader.read()
        self.assertEqual((5, 3, 8, 12, 1500, 25), tuple(values[key] for key in (
            "hbm_read_gbs", "hbm_write_gbs", "hbm_total_gbs", "compute_tflops", "flop_per_byte", "sm_active_pct")))
        self.assertEqual(("20", "30"), windows["flop_per_byte"])
        self.assertEqual([], repeated)
        again, _, repeated = reader.read()
        self.assertIsNone(again["flop_per_byte"])
        self.assertIn("flop_per_byte", repeated)

    def test_asynchronous_missing_and_zero_inputs(self):
        reader = self.metrics([self.gauge("reads", 3e9), self.gauge("writes", 1e9),
                               self.gauge("operations", 2e12, end="31")])
        vals, _, _ = reader.read()
        self.assertEqual(4, vals["hbm_total_gbs"])
        self.assertIsNone(vals["flop_per_byte"])
        reader = self.metrics([self.gauge("reads", 0), self.gauge("operations", 3e12)])
        self.assertIsNone(reader.read()[0]["hbm_total_gbs"])
        reader = self.metrics([self.gauge("reads", 0), self.gauge("writes", 0), self.gauge("operations", 1)])
        vals, _, _ = reader.read()
        self.assertEqual(0, vals["hbm_total_gbs"])
        self.assertIsNone(vals["flop_per_byte"])

    def test_unmatched_gpu_and_ambiguous_series(self):
        reader = self.metrics([self.gauge("reads", 2e9), self.gauge("writes", 3e9, gpu="GPU-B"),
                               self.gauge("operations", 2e12), self.gauge("operations", 4e12)])
        vals, _, _ = reader.read()
        self.assertEqual(2, vals["hbm_read_gbs"])
        for key in ("hbm_write_gbs", "hbm_total_gbs", "compute_tflops", "flop_per_byte"):
            self.assertIsNone(vals[key])


if __name__ == "__main__":
    unittest.main()
