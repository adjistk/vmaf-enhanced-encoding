"""CSV export and results-CSV parsing tests."""

import csv
import pathlib
import tempfile
import unittest

from vmaf_enhanced.models import ChunkInfo, ChunkOptimResult, QualityResult
from vmaf_enhanced.reporting.csv_export import (
    export_chunk_csv,
    export_csv,
    export_prediction_accuracy_csv,
)
from vmaf_enhanced.reporting.csv_plots import rows_to_series


class ReportingTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_export_csv(self):
        path = self.tmp / "results.csv"
        result = QualityResult(
            label="crf23",
            bitrate_kbps=1234.567,
            crf=23,
            vmaf=93.12345,
            psnr=40.0,
            ssim=0.95,
            file_size_bytes=1000,
        )
        export_csv([result], str(path))
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["label"], "crf23")
        self.assertEqual(rows[0]["bitrate_kbps"], "1234.57")
        self.assertEqual(rows[0]["vmaf"], "93.1235")
        self.assertEqual(rows[0]["crf"], "23")

    def test_export_chunk_csv_and_prediction_accuracy(self):
        chunk = ChunkInfo(index=0, start_frame=0, end_frame=48, fps=24.0)
        optimal = QualityResult(label="crf23", bitrate_kbps=1000.0, crf=23)
        cr = ChunkOptimResult(
            chunk=chunk,
            optimal=optimal,
            final_encoded_path="chunk_0000.mp4",
            vmaf=92.0,
            psnr=40.0,
            bitrate_kbps=1010.0,
            predicted_vmaf=90.0,
        )
        chunk_path = self.tmp / "chunks.csv"
        export_chunk_csv([cr], str(chunk_path))
        with open(chunk_path, newline="", encoding="utf-8") as f:
            chunk_rows = list(csv.DictReader(f))
        self.assertEqual(len(chunk_rows), 1)
        self.assertEqual(chunk_rows[0]["chunk_index"], "0")
        self.assertEqual(chunk_rows[0]["optimal_crf"], "23")
        self.assertEqual(chunk_rows[0]["frame_count"], "48")

        acc_path = self.tmp / "accuracy.csv"
        export_prediction_accuracy_csv([cr], str(acc_path))
        with open(acc_path, newline="", encoding="utf-8") as f:
            acc_rows = list(csv.DictReader(f))
        self.assertEqual(len(acc_rows), 2)
        self.assertEqual(acc_rows[0]["predicted_crf"], "23")
        self.assertAlmostEqual(float(acc_rows[0]["vmaf_error"]), 2.0)
        self.assertEqual(acc_rows[1]["chunk_index"], "SUMMARY")
        self.assertIn("MAE=", acc_rows[1]["predicted_vmaf"])

    def test_chunk_csv_reports_effective_target_and_tail_stats(self):
        chunk = ChunkInfo(index=0, start_frame=0, end_frame=48, fps=24.0)
        optimal = QualityResult(
            label="crf28", bitrate_kbps=1000.0, crf=28,
            vmaf=97.5, vmaf_p1=95.6, vmaf_p5=96.4,
        )
        cr = ChunkOptimResult(
            chunk=chunk, optimal=optimal, final_encoded_path="chunk_0000.mp4",
            vmaf=97.4, bitrate_kbps=1010.0,
        )
        chunk_path = self.tmp / "chunks.csv"
        export_chunk_csv([cr], str(chunk_path))
        with open(chunk_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows[0]["effective_target_vmaf"], "97.5")
        self.assertEqual(rows[0]["vmaf_p1"], "95.6")
        self.assertEqual(rows[0]["vmaf_p5"], "96.4")

    def test_rows_to_series(self):
        rows = [
            {"bitrate_kbps": "2000", "vmaf": "95", "psnr": "42"},
            {"bitrate_kbps": "500", "vmaf": "80", "psnr": "35"},
        ]
        series = rows_to_series(rows, "H.264")
        self.assertEqual(series.label, "H.264")
        self.assertEqual(series.bitrates, [500.0, 2000.0])
        self.assertEqual(series.scores["vmaf"], [80.0, 95.0])
        self.assertEqual(series.points("vmaf"), ([500.0, 2000.0], [80.0, 95.0]))


if __name__ == "__main__":
    unittest.main()
