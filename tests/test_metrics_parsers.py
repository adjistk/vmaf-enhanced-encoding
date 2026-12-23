"""Metric parser tests using synthetic logs."""

import json
import pathlib
import tempfile
import unittest

from vmaf_enhanced.metrics.avqt import parse_avqt_csv
from vmaf_enhanced.metrics.parsers import (
    merge_stats_metrics,
    parse_psnr_stats,
    parse_ssim_stats,
)
from vmaf_enhanced.metrics.vmaf import is_vmaf_model_error, parse_vmaf_log


class MetricsParsersTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_psnr_and_ssim_stats(self):
        psnr_file = self.tmp / "psnr.log"
        psnr_file.write_text(
            "n:1 mse_avg:10.0 psnr_y:40.5 psnr_u:42.0\n"
            "n:2 mse_avg:20.0 psnr_y:37.5 psnr_u:40.0\n",
            encoding="utf-8",
        )
        ssim_file = self.tmp / "ssim.log"
        ssim_file.write_text(
            "n:1 Y:0.950 All:0.940\n"
            "n:2 Y:0.910 All:0.900\n",
            encoding="utf-8",
        )
        self.assertEqual(parse_psnr_stats(str(psnr_file)), [40.5, 37.5])
        self.assertEqual(parse_ssim_stats(str(ssim_file)), [0.95, 0.91])

        merged = merge_stats_metrics({}, str(psnr_file), str(ssim_file))
        self.assertAlmostEqual(merged["psnr"], 39.0)
        self.assertAlmostEqual(merged["ssim"], 0.93)
        self.assertEqual(merged["psnr_frames"], [40.5, 37.5])
        self.assertEqual(merged["ssim_frames"], [0.95, 0.91])

    def test_vmaf_json_parser(self):
        path = self.tmp / "vmaf.json"
        path.write_text(
            json.dumps({
                "frames": [
                    {"metrics": {"vmaf": 95.0, "psnr_y": 42.0, "float_ssim": 0.98}},
                    {"metrics": {"vmaf": 91.0, "psnr_y": 40.0, "float_ssim": 0.96}},
                ],
                "pooled_metrics": {
                    "vmaf": {"mean": 93.0},
                    "psnr_y": {"mean": 41.0},
                    "float_ssim": {"mean": 0.97},
                },
            }),
            encoding="utf-8",
        )
        parsed = parse_vmaf_log(str(path))
        self.assertEqual(parsed["vmaf_frames"], [95.0, 91.0])
        self.assertAlmostEqual(parsed["vmaf"], 93.0)
        self.assertAlmostEqual(parsed["psnr"], 41.0)
        self.assertAlmostEqual(parsed["ssim"], 0.97)

    def test_avqt_csv_parser(self):
        path = self.tmp / "avqt.csv"
        path.write_text("frame,avqt\n0,80\n1,90\n", encoding="utf-8")
        parsed = parse_avqt_csv(str(path))
        self.assertEqual(parsed["avqt_frames"], [80.0, 90.0])
        self.assertAlmostEqual(parsed["avqt"], 85.0)
        self.assertEqual(parse_avqt_csv(str(self.tmp / "missing.csv")), {})

    def test_vmaf_model_error_detection(self):
        self.assertTrue(is_vmaf_model_error("ERROR: could not read model config"))
        self.assertTrue(is_vmaf_model_error("failed to load model"))
        self.assertFalse(is_vmaf_model_error("CUDA out of memory"))


if __name__ == "__main__":
    unittest.main()
