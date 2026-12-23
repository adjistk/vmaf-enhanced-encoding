"""RD model, budget allocation, and ladder selection tests."""

import math
import pathlib
import tempfile
import unittest

from vmaf_enhanced.models import ChunkInfo
from vmaf_enhanced.optimizer.budget import TitleBudgetAllocator
from vmaf_enhanced.optimizer.model import HAS_NUMPY, RDCurveModel
from vmaf_enhanced.ladder.models import SurfacePoint
from vmaf_enhanced.ladder.selection import convex_hull_rd, select_rungs_from_hull
from vmaf_enhanced.ladder.surface import (
    rendition_dimensions,
    scale_rd_for_resolution,
)
from vmaf_enhanced.ladder.manifests import codec_string, video_range_label


def _make_records(n=10):
    records = []
    for i in range(n):
        si = 20 + i * 4
        ti = 10 + i * 2
        mean_luma = 100 + i * 3
        luma_range = 60 + i * 4
        duration = 2.0 + i * 0.5
        features = {
            "si": si,
            "ti": ti,
            "mean_luma": mean_luma,
            "luma_range": luma_range,
            "duration": duration,
        }
        sweep = []
        for crf in (18, 23, 28):
            vmaf = 102.0 - 1.1 * crf - 0.04 * si + 0.02 * mean_luma
            rate = max(50.0, 3000.0 * math.exp(-0.18 * crf) * (0.5 + si / 100.0))
            sweep.append({
                "crf": crf,
                "vmaf": vmaf,
                "bitrate_kbps": rate,
            })
        records.append({"features": features, "sweep": sweep})
    return records


@unittest.skipUnless(HAS_NUMPY, "numpy required for RDCurveModel tests")
class RDModelTest(unittest.TestCase):
    def test_fit_predict_save_load(self):
        model = RDCurveModel()
        model.fit(_make_records())
        self.assertEqual(model._training_count, 10)

        feats = _make_records(1)[0]["features"]
        vmaf = model.predict_vmaf(feats, 23)
        rate = model.predict_rate_kbps(feats, 23)
        self.assertIsNotNone(vmaf)
        self.assertIsNotNone(rate)
        self.assertGreater(rate, 0.0)
        crf = model.predict_crf(feats, 85.0, crf_range=(12, 45))
        self.assertIsInstance(crf, int)
        self.assertGreaterEqual(crf, 12)
        self.assertLessEqual(crf, 45)

        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "model.json"
            model.save(str(path))
            loaded = RDCurveModel.load(str(path))
            self.assertEqual(loaded._training_count, 10)
            self.assertAlmostEqual(
                loaded.predict_vmaf(feats, 23), vmaf, places=6
            )
            self.assertAlmostEqual(
                loaded.predict_rate_kbps(feats, 23), rate, places=6
            )

    def test_budget_allocator_returns_crf_per_chunk(self):
        model = RDCurveModel()
        model.fit(_make_records())
        chunks = [
            ChunkInfo(index=i, start_frame=i * 48, end_frame=(i + 1) * 48, fps=24)
            for i in range(3)
        ]
        feats = [r["features"] for r in _make_records(3)]
        assignments = TitleBudgetAllocator().allocate(
            chunks, feats, model, budget_kbps=500.0
        )
        self.assertEqual(set(assignments), {0, 1, 2})
        for crf in assignments.values():
            self.assertIsInstance(crf, int)
            self.assertGreaterEqual(crf, 12)
            self.assertLessEqual(crf, 45)


class LadderLogicTest(unittest.TestCase):
    def test_convex_hull_drops_dominated_points(self):
        surface = [
            SurfacePoint(720, 1280, 20, 80.0, 1000.0),
            SurfacePoint(720, 1280, 24, 70.0, 500.0),
            SurfacePoint(720, 1280, 26, 60.0, 500.0),
            SurfacePoint(1080, 1920, 18, 85.0, 1500.0),
            SurfacePoint(1080, 1920, 16, 90.0, 2000.0),
            SurfacePoint(720, 1280, 22, 75.0, 1200.0),
        ]
        hull = convex_hull_rd(surface)
        self.assertEqual([p.bitrate_kbps for p in hull], [500.0, 1000.0, 1500.0, 2000.0])
        self.assertEqual([p.vmaf for p in hull], [70.0, 80.0, 85.0, 90.0])

    def test_select_rungs(self):
        hull = [
            SurfacePoint(720, 1280, 24, 70.0, 500.0),
            SurfacePoint(720, 1280, 20, 80.0, 1000.0),
            SurfacePoint(1080, 1920, 18, 85.0, 1500.0),
            SurfacePoint(1080, 1920, 16, 90.0, 2000.0),
        ]
        selected = select_rungs_from_hull(hull, [75.0, 85.0, 95.0])
        self.assertEqual([t for t, _ in selected], [75.0, 85.0, 95.0])
        self.assertEqual(
            [p.bitrate_kbps for _, p in selected], [1000.0, 1500.0, 2000.0]
        )

    def test_surface_scaling_and_dimensions(self):
        self.assertEqual(rendition_dimensions(720, 1920, 1080), (1280, 720))
        vmaf, rate = scale_rd_for_resolution(90.0, 1000.0, 0.5, 0.2)
        self.assertAlmostEqual(vmaf, 90.0 - 12.0 * 0.75 * 0.7)
        self.assertAlmostEqual(rate, 1000.0 * 0.5 ** 1.5)
        self.assertEqual(scale_rd_for_resolution(90.0, 1000.0, 1.0, 0.2), (90.0, 1000.0))

    def test_codec_string_and_range_label(self):
        self.assertEqual(codec_string("libx264", 720), "avc1.64001f")
        self.assertEqual(codec_string("libx264", 1080), "avc1.640028")
        self.assertEqual(codec_string("libx265", 1080), "hvc1.1.6.L120.90")
        self.assertTrue(codec_string("libsvtav1", 1080).startswith("av01."))
        self.assertEqual(video_range_label({"color_trc": "smpte2084"}), "PQ")
        self.assertEqual(video_range_label({"color_trc": "arib-std-b67"}), "HLG")
        self.assertEqual(video_range_label({}), "SDR")


if __name__ == "__main__":
    unittest.main()
