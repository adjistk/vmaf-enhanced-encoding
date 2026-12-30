"""Tests for per-chunk automatic quality criterion and adaptive CRF search."""

import unittest

from vmaf_enhanced.models import QualityResult
from vmaf_enhanced.optimizer.auto_quality import (
    Criterion,
    build_training_anchors,
    compute_frame_stats,
    quality_result_to_point,
    resolve_crf_candidates,
    search_adaptive_crf,
    select_auto_point,
)


def _pt(crf, bitrate, vmaf, p1):
    return {
        "crf": crf, "bitrate_kbps": bitrate, "vmaf": vmaf,
        "vmaf_p1": p1, "vmaf_p5": p1, "vmaf_min": p1,
    }


class FrameStatsTest(unittest.TestCase):
    def test_percentiles_match_linear_interpolation(self):
        stats = compute_frame_stats([90.0, 92.0, 94.0, 95.0, 96.0, 97.0, 98.0, 99.0, 100.0, 99.5])
        self.assertAlmostEqual(stats["vmaf_min"], 90.0)
        # rank for P1 = (10-1)*0.01 = 0.09 -> 90 + (92-90)*0.09
        self.assertAlmostEqual(stats["vmaf_p1"], 90.18, places=2)
        # rank for P5 = (10-1)*0.05 = 0.45 -> 92 + (94-92)*0.45
        self.assertAlmostEqual(stats["vmaf_p5"], 90.9, places=2)

    def test_empty_and_non_finite_inputs(self):
        self.assertEqual(
            compute_frame_stats([]),
            {"vmaf_p1": None, "vmaf_p5": None, "vmaf_min": None},
        )
        stats = compute_frame_stats([float("nan"), float("inf"), 95.0])
        self.assertAlmostEqual(stats["vmaf_min"], 95.0)
        self.assertAlmostEqual(stats["vmaf_p1"], 95.0)


class SelectAutoPointTest(unittest.TestCase):
    def test_prefers_lowest_bitrate_point_meeting_tail_floor(self):
        crit = Criterion(tail_percentile=1.0, tail_min_vmaf=95.0)
        points = [
            _pt(26, 3000.0, 99.5, 98.4),
            _pt(28, 2000.0, 99.1, 97.0),
            # mean 98.5 is high but tail P1 is below floor -> must be rejected
            _pt(30, 1000.0, 98.5, 93.0),
        ]
        sel = select_auto_point(points, crit)
        self.assertTrue(sel.met_floor)
        self.assertEqual(sel.reason, "tail_floor")
        self.assertEqual(sel.point["crf"], 28)
        self.assertAlmostEqual(sel.effective_target, 99.1)

    def test_plateau_fallback_selects_knee_when_floor_unreachable(self):
        crit = Criterion(tail_percentile=1.0, tail_min_vmaf=99.0, plateau_slope=0.05)
        points = [
            _pt(10, 25000.0, 98.5, 94.0),
            _pt(20, 9000.0, 98.1, 93.5),
            _pt(30, 3000.0, 97.0, 92.0),
            _pt(40, 900.0, 94.0, 88.0),
        ]
        sel = select_auto_point(points, crit)
        self.assertFalse(sel.met_floor)
        self.assertEqual(sel.reason, "plateau")
        # 10->20 gain 0.4/10 = 0.04 < 0.05 -> stop at CRF 20
        self.assertEqual(sel.point["crf"], 20)
        self.assertAlmostEqual(sel.effective_target, 98.1)

    def test_plateau_fallback_keeps_paying_when_gain_exceeds_threshold(self):
        crit = Criterion(tail_percentile=1.0, tail_min_vmaf=99.5, plateau_slope=0.05)
        points = [
            _pt(10, 25000.0, 99.0, 94.0),
            _pt(30, 3000.0, 97.0, 92.0),
            _pt(40, 900.0, 94.0, 88.0),
        ]
        sel = select_auto_point(points, crit)
        self.assertFalse(sel.met_floor)
        self.assertEqual(sel.point["crf"], 10)

    def test_missing_tail_stat_points_excluded(self):
        crit = Criterion()
        points = [
            {"crf": 20, "bitrate_kbps": 5000.0, "vmaf": 99.5},
            _pt(30, 1000.0, 97.0, 95.5),
        ]
        sel = select_auto_point(points, crit)
        self.assertEqual(sel.point["crf"], 30)
        self.assertIsNone(select_auto_point([points[0]], crit))

    def test_single_point(self):
        sel = select_auto_point([_pt(28, 2000.0, 99.0, 93.0)], Criterion())
        self.assertEqual(sel.point["crf"], 28)
        self.assertFalse(sel.met_floor)


class AdaptiveSearchTest(unittest.TestCase):
    @staticmethod
    def _make_probe(floor_crf=28, fail_crfs=(), candidates=None, saturate=False):
        calls = []

        def fake_vmaf(crf):
            if saturate:
                # mean curve pins at ~98.5 near low CRF; tail floor unreachable
                mean = 98.5 - 0.001 * max(0, crf - 12) ** 1.3
                p1 = 92.0
            else:
                if crf <= floor_crf:
                    mean = 99.5 - 0.01 * crf
                    p1 = 97.0
                else:
                    mean = 98.8 - 0.25 * (crf - floor_crf)
                    p1 = 94.0 - 0.2 * (crf - floor_crf)
            return mean, p1

        def probe(crfs):
            calls.append(list(crfs))
            out = []
            for crf in crfs:
                if crf in fail_crfs:
                    continue
                mean, p1 = fake_vmaf(crf)
                out.append(QualityResult(
                    label=f"crf{crf}", bitrate_kbps=1000.0 * (1.3 ** (44 - crf)),
                    crf=crf, vmaf=mean, vmaf_p1=p1, vmaf_p5=p1, vmaf_min=p1,
                ))
            return out

        return probe, calls

    def test_adaptive_matches_full_sweep_and_probes_less(self):
        crit = Criterion()
        candidates = list(range(10, 45))
        probe, calls = self._make_probe(floor_crf=28)
        results, chosen, info = search_adaptive_crf(candidates, probe, crit)
        self.assertEqual(chosen.crf, 28)
        self.assertTrue(info["selection"].met_floor)
        self.assertLess(len(info["probed_crfs"]), 12)
        all_probed = [c for batch in calls for c in batch]
        self.assertEqual(len(all_probed), len(set(all_probed)))
        self.assertEqual(len(all_probed), len(info["probed_crfs"]))
        self.assertTrue(all(a.crf != b.crf for i, a in enumerate(results)
                            for b in results[i + 1:]))

    def test_all_pass_picks_cheapest_candidate(self):
        crit = Criterion()
        candidates = list(range(10, 45))
        probe, calls = self._make_probe(floor_crf=44)
        results, chosen, info = search_adaptive_crf(candidates, probe, crit)
        self.assertEqual(chosen.crf, 44)
        # coarse probe includes the cheapest candidate; no refinement needed
        self.assertEqual(len(info["probed_crfs"]), 4)

    def test_all_fail_uses_plateau_fallback(self):
        crit = Criterion(tail_min_vmaf=95.0, plateau_slope=0.05)
        candidates = list(range(10, 45))
        probe, calls = self._make_probe(saturate=True)
        results, chosen, info = search_adaptive_crf(candidates, probe, crit)
        self.assertFalse(info["selection"].met_floor)
        self.assertEqual(info["selection"].reason, "plateau")
        self.assertIsNotNone(chosen)
        self.assertTrue(candidates[0] <= chosen.crf <= candidates[-1])

    def test_failed_probe_batch_is_skipped_without_duplicates(self):
        crit = Criterion()
        candidates = list(range(10, 45))
        probe, calls = self._make_probe(floor_crf=28, fail_crfs=(29,))
        results, chosen, info = search_adaptive_crf(candidates, probe, crit)
        self.assertIsNotNone(chosen)
        self.assertNotEqual(chosen.crf, 29)
        self.assertIn(29, info["failed_crfs"])
        all_probed = [c for batch in calls for c in batch]
        self.assertEqual(len(all_probed), len(set(all_probed)))

    def test_empty_candidates(self):
        results, chosen, info = search_adaptive_crf([], lambda c: [], Criterion())
        self.assertEqual(results, [])
        self.assertIsNone(chosen)
        self.assertEqual(info["probed_crfs"], [])

    def test_training_anchors_are_probed_and_refined(self):
        crit = Criterion()
        candidates = list(range(10, 45))
        anchors = build_training_anchors(candidates, step=6)
        self.assertEqual(anchors, [10, 16, 22, 28, 34, 40, 44])
        probe, calls = self._make_probe(floor_crf=28)
        results, chosen, info = search_adaptive_crf(
            candidates, probe, crit, anchors=anchors
        )
        self.assertEqual(chosen.crf, 28)
        # First batch must be exactly the anchors (wide RD-curve coverage row).
        self.assertEqual(calls[0], anchors)
        for a in anchors:
            self.assertIn(a, info["probed_crfs"])
        # 7 anchors + adaptive refinement around the 28/34 bracket.
        self.assertLessEqual(len(info["probed_crfs"]), 11)
        self.assertEqual(len(info["probed_crfs"]), len(set(info["probed_crfs"])))


class CandidateResolutionTest(unittest.TestCase):
    def test_training_anchor_builder(self):
        self.assertEqual(build_training_anchors([], 6), [])
        self.assertEqual(build_training_anchors([10, 11, 12, 13, 14], 6),
                         [10, 11, 12, 13, 14])
        self.assertEqual(
            build_training_anchors(list(range(10, 45)), 6),
            [10, 16, 22, 28, 34, 40, 44],
        )
        # Explicit even candidate list keeps only candidates on the step grid.
        self.assertEqual(
            build_training_anchors(list(range(10, 45, 2)), 6),
            [10, 16, 22, 28, 34, 40, 44],
        )
        self.assertEqual(build_training_anchors(list(range(10, 45)), 2),
                         list(range(10, 45, 2)))
        self.assertEqual(build_training_anchors([30, 31, 32, 33, 34], 6),
                         [30, 31, 32, 33, 34])

    def test_explicit_crfs_win_over_range(self):
        self.assertEqual(resolve_crf_candidates([30, 20, 30], (10, 44)), [20, 30])
        self.assertEqual(
            resolve_crf_candidates([], (10, 14)), [10, 11, 12, 13, 14]
        )

    def test_quality_result_conversion(self):
        r = QualityResult(
            label="crf28", bitrate_kbps=1000.0, crf=28, vmaf=97.5,
            vmaf_frames=[90.0] * 10 + [99.0] * 90,
        )
        p = quality_result_to_point(r)
        self.assertEqual(p["crf"], 28)
        self.assertAlmostEqual(p["vmaf_min"], 90.0)
        self.assertIsNotNone(p["vmaf_p1"])


if __name__ == "__main__":
    unittest.main()
