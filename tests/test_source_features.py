"""Shot feature extraction command construction and parsing tests."""

import os
import subprocess
import tempfile
import unittest
from unittest import mock

from vmaf_enhanced.models import (
    ChunkInfo,
    ChunkOptimResult,
    DynamicOptimizerConfig,
    EvalConfig,
    QualityResult,
)
from vmaf_enhanced.optimizer import dynamic
from vmaf_enhanced.source.features import (
    FEATURE_MAX_WIDTH,
    FEATURE_SAMPLE_FPS,
    extract_shot_features,
)


def _metadata_stdout(yavg, ydif=None, ymin=None, ymax=None):
    lines = [f"lavfi.signalstats.YAVG={v}" for v in yavg]
    for key, values in (("YDIF", ydif), ("YMIN", ymin), ("YMAX", ymax)):
        if values is not None:
            lines.extend(f"lavfi.signalstats.{key}={v}" for v in values)
    return "\n".join(lines) + "\n"


class SourceFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = os.path.join(self.tmp.name, "source.mp4")
        with open(self.src, "w") as f:
            f.write("src")
        self.chunk = ChunkInfo(
            index=2,
            start_frame=30,
            end_frame=90,
            fps=30.0,
            source_path=self.src,
        )
        self.cfg = EvalConfig(reference=self.src, ffmpeg_path="ffmpeg")

    def _run_with_mock(self):
        calls = []

        def fake_run(cmd, **run_kwargs):
            calls.append(cmd)
            vf = cmd[cmd.index("-vf") + 1]
            if "sobel" in vf:
                stdout = _metadata_stdout([20.0, 30.0])
            else:
                stdout = _metadata_stdout([100.0, 110.0], [3.0, 5.0], [16.0, 16.0], [216.0, 216.0])
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

        with mock.patch("vmaf_enhanced.source.features.subprocess.run", side_effect=fake_run):
            features = extract_shot_features(self.chunk, self.cfg)
        return features, calls

    def test_default_source_window_and_filters(self):
        features, calls = self._run_with_mock()
        self.assertEqual(len(calls), 2)

        first, second = calls
        for cmd in (first, second):
            self.assertIn("-ss", cmd)
            self.assertEqual(cmd[cmd.index("-ss") + 1], "1.0")
            self.assertIn("-t", cmd)
            self.assertEqual(cmd[cmd.index("-t") + 1], "2.0")
            self.assertEqual(cmd[cmd.index("-i") + 1], self.src)

        vf1 = first[first.index("-vf") + 1]
        vf2 = second[second.index("-vf") + 1]
        for vf in (vf1, vf2):
            self.assertIn(f"fps={FEATURE_SAMPLE_FPS:g}", vf)
            self.assertIn(f"min({FEATURE_MAX_WIDTH},iw)", vf)
            self.assertIn("signalstats", vf)
        self.assertIn("format=gray,sobel", vf2)

        self.assertAlmostEqual(features["mean_luma"], 105.0)
        self.assertAlmostEqual(features["ti"], 4.0)
        self.assertAlmostEqual(features["luma_range"], 200.0)
        self.assertAlmostEqual(features["si"], 25.0)

    def test_missing_source_returns_none_features(self):
        self.chunk.source_path = os.path.join(self.tmp.name, "missing.mp4")
        with mock.patch("vmaf_enhanced.source.features.subprocess.run") as run:
            features = extract_shot_features(self.chunk, self.cfg)
        run.assert_not_called()
        self.assertIsNone(features["si"])
        self.assertIsNone(features["ti"])
        self.assertIsNone(features["mean_luma"])


class PostProcessFeaturesTest(unittest.TestCase):
    def test_post_process_extracts_features_from_exact_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "source.mp4")
            final = os.path.join(tmp, "chunk_0000_final.mp4")
            for path in (src, final):
                with open(path, "w") as f:
                    f.write("x")

            chunk = ChunkInfo(index=0, start_frame=0, end_frame=30, fps=30.0,
                              source_path=src)
            cfg = EvalConfig(reference=src, ffmpeg_path="ffmpeg")
            do_cfg = DynamicOptimizerConfig(export_training_data=True, chunk_dir=tmp)
            cr = ChunkOptimResult(chunk=chunk, final_encoded_path=final)

            with mock.patch.object(
                dynamic, "extract_shot_features",
                return_value={"chunk_index": 0, "si": 1.0, "ti": 2.0},
            ) as extract, mock.patch.object(
                dynamic, "run_ffmpeg_metrics",
                return_value={"vmaf": 95.0, "psnr": 44.0},
            ):
                dynamic._post_process_chunk(cr, cfg, do_cfg)

            extract.assert_called_once_with(chunk, cfg)
            self.assertEqual(cr.features["si"], 1.0)
            self.assertAlmostEqual(cr.vmaf, 95.0)


class TrainingSweepOnlyTest(unittest.TestCase):
    def test_process_chunk_skips_final_encode_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "source.mp4")
            chunk = ChunkInfo(index=0, start_frame=0, end_frame=30, fps=30.0,
                              source_path=src)
            cfg = EvalConfig(reference=src, ffmpeg_path="ffmpeg")
            do_cfg = DynamicOptimizerConfig(
                chunk_dir=tmp, export_training_data=True, training_sweep_only=True,
            )
            sweep = [
                QualityResult(label="crf28", bitrate_kbps=100.0, crf=28, vmaf=96.0),
                QualityResult(label="crf30", bitrate_kbps=80.0, crf=30, vmaf=95.0),
            ]
            with mock.patch.object(dynamic, "split_chunk", return_value=True), \
                 mock.patch.object(dynamic, "probe_frame_count", return_value=30), \
                 mock.patch.object(dynamic, "run_pipeline", return_value=sweep), \
                 mock.patch.object(dynamic, "encode_chunk_final") as final_encode:
                cr = dynamic._process_chunk(chunk, cfg, do_cfg)
            final_encode.assert_not_called()
            self.assertEqual(cr.sweep_results, sweep)
            self.assertIsNone(cr.optimal)
            self.assertEqual(cr.final_encoded_path, "")


if __name__ == "__main__":
    unittest.main()
