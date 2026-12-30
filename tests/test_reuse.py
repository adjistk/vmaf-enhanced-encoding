import os
import tempfile
import unittest
from unittest import mock

from vmaf_enhanced.models import (
    ChunkInfo,
    DynamicOptimizerConfig,
    EvalConfig,
    QualityResult,
)
from vmaf_enhanced.optimizer import reuse


def _entry_with_two_chunks():
    def sweep(high_crf_vmaf, low_crf_vmaf):
        return [
            {"crf": 30, "bitrate_kbps": 700.0, "vmaf": low_crf_vmaf},
            {"crf": 40, "bitrate_kbps": 500.0, "vmaf": high_crf_vmaf},
        ]
    return {
        "task": "TASK-A",
        "config": {},
        "chunks": [
            {
                "features": {
                    "chunk_index": 0, "start_time": 0.0, "end_time": 5.0,
                    "duration": 5.0, "frame_count": 150,
                },
                "sweep": sweep(96.0, 98.0),
            },
            {
                "features": {
                    "chunk_index": 1, "start_time": 5.0, "end_time": 10.0,
                    "duration": 5.0, "frame_count": 150,
                },
                "sweep": sweep(94.0, 97.0),
            },
        ],
    }


class ReuseSelectionTest(unittest.TestCase):
    def test_select_uses_lowest_bitrate_point_meeting_target(self):
        entry = _entry_with_two_chunks()
        sweep0 = entry["chunks"][0]["sweep"]
        point, met = reuse.select_optimal_from_sweep(sweep0, 95.0)
        self.assertTrue(met)
        self.assertEqual(point["crf"], 40)   # lower bitrate meets 95

        point, met = reuse.select_optimal_from_sweep(sweep0, 97.0)
        self.assertTrue(met)
        self.assertEqual(point["crf"], 30)   # only CRF 30 reaches 97

    def test_select_falls_back_to_best_vmaf_when_target_unreachable(self):
        sweep1 = _entry_with_two_chunks()["chunks"][1]["sweep"]
        point, met = reuse.select_optimal_from_sweep(sweep1, 99.0)
        self.assertFalse(met)
        self.assertEqual(point["crf"], 30)   # highest stored VMAF

    def test_validated_chunk_boundaries(self):
        entry = _entry_with_two_chunks()
        starts = reuse._validated_chunk_boundaries(
            entry, {"fps": 30.0, "total_frames": 300}
        )
        self.assertEqual(starts, [0, 150])
        with self.assertRaises(ValueError):
            reuse._validated_chunk_boundaries(
                entry, {"fps": 30.0, "total_frames": 400}
            )

    def test_build_chunks_uses_stored_keyframes_without_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = _entry_with_two_chunks()
            entry["config"] = {"source_keyframes": [0, 150]}
            cfg = EvalConfig(
                reference=os.path.join(tmp, "src.mp4"),
                output_dir=os.path.join(tmp, "out"),
                ffmpeg_path="ffmpeg",
            )
            cfg.color_meta = {"fps": 30.0, "total_frames": 300}
            do_cfg = DynamicOptimizerConfig(
                vmaf_target=95.0,
                chunk_dir=os.path.join(tmp, "out", "chunks"),
                encoder_context_duration=2.0,
            )
            os.makedirs(do_cfg.chunk_dir, exist_ok=True)
            with mock.patch.object(reuse, "get_keyframe_frames") as probe:
                chunks = reuse.build_chunks_from_training_entry(cfg, do_cfg, entry)
            probe.assert_not_called()
            self.assertEqual(len(chunks), 2)
            self.assertEqual(do_cfg.keyframe_frames, [0, 150])
            self.assertEqual(chunks[0].sweep_ref_start_frame, 0)
            self.assertEqual(chunks[1].sweep_ref_start_frame, 150)
            self.assertEqual(chunks[1].context_start_frame, 0)

    def test_build_chunks_reuses_trailing_keyframe_at_total_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = _entry_with_two_chunks()
            entry["config"] = {"source_keyframes": [0, 150, 300]}
            cfg = EvalConfig(
                reference=os.path.join(tmp, "src.mp4"),
                output_dir=os.path.join(tmp, "out"),
                ffmpeg_path="ffmpeg",
            )
            cfg.color_meta = {"fps": 30.0, "total_frames": 300}
            do_cfg = DynamicOptimizerConfig(
                vmaf_target=95.0,
                chunk_dir=os.path.join(tmp, "out", "chunks"),
                encoder_context_duration=2.0,
            )
            os.makedirs(do_cfg.chunk_dir, exist_ok=True)
            with mock.patch.object(reuse, "get_keyframe_frames") as probe:
                reuse.build_chunks_from_training_entry(cfg, do_cfg, entry)
            probe.assert_not_called()
            self.assertEqual(do_cfg.keyframe_frames, [0, 150, 300])

    def test_build_chunks_probes_keyframes_when_not_stored(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = _entry_with_two_chunks()
            entry["config"] = {}
            cfg = EvalConfig(
                reference=os.path.join(tmp, "src.mp4"),
                output_dir=os.path.join(tmp, "out"),
                ffmpeg_path="ffmpeg",
            )
            cfg.color_meta = {"fps": 30.0, "total_frames": 300}
            do_cfg = DynamicOptimizerConfig(
                vmaf_target=95.0,
                chunk_dir=os.path.join(tmp, "out", "chunks"),
                encoder_context_duration=2.0,
            )
            os.makedirs(do_cfg.chunk_dir, exist_ok=True)
            with mock.patch.object(
                reuse, "get_keyframe_frames", return_value=[0, 150]
            ) as probe:
                chunks = reuse.build_chunks_from_training_entry(cfg, do_cfg, entry)
            probe.assert_called_once()
            self.assertEqual(len(chunks), 2)
            self.assertEqual(do_cfg.keyframe_frames, [0, 150])

    def test_controller_encodes_once_per_chunk_at_selected_crf(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "src.mp4")
            with open(src, "w") as f:
                f.write("src")
            entry = _entry_with_two_chunks()
            cfg = EvalConfig(
                reference=src, output_dir=os.path.join(tmp, "out"),
                crfs=[30, 40], ffmpeg_path="ffmpeg",
            )
            do_cfg = DynamicOptimizerConfig(
                vmaf_target=95.0, chunk_dir=os.path.join(tmp, "out", "chunks"),
            )
            chunks = [
                ChunkInfo(index=0, start_frame=0, end_frame=150, fps=30.0),
                ChunkInfo(index=1, start_frame=150, end_frame=300, fps=30.0),
            ]
            encoded = []

            def fake_encode(chunk, optimal, cfg, do_cfg):
                encoded.append((chunk.index, optimal.crf))
                path = os.path.join(tmp, f"chunk_{chunk.index}.mp4")
                with open(path, "w") as f:
                    f.write("x")
                return path

            with mock.patch.object(reuse, "setup_run_dirs"), \
                 mock.patch.object(reuse, "init_run_config"), \
                 mock.patch.object(reuse, "get_keyframe_frames", return_value=[]), \
                 mock.patch.object(reuse, "_validated_chunk_boundaries", return_value=[0, 150]), \
                 mock.patch.object(reuse, "build_chunks", return_value=chunks), \
                 mock.patch.object(reuse, "encode_chunk_final", side_effect=fake_encode), \
                 mock.patch.object(reuse, "run_ffmpeg_metrics",
                                   return_value={"vmaf": 96.5, "psnr": 45.0}), \
                 mock.patch.object(reuse, "probe_bitrate", return_value=600.0), \
                 mock.patch.object(reuse, "assemble_final_chunks", return_value="final.mp4"):
                result = reuse.run_reuse_training_data_controller(
                    cfg, do_cfg, entry, 95.0
                )

            # chunk 0 -> CRF 40 (VMAF 96), chunk 1 -> CRF 40 (VMAF 94 < 95 -> best VMAF CRF 30)
            self.assertEqual(encoded, [(0, 40), (1, 30)])
            self.assertEqual([cr.optimal.crf for cr in result.chunk_results], [40, 30])
            self.assertEqual(result.final_video_path, "final.mp4")
            self.assertAlmostEqual(result.aggregate_vmaf, 96.5)

    def test_select_auto_from_sweep_uses_tail_stats(self):
        from vmaf_enhanced.optimizer.auto_quality import Criterion
        sweep = [
            {"crf": 30, "bitrate_kbps": 700.0, "vmaf": 98.4,
             "vmaf_p1": 93.0, "vmaf_p5": 95.0, "vmaf_min": 90.0},
            {"crf": 40, "bitrate_kbps": 500.0, "vmaf": 96.0,
             "vmaf_p1": 96.0, "vmaf_p5": 95.5, "vmaf_min": 94.0},
        ]
        optimal, selection = reuse.select_auto_from_sweep(
            sweep, Criterion(tail_percentile=1.0, tail_min_vmaf=95.0)
        )
        self.assertEqual(optimal.crf, 40)
        self.assertEqual(optimal.vmaf_p1, 96.0)
        self.assertTrue(selection.met_floor)
        self.assertEqual(selection.reason, "tail_floor")

    def test_select_auto_from_sweep_requires_tail_stats(self):
        from vmaf_enhanced.optimizer.auto_quality import Criterion
        sweep = [{"crf": 30, "bitrate_kbps": 700.0, "vmaf": 98.0}]
        with self.assertRaises(ValueError) as ctx:
            reuse.select_auto_from_sweep(sweep, Criterion())
        self.assertIn("--resweep", str(ctx.exception))

    def test_controller_auto_quality_selects_per_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "src.mp4")
            with open(src, "w") as f:
                f.write("src")
            entry = _entry_with_two_chunks()
            entry["chunks"][0]["sweep"] = [
                {"crf": 30, "bitrate_kbps": 700.0, "vmaf": 98.0,
                 "vmaf_p1": 95.2, "vmaf_p5": 96.0, "vmaf_min": 94.5},
                {"crf": 40, "bitrate_kbps": 500.0, "vmaf": 96.0,
                 "vmaf_p1": 96.0, "vmaf_p5": 96.5, "vmaf_min": 95.0},
            ]
            entry["chunks"][1]["sweep"] = [
                {"crf": 30, "bitrate_kbps": 700.0, "vmaf": 98.0,
                 "vmaf_p1": 96.5, "vmaf_p5": 97.0, "vmaf_min": 95.5},
                {"crf": 40, "bitrate_kbps": 500.0, "vmaf": 94.0,
                 "vmaf_p1": 93.0, "vmaf_p5": 94.0, "vmaf_min": 91.0},
            ]
            cfg = EvalConfig(
                reference=src, output_dir=os.path.join(tmp, "out"),
                crfs=[30, 40], ffmpeg_path="ffmpeg",
            )
            do_cfg = DynamicOptimizerConfig(
                vmaf_target=95.0, chunk_dir=os.path.join(tmp, "out", "chunks"),
                auto_quality=True, tail_percentile=1.0, tail_min_vmaf=95.0,
            )
            chunks = [
                ChunkInfo(index=0, start_frame=0, end_frame=150, fps=30.0),
                ChunkInfo(index=1, start_frame=150, end_frame=300, fps=30.0),
            ]
            encoded = []

            def fake_encode(chunk, optimal, cfg, do_cfg):
                encoded.append((chunk.index, optimal.crf))
                path = os.path.join(tmp, f"chunk_{chunk.index}.mp4")
                with open(path, "w") as f:
                    f.write("x")
                return path

            with mock.patch.object(reuse, "setup_run_dirs"), \
                 mock.patch.object(reuse, "init_run_config"), \
                 mock.patch.object(reuse, "get_keyframe_frames", return_value=[]), \
                 mock.patch.object(reuse, "_validated_chunk_boundaries", return_value=[0, 150]), \
                 mock.patch.object(reuse, "build_chunks", return_value=chunks), \
                 mock.patch.object(reuse, "encode_chunk_final", side_effect=fake_encode), \
                 mock.patch.object(reuse, "run_ffmpeg_metrics",
                                   return_value={"vmaf": 96.5, "psnr": 45.0}), \
                 mock.patch.object(reuse, "probe_bitrate", return_value=600.0), \
                 mock.patch.object(reuse, "assemble_final_chunks", return_value="final.mp4"):
                result = reuse.run_reuse_training_data_controller(
                    cfg, do_cfg, entry, 95.0
                )

            self.assertEqual(encoded, [(0, 40), (1, 30)])
            self.assertEqual([cr.optimal.crf for cr in result.chunk_results], [40, 30])


if __name__ == "__main__":
    unittest.main()
