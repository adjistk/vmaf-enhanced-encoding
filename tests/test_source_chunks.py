"""Chunk data-model and frame-exact chunk construction tests."""

import tempfile
import unittest

from vmaf_enhanced.models import ChunkInfo, DynamicOptimizerConfig, EvalConfig
from vmaf_enhanced.source.chunks import build_chunks, context_start_frame


class SourceChunksTest(unittest.TestCase):
    def test_chunk_info_properties(self):
        chunk = ChunkInfo(
            index=0,
            start_frame=48,
            end_frame=96,
            fps=24.0,
            context_start_frame=0,
        )
        self.assertAlmostEqual(chunk.start_time, 2.0)
        self.assertAlmostEqual(chunk.end_time, 4.0)
        self.assertAlmostEqual(chunk.duration, 2.0)
        self.assertEqual(chunk.frame_count, 48)
        self.assertEqual(chunk.preroll_frames, 48)
        self.assertAlmostEqual(chunk.context_start_time, 0.0)

    def test_context_start_frame(self):
        self.assertEqual(context_start_frame(100, 0, [24, 48, 96]), 100)
        self.assertEqual(context_start_frame(100, 30, []), 100)
        self.assertEqual(context_start_frame(100, 30, [24, 48, 72, 96]), 48)
        self.assertEqual(context_start_frame(100, 10, [96, 100]), 96)

    def test_build_chunks_tiles_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EvalConfig(
                reference="source.mp4",
                color_meta={"fps": 24.0, "total_frames": 240},
            )
            do_cfg = DynamicOptimizerConfig(
                min_chunk_duration=2.0,
                encoder_context_duration=2.0,
                chunk_dir=tmp,
            )
            chunks = build_chunks(
                cfg,
                do_cfg,
                boundary_frames=[48, 96, 144, 192],
                kf_frames=[0, 48, 96, 144, 192],
            )

        self.assertEqual(len(chunks), 5)
        self.assertEqual([c.index for c in chunks], [0, 1, 2, 3, 4])
        self.assertEqual(sum(c.frame_count for c in chunks), 240)
        self.assertEqual(chunks[0].start_frame, 0)
        self.assertEqual(chunks[-1].end_frame, 240)
        self.assertEqual(chunks[1].context_start_frame, 0)
        self.assertEqual(chunks[1].preroll_frames, 48)
        self.assertEqual(chunks[2].context_start_frame, 48)

    def test_build_chunks_merges_short_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EvalConfig(
                reference="source.mp4",
                color_meta={"fps": 24.0, "total_frames": 120},
            )
            do_cfg = DynamicOptimizerConfig(
                min_chunk_duration=2.0,
                encoder_context_duration=0.0,
                chunk_dir=tmp,
            )
            chunks = build_chunks(
                cfg,
                do_cfg,
                boundary_frames=[12, 48, 96],
                kf_frames=[],
            )
        self.assertEqual(sum(c.frame_count for c in chunks), 120)
        self.assertEqual(chunks[0].start_frame, 0)
        self.assertEqual(chunks[0].end_frame, 48)


if __name__ == "__main__":
    unittest.main()
