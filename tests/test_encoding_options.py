"""Encoder selection and FFmpeg flag construction tests."""

import unittest
from unittest import mock

from vmaf_enhanced.encoding import multilane
from vmaf_enhanced.encoding.multilane import LaneSpec
from vmaf_enhanced.encoding.options import (
    build_color_flags,
    container_tag_flags,
    hwaccel_flags,
    preset_flags,
    quality_flags,
    resolve_encoder,
    resolve_pix_fmt,
    validate_hw_accel_support,
)


class EncodingOptionsTest(unittest.TestCase):
    def test_validate_hw_accel_support(self):
        validate_hw_accel_support("libx264", "nvenc")
        validate_hw_accel_support("libx264", "none")
        with self.assertRaises(ValueError):
            validate_hw_accel_support("libvpx-vp9", "nvenc")
        with self.assertRaises(ValueError):
            validate_hw_accel_support("unknown-codec", "nvenc")

    def test_resolve_encoder(self):
        self.assertEqual(resolve_encoder("libx264", "none"), "libx264")
        self.assertEqual(resolve_encoder("libx264", "nvenc"), "h264_nvenc")
        self.assertEqual(resolve_encoder("libx265", "videotoolbox"), "hevc_videotoolbox")
        self.assertEqual(resolve_encoder("libsvtav1", "nvenc"), "av1_nvenc")

    def test_quality_flags(self):
        self.assertEqual(quality_flags("libx264", "none", 23, None), ["-crf", "23"])
        self.assertEqual(quality_flags("libx264", "nvenc", 23, None), ["-cq", "23"])
        self.assertEqual(
            quality_flags("libx264", "qsv", 23, None), ["-global_quality", "23"]
        )
        self.assertEqual(
            quality_flags("libx264", "amf", 23, None),
            ["-rc", "cqp", "-qp_i", "23", "-qp_p", "23", "-qp_b", "23"],
        )
        self.assertEqual(
            quality_flags("libvpx-vp9", "none", 30, None),
            ["-crf", "30", "-b:v", "0"],
        )
        self.assertEqual(
            quality_flags("libx264", "none", None, 1500), ["-b:v", "1500k"]
        )
        with self.assertRaises(ValueError):
            quality_flags("libx264", "none", None, None)

    def test_preset_flags(self):
        self.assertEqual(preset_flags("libx264", "none", "medium"), ["-preset", "medium"])
        self.assertEqual(preset_flags("libx265", "nvenc", "medium"), ["-preset", "p4"])
        self.assertEqual(preset_flags("libx264", "amf", "medium"), ["-preset", "1"])
        self.assertEqual(preset_flags("libsvtav1", "none", "medium"), ["-preset", "6"])
        self.assertEqual(preset_flags("libx264", "videotoolbox", "medium"), [])

    def test_pixel_format_rules(self):
        self.assertEqual(
            resolve_pix_fmt({"bit_depth": 10}, "libx265", ""),
            ["-pix_fmt", "yuv420p10le"],
        )
        self.assertEqual(
            resolve_pix_fmt({"bit_depth": 10}, "h264_nvenc", ""),
            ["-pix_fmt", "yuv420p"],
        )
        self.assertEqual(
            resolve_pix_fmt({"bit_depth": 10}, "libx264", "yuv420p"),
            ["-pix_fmt", "yuv420p"],
        )
        self.assertEqual(
            resolve_pix_fmt({"bit_depth": 8}, "libx264", ""),
            ["-pix_fmt", "yuv420p"],
        )

    def test_color_and_container_flags(self):
        meta = {
            "color_primaries": "bt2020",
            "color_trc": "smpte2084",
            "colorspace": "bt2020nc",
        }
        self.assertEqual(
            build_color_flags(meta, "libx264", True),
            [
                "-color_primaries", "bt2020",
                "-color_trc", "smpte2084",
                "-colorspace", "bt2020nc",
            ],
        )
        self.assertEqual(build_color_flags(meta, "libx264", False), [])
        self.assertEqual(
            container_tag_flags("libx265", "hevc_nvenc"), ["-tag:v", "hvc1"]
        )
        self.assertEqual(container_tag_flags("libx264", "libx264"), [])

    def test_hw_lane_batch_limits(self):
        from vmaf_enhanced.ffmpeg.resources import (
            split_lane_batches,
            max_hw_lanes_per_batch,
        )
        from vmaf_enhanced.models import EvalConfig

        cfg = EvalConfig(reference="in.mp4", codec="libsvtav1", hw_accel="nvenc")
        self.assertEqual(max_hw_lanes_per_batch(cfg, "av1_nvenc"), 8)
        cfg.hw_encoder_sessions = 4
        self.assertEqual(max_hw_lanes_per_batch(cfg, "av1_nvenc"), 4)
        cfg.hw_encoder_sessions = 16
        self.assertEqual(max_hw_lanes_per_batch(cfg, "av1_nvenc"), 8)

        sw = EvalConfig(reference="in.mp4", codec="libx264", hw_accel="none")
        self.assertEqual(max_hw_lanes_per_batch(sw, "libx264"), 0)

        lanes = [LaneSpec(crf=v, output_path=f"out_{v}.mp4") for v in range(18)]
        cfg.hw_encoder_sessions = 8
        batches = split_lane_batches(cfg, "av1_nvenc", lanes)
        self.assertEqual([len(b) for b in batches], [8, 8, 2])
        self.assertEqual([lane.crf for batch in batches for lane in batch],
                         list(range(18)))
        cfg.hw_encoder_sessions = 4
        self.assertEqual([len(b) for b in split_lane_batches(cfg, "av1_nvenc", lanes)],
                         [4, 4, 4, 4, 2])
        self.assertEqual(split_lane_batches(sw, "libx264", lanes), [lanes])

    def test_encode_multilane_batches_hardware_lanes(self):
        from vmaf_enhanced.models import EvalConfig

        cfg = EvalConfig(
            reference="in.mp4", codec="libsvtav1",
            hw_accel="nvenc", hw_encoder_sessions=8,
        )
        lanes = [LaneSpec(crf=v, output_path=f"out_{v}.mp4") for v in range(18)]
        seen = []

        def fake_batch(cfg_arg, batch, source_override=""):
            seen.append([lane.crf for lane in batch])
            return {lane.output_path: True for lane in batch}

        with mock.patch.object(multilane, "_encode_multilane_batch", side_effect=fake_batch):
            outcomes = multilane.encode_multilane(cfg, lanes)
        self.assertEqual([len(batch) for batch in seen], [8, 8, 2])
        self.assertEqual(len(outcomes), 18)
        self.assertTrue(all(outcomes.values()))

    def test_hwaccel_flags(self):
        self.assertEqual(hwaccel_flags("none", "h264"), [])
        self.assertEqual(
            hwaccel_flags("videotoolbox", "h264"),
            ["-hwaccel", "videotoolbox"],
        )
        self.assertEqual(hwaccel_flags("nvenc", "h264"), ["-hwaccel", "cuda"])
        self.assertEqual(hwaccel_flags("nvenc", "prores"), [])
        self.assertEqual(hwaccel_flags("nvenc", "h264", "auto"), ["-hwaccel", "cuda"])
        self.assertEqual(hwaccel_flags("nvenc", "h264", "cpu"), [])
        self.assertEqual(hwaccel_flags("qsv", "h264", "cpu"), [])
        self.assertEqual(hwaccel_flags("none", "h264", "cpu"), [])


if __name__ == "__main__":
    unittest.main()
