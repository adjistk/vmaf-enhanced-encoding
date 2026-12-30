"""CLI parser defaults and command dispatch checks."""

import pathlib
import subprocess
import sys
import unittest

from vmaf_enhanced.cli import ladder, pipeline, plot_rd
from vmaf_enhanced.ffmpeg.resources import default_hw_encoder_jobs
from vmaf_enhanced.utils.power import build_power_command, schedule_after_complete

ROOT = pathlib.Path(__file__).resolve().parents[1]


class CliParserTest(unittest.TestCase):
    def test_pipeline_defaults(self):
        args = pipeline.build_parser().parse_args(["input.mp4"])
        self.assertEqual(args.reference, "input.mp4")
        self.assertEqual(args.output_dir, "./eval_output")
        self.assertEqual(args.codec, "libx264")
        self.assertEqual(args.preset, "medium")
        self.assertEqual(args.bitrates, [200, 500, 1000, 2000, 4000, 8000])
        self.assertEqual(args.crfs, [])
        self.assertEqual(args.vmaf_accel, "auto")
        self.assertEqual(args.jobs, 2)
        self.assertEqual(args.hw_accel, "none")
        self.assertEqual(args.decode_accel, "auto")
        self.assertIsNone(args.hw_encoder_jobs)
        self.assertFalse(args.dynamic_optimizer)
        self.assertFalse(args.validate)

    def test_hw_encoder_jobs_defaults_by_backend(self):
        for hw in ("videotoolbox", "none", "nvenc", "qsv", "amf", ""):
            self.assertEqual(default_hw_encoder_jobs(hw), 1)
        args = pipeline.build_parser().parse_args([
            "input.mp4", "--hw-encoder-jobs", "3",
        ])
        self.assertEqual(args.hw_encoder_jobs, 3)

    def test_pipeline_mode_flags(self):
        args = pipeline.build_parser().parse_args([
            "input.mp4",
            "--dynamic-optimizer",
            "--vmaf-target", "95",
            "--detector", "pyscenedetect",
            "--jobs", "4",
        ])
        self.assertTrue(args.dynamic_optimizer)
        self.assertEqual(args.vmaf_target, 95.0)
        self.assertEqual(args.detector, "pyscenedetect")
        self.assertEqual(args.jobs, 4)

    def test_ladder_defaults(self):
        args = ladder.build_parser().parse_args(["src.mp4", "--model", "model.json"])
        self.assertEqual(args.source, "src.mp4")
        self.assertEqual(args.model, "model.json")
        self.assertEqual(args.output_dir, "./ladder_output")
        self.assertEqual(args.resolutions, [360, 540, 720, 1080])
        self.assertEqual(args.vmaf_targets, [65.0, 75.0, 85.0, 92.0, 95.0])
        self.assertEqual(args.detector, "pyscenedetect")
        self.assertEqual(args.jobs, 1)
        self.assertEqual(args.hw_accel, "none")
        self.assertEqual(args.decode_accel, "auto")
        self.assertIsNone(args.hw_encoder_jobs)

    def test_decode_accel_flag(self):
        args = pipeline.build_parser().parse_args([
            "input.mp4", "--hw-accel", "nvenc", "--decode-accel", "cpu",
        ])
        self.assertEqual(args.decode_accel, "cpu")
        ladders = ladder.build_parser().parse_args([
            "src.mp4", "--model", "model.json", "--decode-accel", "cpu",
        ])
        self.assertEqual(ladders.decode_accel, "cpu")

    def test_after_complete_flag(self):
        args = pipeline.build_parser().parse_args(["input.mp4"])
        self.assertEqual(args.after_complete, "none")
        for action in ("shutdown", "sleep"):
            args = pipeline.build_parser().parse_args([
                "input.mp4", "--after-complete", action,
            ])
            self.assertEqual(args.after_complete, action)
        ladders = ladder.build_parser().parse_args([
            "src.mp4", "--model", "model.json", "--after-complete", "sleep",
        ])
        self.assertEqual(ladders.after_complete, "sleep")
        with self.assertRaises(SystemExit):
            pipeline.build_parser().parse_args([
                "input.mp4", "--after-complete", "reboot",
            ])

    def test_power_commands(self):
        self.assertEqual(
            build_power_command("shutdown", 60, system="Windows"),
            ["shutdown", "/s", "/t", "60"],
        )
        sleep_cmd = build_power_command("sleep", 60, system="Windows")
        self.assertEqual(sleep_cmd[0], "powershell")
        self.assertIn("Start-Sleep -Seconds 60", " ".join(sleep_cmd))
        self.assertIn("SetSuspendState", " ".join(sleep_cmd))
        self.assertEqual(
            build_power_command("sleep", 60, system="Linux"),
            ["sh", "-c", "sleep 60 && systemctl suspend"],
        )
        self.assertEqual(
            build_power_command("shutdown", 60, system="Linux"),
            ["sh", "-c", "sleep 60 && shutdown -h now"],
        )
        with self.assertRaises(ValueError):
            build_power_command("reboot", 60, system="Linux")
        self.assertIsNone(schedule_after_complete("none"))

    def test_plot_rd_defaults(self):
        args = plot_rd.build_parser().parse_args(["results.csv"])
        self.assertEqual(args.csv, "results.csv")
        self.assertEqual(args.output_dir, "./graphs")
        self.assertFalse(args.linear_scale)
        self.assertFalse(args.bd_rate)
        self.assertIsNone(args.compare)

    def test_help_commands_succeed(self):
        commands = [
            ["--help"],
            ["pipeline", "--help"],
            ["ladder", "--help"],
            ["plot-rd", "--help"],
        ]
        for cmd in commands:
            with self.subTest(cmd=cmd):
                proc = subprocess.run(
                    [sys.executable, "-m", "vmaf_enhanced", *cmd],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("usage:", proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
