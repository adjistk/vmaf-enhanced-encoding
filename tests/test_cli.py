"""CLI parser defaults and command dispatch checks."""

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from vmaf_enhanced.cli import ladder, pipeline, plot_rd
from vmaf_enhanced.ffmpeg.resources import default_hw_encoder_jobs
from vmaf_enhanced.utils import power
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
        self.assertFalse(args.training_sweep_only)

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
        args = pipeline.build_parser().parse_args([
            "input.mp4", "--dynamic-optimizer",
            "--export-training-data", "data.jsonl", "--training-sweep-only",
        ])
        self.assertTrue(args.training_sweep_only)
        args = pipeline.build_parser().parse_args([
            "--add-training-data", "output/JUFE-622-LTX",
            "--crfs", "28", "30",
            "--training-data", "data.jsonl",
        ])
        self.assertEqual(args.reference, "")
        self.assertEqual(args.add_training_data, "output/JUFE-622-LTX")
        self.assertEqual(args.crfs, [28, 30])
        self.assertEqual(args.training_data, "data.jsonl")
        args = pipeline.build_parser().parse_args([
            "--reuse-training-data", "JUFE-622-LTX",
            "--vmaf-target", "95",
            "--training-data", "data.jsonl",
        ])
        self.assertEqual(args.reuse_training_data, "JUFE-622-LTX")
        self.assertEqual(args.vmaf_target, 95.0)

    def test_crfs_range_and_step_syntax(self):
        parse = lambda crfs: pipeline.build_parser().parse_args(
            ["input.mp4", "--crfs", *crfs]
        ).crfs
        self.assertEqual(parse(["24-30:2"]), [24, 26, 28, 30])
        self.assertEqual(parse(["24-27"]), [24, 25, 26, 27])
        self.assertEqual(parse(["24:30:3"]), [24, 27, 30])
        self.assertEqual(parse(["24-30:2", "40", "42"]), [24, 26, 28, 30, 40, 42])
        self.assertEqual(parse(["28"]), [28])
        for bad in (["24-30:0"], ["24-30:-2"], ["abc"], ["24-"], ["30-28:2"]):
            with self.subTest(bad=bad):
                with self.assertRaises(SystemExit):
                    parse(bad)
        args = pipeline.build_parser().parse_args([
            "--add-training-data", "JUFE-622-LTX",
            "--crfs", "26-30:2",
            "--training-data", "data.jsonl",
        ])
        self.assertEqual(args.crfs, [26, 28, 30])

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
        with mock.patch.object(power.platform, "system", return_value="Windows"), \
                mock.patch.object(power, "_write_state"), \
                mock.patch.object(power.subprocess, "Popen",
                                  return_value=mock.Mock(pid=123)) as popen:
            schedule_after_complete("sleep")
        flags = popen.call_args.kwargs["creationflags"]
        self.assertTrue(flags & subprocess.CREATE_NO_WINDOW)
        self.assertFalse(flags & subprocess.DETACHED_PROCESS)

    def test_cancel_after_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = pathlib.Path(tmp) / "pending_power.json"
            with mock.patch.object(power, "_state_path", return_value=state):
                cancelled, _ = power.cancel_after_complete()
                self.assertFalse(cancelled)

                # Windows shutdown: cancel delegates to `shutdown /a`
                state.write_text(json.dumps({"action": "shutdown", "method": "shutdown"}))
                with mock.patch.object(power.platform, "system", return_value="Windows"), \
                        mock.patch.object(power.subprocess, "run",
                                          return_value=mock.Mock(returncode=0, stdout="", stderr="")):
                    cancelled, _ = power.cancel_after_complete()
                self.assertTrue(cancelled)
                self.assertFalse(state.exists())

                # Process-based sleep: cancel kills the verified scheduled process
                state.write_text(json.dumps({
                    "action": "sleep", "method": "process", "pid": 4242,
                }))
                with mock.patch.object(power.platform, "system", return_value="Windows"), \
                        mock.patch.object(power.subprocess, "run",
                                          return_value=mock.Mock(returncode=0, stdout="", stderr="")):
                    cancelled, _ = power.cancel_after_complete()
                self.assertTrue(cancelled)
                self.assertFalse(state.exists())

    def test_auto_quality_defaults_and_flags(self):
        args = pipeline.build_parser().parse_args(["input.mp4"])
        self.assertFalse(args.auto_quality)
        self.assertEqual(args.tail_percentile, 1.0)
        self.assertEqual(args.tail_min_vmaf, 95.0)
        self.assertEqual(args.plateau_slope, 0.05)
        self.assertEqual(args.crf_range, [10, 46])
        self.assertIsNone(args.crf_search)
        self.assertEqual(args.training_anchor_step, 6)
        self.assertFalse(args.resweep)

        args = pipeline.build_parser().parse_args([
            "input.mp4", "--dynamic-optimizer", "--auto-quality",
            "--tail-percentile", "5", "--tail-min-vmaf", "93",
            "--plateau-slope", "0.02", "--crf-range", "18", "36",
            "--crf-search", "full", "--training-anchor-step", "8",
        ])
        self.assertTrue(args.auto_quality)
        self.assertEqual(args.tail_percentile, 5.0)
        self.assertEqual(args.tail_min_vmaf, 93.0)
        self.assertEqual(args.plateau_slope, 0.02)
        self.assertEqual(args.crf_range, [18, 36])
        self.assertEqual(args.training_anchor_step, 8)
        self.assertEqual(args.crf_search, "full")
        self.assertEqual(pipeline._effective_crf_search(args), "full")

        args = pipeline.build_parser().parse_args([
            "input.mp4", "--dynamic-optimizer", "--auto-quality",
        ])
        self.assertEqual(pipeline._effective_crf_search(args), "adaptive")

        # auto-quality + export keeps adaptive (hybrid anchor+refine) by default
        args = pipeline.build_parser().parse_args([
            "input.mp4", "--dynamic-optimizer", "--auto-quality",
            "--export-training-data", "data.jsonl",
        ])
        self.assertEqual(pipeline._effective_crf_search(args), "adaptive")

        args = pipeline.build_parser().parse_args(["input.mp4"])
        self.assertEqual(pipeline._effective_crf_search(args), "full")

    def test_validate_auto_args(self):
        parse = lambda argv: pipeline.build_parser().parse_args(argv)
        ok = parse(["input.mp4", "--dynamic-optimizer", "--auto-quality"])
        self.assertTrue(pipeline._validate_auto_args(ok))
        bad_no_vmaf = parse([
            "input.mp4", "--dynamic-optimizer", "--auto-quality", "--no-vmaf",
        ])
        self.assertFalse(pipeline._validate_auto_args(bad_no_vmaf))
        bad_standard = parse(["input.mp4", "--auto-quality"])
        self.assertFalse(pipeline._validate_auto_args(bad_standard))
        bad_bitrate = parse([
            "input.mp4", "--dynamic-optimizer", "--auto-quality",
            "--optimize-mode", "bitrate",
        ])
        self.assertFalse(pipeline._validate_auto_args(bad_bitrate))
        bad_range = parse(["input.mp4", "--crf-range", "40", "20"])
        self.assertFalse(pipeline._validate_auto_args(bad_range))
        bad_adaptive = parse(["input.mp4", "--dynamic-optimizer", "--crf-search", "adaptive"])
        self.assertFalse(pipeline._validate_auto_args(bad_adaptive))
        bad_anchor = parse([
            "input.mp4", "--dynamic-optimizer", "--auto-quality",
            "--training-anchor-step", "1",
        ])
        self.assertFalse(pipeline._validate_auto_args(bad_anchor))
        reuse_ok = parse([
            "--reuse-training-data", "t", "--training-data", "d.jsonl",
            "--auto-quality",
        ])
        self.assertTrue(pipeline._validate_auto_args(reuse_ok))
        model_ok = parse([
            "input.mp4", "--model-path", "model.json", "--auto-quality",
            "--tail-min-vmaf", "96", "--tail-percentile", "5",
        ])
        self.assertTrue(pipeline._validate_auto_args(model_ok))
        model_bad_budget = parse([
            "input.mp4", "--model-path", "model.json", "--auto-quality",
            "--bit-budget-kbps", "2000",
        ])
        self.assertFalse(pipeline._validate_auto_args(model_bad_budget))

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
            ["cancel", "--help"],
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
