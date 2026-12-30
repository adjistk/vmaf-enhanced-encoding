import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from types import SimpleNamespace

from vmaf_enhanced.cli import add_training_data
from vmaf_enhanced.cli.add_training_data import configs_from_task_config, resolve_task_dir
from vmaf_enhanced.models import ChunkInfo, ChunkOptimResult, QualityResult
from vmaf_enhanced.optimizer.model import HAS_NUMPY, RDCurveModel
from vmaf_enhanced.optimizer.training_data import (
    export_training_data,
    load_task_config,
    load_training_records,
    save_training_records,
    task_config_from_manifest,
)


def _chunk_result(crfs, optimal_crf=None, task_vmaf=None):
    chunk = ChunkInfo(index=0, start_frame=0, end_frame=300, fps=30.0)
    sweep = [
        QualityResult(
            label=f"crf{crf}",
            bitrate_kbps=1000.0 - crf * 10,
            crf=crf,
            vmaf=99.0 - crf * 0.1,
        )
        for crf in crfs
    ]
    optimal = next((r for r in sweep if r.crf == optimal_crf), None)
    return ChunkOptimResult(
        chunk=chunk,
        sweep_results=sweep,
        optimal=optimal,
        final_encoded_path="",
        bitrate_kbps=optimal.bitrate_kbps if optimal else 0.0,
        vmaf=task_vmaf,
        features={
            "chunk_index": 0,
            "start_time": 0.0,
            "end_time": 10.0,
            "duration": 10.0,
            "frame_count": 300,
            "si": 12.5,
            "ti": 0.4,
            "mean_luma": 20.0,
            "luma_range": 250.0,
        },
    )


class TrainingDataMergeTest(unittest.TestCase):
    def test_export_tags_task_and_supplemental_merge_keeps_optimal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.jsonl")
            export_training_data([_chunk_result((32, 34, 36), 36, 95.0)], path, task="TASK-A")
            # 添加训练数据模式只扫描新 CRF，没有最终编码 -> optimal_* 为 None
            export_training_data([_chunk_result((28, 30))], path, task="TASK-A")

            records = load_training_records(path)
            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertEqual(rec["task"], "TASK-A")
            self.assertEqual([p["crf"] for p in rec["sweep"]], [28, 30, 32, 34, 36])
            # 文件中按任务合并为一行：{"task": ..., "chunks": [...]}
            lines = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["task"], "TASK-A")
            self.assertEqual(len(lines[0]["chunks"]), 1)
            self.assertNotIn("task", lines[0]["chunks"][0])
            self.assertEqual(rec["optimal_crf"], 36)
            self.assertAlmostEqual(rec["optimal_vmaf"], 95.0)

    def test_output_groups_chunks_under_task_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.jsonl")
            export_training_data([_chunk_result((32, 34), 34, 95.0)], path, task="TASK-A")
            export_training_data([_chunk_result((32, 34), 34, 95.0)], path, task="TASK-B")
            lines = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
            self.assertEqual([l["task"] for l in lines], ["TASK-A", "TASK-B"])
            for line in lines:
                self.assertIn("chunks", line)
                self.assertEqual(len(line["chunks"]), 1)
                self.assertNotIn("task", line["chunks"][0])
            self.assertEqual(len(load_training_records(path)), 2)

    def test_legacy_record_without_task_matched_by_features_and_backfilled(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.jsonl")
            cr = _chunk_result((32, 34), 34, 95.0)
            legacy = {
                "features": cr.features,
                "sweep": [
                    {"crf": 32, "bitrate_kbps": 680.0, "vmaf": 95.8},
                    {"crf": 34, "bitrate_kbps": 660.0, "vmaf": 95.6},
                ],
                "optimal_crf": 34,
                "optimal_vmaf": 95.0,
                "optimal_bitrate_kbps": 660.0,
            }
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps(legacy) + "\n")

            export_training_data([_chunk_result((28, 30))], path, task="JUFE-622-LTX")
            self.assertEqual(len(open(path, encoding="utf-8").readlines()), 1)
            records = load_training_records(path)
            self.assertEqual(records[0]["task"], "JUFE-622-LTX")
            self.assertEqual([p["crf"] for p in records[0]["sweep"]], [28, 30, 32, 34])
            self.assertEqual(records[0]["optimal_crf"], 34)

    def test_task_config_embedded_and_preserved_on_supplemental_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.jsonl")
            manifest = {
                "pipeline_version": "1.0",
                "git_hash": "abc",
                "source": {"path": os.path.join(tmp, "src.mp4")},
                "encode_config": {"codec": "libsvtav1", "hw_accel": "nvenc"},
                "dynamic_optimizer": {"vmaf_target": 93.0},
                "hdr_vmaf": {"hdr_vmaf_normalise": False},
                "chunk_summary": [{"index": 0}],
            }
            cfg = task_config_from_manifest(manifest)
            self.assertNotIn("chunk_summary", cfg)
            export_training_data(
                [_chunk_result((32, 34), 34, 95.0)], path,
                task="TASK-A", task_config=cfg,
            )
            # 补充扫描不带 config 时，应保留原任务 config
            export_training_data([_chunk_result((28, 30))], path, task="TASK-A")
            self.assertEqual(load_task_config(path, "TASK-A"), cfg)
            lines = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
            self.assertEqual(lines[0]["config"], cfg)
            self.assertEqual(
                [p["crf"] for p in lines[0]["chunks"][0]["sweep"]],
                [28, 30, 32, 34],
            )

    def test_load_consolidates_duplicate_same_task_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.jsonl")
            base = _chunk_result((32, 34), 34, 95.0)
            rec = {
                "task": "TASK-A",
                "features": base.features,
                "sweep": [
                    {"crf": 32, "bitrate_kbps": 680.0, "vmaf": 95.8},
                    {"crf": 34, "bitrate_kbps": 660.0, "vmaf": 95.6},
                ],
                "optimal_crf": 34,
                "optimal_vmaf": 95.0,
                "optimal_bitrate_kbps": 660.0,
            }
            supp = {
                "task": "TASK-A",
                "features": base.features,
                "sweep": [
                    {"crf": 28, "bitrate_kbps": 720.0, "vmaf": 96.0},
                    {"crf": 30, "bitrate_kbps": 700.0, "vmaf": 95.9},
                ],
                "optimal_crf": None,
                "optimal_vmaf": None,
                "optimal_bitrate_kbps": 0.0,
            }
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.write(json.dumps(supp) + "\n")

            records = load_training_records(path)
            self.assertEqual(len(records), 1)
            self.assertEqual([p["crf"] for p in records[0]["sweep"]], [28, 30, 32, 34])

            if HAS_NUMPY:
                model = RDCurveModel()
                model.fit([rec, supp])
                self.assertEqual(model._training_count, 1)


class AddTrainingDataConfigTest(unittest.TestCase):
    def test_resolve_task_dir_and_reuse_manifest_params(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = os.path.join(tmp, "JUFE-622-LTX")
            os.makedirs(task_dir)
            manifest = {
                "source": {"path": os.path.join(tmp, "src.mp4")},
                "encode_config": {
                    "codec": "libsvtav1",
                    "preset": "slow",
                    "hw_accel": "nvenc",
                    "decode_accel": "cpu",
                    "hw_encoder_jobs": 1,
                    "hw_encoder_sessions": 8,
                    "parallel_jobs": 2,
                    "threads": 0,
                    "vmaf_model": "FFmpeg built-in default",
                    "vmaf_accel": "cuda",
                    "vmaf_cuda_jobs": 4,
                    "keyframe_interval": 0,
                    "force_pix_fmt": "auto",
                    "preserve_hdr": True,
                    "metrics": {"vmaf": True, "psnr": True, "ssim": False, "avqt": False},
                },
                "dynamic_optimizer": {
                    "scene_threshold": 27.0,
                    "min_chunk_duration_s": 2.0,
                    "vmaf_target": 93.0,
                    "optimize_mode": "crf",
                    "detector": "ffmpeg",
                    "encoder_context_s": 2.0,
                },
                "hdr_vmaf": {"hdr_vmaf_normalise": False},
            }
            manifest_path = os.path.join(task_dir, "run_manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f)

            name, resolved_dir, resolved_manifest = resolve_task_dir(task_dir)
            self.assertEqual(name, "JUFE-622-LTX")
            self.assertEqual(pathlib.Path(resolved_dir), pathlib.Path(task_dir).resolve())
            self.assertEqual(
                pathlib.Path(resolved_manifest), pathlib.Path(manifest_path).resolve()
            )

            cfg, do_cfg = configs_from_task_config(
                manifest, [28, 30], os.path.join(tmp, "work"),
                "ffmpeg", "ffprobe",
            )
            self.assertEqual(cfg.codec, "libsvtav1")
            self.assertEqual(cfg.hw_accel, "nvenc")
            self.assertEqual(cfg.decode_accel, "cpu")
            self.assertEqual(cfg.preset, "slow")
            self.assertEqual(cfg.vmaf_accel, "cuda")
            self.assertEqual(cfg.vmaf_model, "")
            self.assertEqual(cfg.force_pix_fmt, "")
            self.assertEqual(cfg.crfs, [28, 30])
            self.assertEqual(cfg.parallel_jobs, 2)
            self.assertTrue(do_cfg.training_sweep_only)
            self.assertTrue(do_cfg.export_training_data)
            self.assertTrue(do_cfg.no_concat)
            self.assertEqual(do_cfg.scene_threshold, 27.0)
            self.assertEqual(do_cfg.encoder_context_duration, 2.0)

    def test_add_mode_reads_config_from_training_data_without_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "src.mp4")
            with open(src, "w") as f:
                f.write("src")
            data_path = os.path.join(tmp, "data.jsonl")
            cfg = {
                "source": {"path": src},
                "encode_config": {
                    "codec": "libsvtav1", "preset": "slow",
                    "hw_accel": "nvenc", "decode_accel": "cpu",
                    "metrics": {"vmaf": True, "psnr": True},
                },
                "dynamic_optimizer": {
                    "scene_threshold": 27.0, "min_chunk_duration_s": 2.0,
                    "vmaf_target": 93.0, "detector": "ffmpeg",
                    "encoder_context_s": 2.0,
                },
                "hdr_vmaf": {"hdr_vmaf_normalise": False},
            }
            records = [
                {
                    "task": "TASK-A",
                    "features": _chunk_result((32, 34), 34, 95.0).features,
                    "sweep": [
                        {"crf": 32, "bitrate_kbps": 680.0, "vmaf": 95.8},
                        {"crf": 34, "bitrate_kbps": 660.0, "vmaf": 95.6},
                    ],
                    "optimal_crf": 34, "optimal_vmaf": 95.0,
                    "optimal_bitrate_kbps": 660.0,
                }
            ]
            save_training_records(records, data_path, task_configs={"TASK-A": cfg})

            args = SimpleNamespace(
                add_training_data="TASK-A",
                training_data=data_path,
                crfs=[28, 30],
                output_dir="./eval_output",
                after_complete="none",
            )
            fake_result = SimpleNamespace(chunk_results=[_chunk_result((28, 30))])
            with mock.patch.object(
                add_training_data, "run_dynamic_optimizer", return_value=fake_result
            ) as run_do:
                add_training_data.run_add_training_data(args, "ffmpeg", "ffprobe")

            self.assertEqual(run_do.call_count, 1)
            loaded = load_training_records(data_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["task"], "TASK-A")
            self.assertEqual(
                [p["crf"] for p in loaded[0]["sweep"]], [28, 30, 32, 34]
            )
            self.assertEqual(loaded[0]["optimal_crf"], 34)
            self.assertEqual(load_task_config(data_path, "TASK-A"), cfg)


if __name__ == "__main__":
    unittest.main()
