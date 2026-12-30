import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from types import SimpleNamespace

from vmaf_enhanced.cli import add_training_data
from vmaf_enhanced.cli.add_training_data import configs_from_task_config, resolve_task_dir
from vmaf_enhanced.models import (
    ChunkInfo,
    ChunkOptimResult,
    DynamicOptimizerConfig,
    EvalConfig,
    QualityResult,
)
from vmaf_enhanced.optimizer import dynamic as dynamic_optimizer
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

    def test_single_supplemental_point_merges_but_standalone_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.jsonl")
            export_training_data([_chunk_result((32, 34), 34, 95.0)], path, task="TASK-A")
            export_training_data(
                [_chunk_result((30,))], path, task="TASK-A", min_sweep_points=1,
            )
            rec = load_training_records(path)[0]
            self.assertEqual([p["crf"] for p in rec["sweep"]], [30, 32, 34])
            self.assertEqual(rec["optimal_crf"], 34)

            path2 = os.path.join(tmp, "other.jsonl")
            export_training_data(
                [_chunk_result((30,))], path2, task="TASK-B", min_sweep_points=1,
            )
            self.assertEqual(load_training_records(path2), [])

    def test_task_config_from_manifest_keeps_source_keyframes(self):
        cfg = task_config_from_manifest({
            "source": {"path": "x.mp4"},
            "source_keyframes": [0, 150],
        })
        self.assertEqual(cfg["source_keyframes"], [0, 150])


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
            # sweep-only 只保留训练数据需要的 VMAF，不计算 PSNR/SSIM/AVQT
            self.assertFalse(cfg.enable_psnr)
            self.assertFalse(cfg.enable_ssim)
            self.assertFalse(cfg.enable_avqt)
            cfg_full, _ = configs_from_task_config(
                manifest, [28], os.path.join(tmp, "work2"),
                "ffmpeg", "ffprobe", training_sweep_only=False,
            )
            self.assertTrue(cfg_full.enable_psnr)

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
            ) as run_do, \
                 mock.patch.object(
                     add_training_data, "probe_color_metadata",
                     return_value={"fps": 30.0, "total_frames": 300},
                 ), \
                 mock.patch(
                     "vmaf_enhanced.optimizer.reuse.get_keyframe_frames",
                     return_value=[0, 150],
                 ):
                add_training_data.run_add_training_data(args, "ffmpeg", "ffprobe")

            self.assertEqual(run_do.call_count, 1)
            # 复用训练数据中的镜头划分与特征，跳过重新检测/特征提取
            kwargs = run_do.call_args.kwargs
            self.assertEqual(len(kwargs["chunks"]), 1)
            self.assertEqual(kwargs["chunks"][0].start_frame, 0)
            self.assertEqual(kwargs["chunks"][0].end_frame, 300)
            self.assertEqual(
                kwargs["features_by_chunk"][0]["si"],
                _chunk_result((28, 30)).features["si"],
            )
            loaded = load_training_records(data_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["task"], "TASK-A")
            self.assertEqual(
                [p["crf"] for p in loaded[0]["sweep"]], [28, 30, 32, 34]
            )
            self.assertEqual(loaded[0]["optimal_crf"], 34)
            saved_config = load_task_config(data_path, "TASK-A")
            self.assertEqual(saved_config.get("source_keyframes"), [0, 150])
            self.assertEqual(
                {k: v for k, v in saved_config.items() if k != "source_keyframes"},
                cfg,
            )

    def test_add_mode_falls_back_when_stored_chunk_layout_invalid(self):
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
            # 源视频总帧数与存储的 chunk 几何不一致 -> 回退镜头检测
            with mock.patch.object(
                add_training_data, "run_dynamic_optimizer", return_value=fake_result
            ) as run_do, \
                 mock.patch.object(
                     add_training_data, "probe_color_metadata",
                     return_value={"fps": 30.0, "total_frames": 400},
                 ), \
                 mock.patch(
                     "vmaf_enhanced.optimizer.reuse.get_keyframe_frames",
                     return_value=[],
                 ):
                add_training_data.run_add_training_data(args, "ffmpeg", "ffprobe")

            self.assertEqual(run_do.call_count, 1)
            self.assertIsNone(run_do.call_args.kwargs["chunks"])
            self.assertIsNone(run_do.call_args.kwargs["features_by_chunk"])

    def test_post_process_prefers_reused_features(self):
        chunk = ChunkInfo(index=0, start_frame=0, end_frame=300, fps=30.0)
        sweep = [
            QualityResult(label="crf26", bitrate_kbps=1000.0, crf=26, vmaf=98.0),
        ]
        cr = ChunkOptimResult(chunk=chunk, sweep_results=sweep)
        cfg = EvalConfig(reference="src.mp4", output_dir="out")
        do_cfg = DynamicOptimizerConfig(export_training_data=True)
        stored = {
            "chunk_index": 0, "start_time": 0.0, "end_time": 10.0,
            "duration": 10.0, "frame_count": 300,
            "si": 11.0, "ti": 0.5, "mean_luma": 20.0, "luma_range": 250.0,
        }
        with mock.patch.object(
            dynamic_optimizer, "extract_shot_features"
        ) as extract:
            dynamic_optimizer._post_process_chunk(
                cr, cfg, do_cfg, features_by_chunk={0: stored},
            )
        extract.assert_not_called()
        self.assertEqual(cr.features, stored)
        self.assertIsNot(cr.features, stored)

    def test_post_process_extracts_when_reused_features_invalid(self):
        chunk = ChunkInfo(index=0, start_frame=0, end_frame=300, fps=30.0)
        sweep = [
            QualityResult(label="crf26", bitrate_kbps=1000.0, crf=26, vmaf=98.0),
        ]
        cr = ChunkOptimResult(chunk=chunk, sweep_results=sweep)
        cfg = EvalConfig(reference="src.mp4", output_dir="out")
        do_cfg = DynamicOptimizerConfig(export_training_data=True)
        bad = {"chunk_index": 0, "frame_count": 999, "si": 11.0, "ti": 0.5}
        fresh = dict(bad, frame_count=300)
        with mock.patch.object(
            dynamic_optimizer, "extract_shot_features", return_value=fresh
        ) as extract:
            dynamic_optimizer._post_process_chunk(
                cr, cfg, do_cfg, features_by_chunk={0: bad},
            )
        extract.assert_called_once()
        self.assertEqual(cr.features, fresh)

    def _seed_task_with_sweep(self, tmp, sweep_crfs):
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
        }
        base = _chunk_result(tuple(sweep_crfs), optimal_crf=sweep_crfs[-1], task_vmaf=95.0)
        records = [
            {
                "task": "TASK-A",
                "features": base.features,
                "sweep": [
                    {"crf": p.crf, "bitrate_kbps": p.bitrate_kbps, "vmaf": p.vmaf}
                    for p in base.sweep_results
                ],
                "optimal_crf": sweep_crfs[-1], "optimal_vmaf": 95.0,
                "optimal_bitrate_kbps": base.sweep_results[-1].bitrate_kbps,
            }
        ]
        save_training_records(records, data_path, task_configs={"TASK-A": cfg})
        return data_path

    def test_add_mode_skips_crfs_already_present_in_all_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = self._seed_task_with_sweep(tmp, (28, 30))
            args = SimpleNamespace(
                add_training_data="TASK-A",
                training_data=data_path,
                crfs=[28, 26],
                output_dir="./eval_output",
                after_complete="none",
            )
            fake_result = SimpleNamespace(chunk_results=[_chunk_result((26,))])
            with mock.patch.object(
                add_training_data, "run_dynamic_optimizer", return_value=fake_result
            ) as run_do, \
                 mock.patch.object(
                     add_training_data, "probe_color_metadata",
                     return_value={"fps": 30.0, "total_frames": 300},
                 ), \
                 mock.patch(
                     "vmaf_enhanced.optimizer.reuse.get_keyframe_frames",
                     return_value=[0, 150],
                 ):
                add_training_data.run_add_training_data(args, "ffmpeg", "ffprobe")

            self.assertEqual(run_do.call_count, 1)
            self.assertEqual(run_do.call_args.args[0].crfs, [26])
            # 单个新增点也能合并进已有记录（不因 <2 点被丢弃）
            rec = load_training_records(data_path)[0]
            self.assertEqual([p["crf"] for p in rec["sweep"]], [26, 28, 30])
            self.assertEqual(rec["optimal_crf"], 30)

    def test_add_mode_exits_when_all_requested_crfs_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = self._seed_task_with_sweep(tmp, (28, 30))
            before = open(data_path, encoding="utf-8").read()
            args = SimpleNamespace(
                add_training_data="TASK-A",
                training_data=data_path,
                crfs=[30, 28],
                output_dir="./eval_output",
                after_complete="none",
            )
            with mock.patch.object(
                add_training_data, "run_dynamic_optimizer"
            ) as run_do:
                add_training_data.run_add_training_data(args, "ffmpeg", "ffprobe")

            run_do.assert_not_called()
            self.assertEqual(open(data_path, encoding="utf-8").read(), before)


class AutoQualityTrainingDataTest(unittest.TestCase):
    def test_export_writes_per_frame_tail_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.jsonl")
            cr = _chunk_result((28, 30), 30, 95.0)
            cr.sweep_results[0].vmaf_p1 = 95.25
            cr.sweep_results[0].vmaf_p5 = 96.5
            cr.sweep_results[0].vmaf_min = 93.0
            cr.sweep_results[1].vmaf_frames = [94.0] * 5 + [99.0] * 95
            export_training_data([cr], path, task="TASK-A")
            rec = load_training_records(path)[0]
            pts = {p["crf"]: p for p in rec["sweep"]}
            self.assertEqual(pts[28]["vmaf_p1"], 95.25)
            self.assertEqual(pts[28]["vmaf_p5"], 96.5)
            self.assertEqual(pts[28]["vmaf_min"], 93.0)
            self.assertAlmostEqual(pts[30]["vmaf_min"], 94.0)
            self.assertIn("vmaf_p1", pts[30])
            self.assertIn("vmaf_p5", pts[30])

    def test_missing_crfs_resweep_returns_all_requested(self):
        entry = {"chunks": [{"sweep": [
            {"crf": 30, "vmaf": 96.0}, {"crf": 40, "vmaf": 94.0},
        ]}]}
        missing, skipped = add_training_data._missing_crfs(
            entry, [30, 40], resweep=True
        )
        self.assertEqual(missing, [30, 40])
        self.assertEqual(skipped, [])
        # default keeps the skip-already-present behaviour
        missing, skipped = add_training_data._missing_crfs(entry, [30, 40])
        self.assertEqual(missing, [])
        self.assertEqual(skipped, [30, 40])

    def test_resweep_merge_refreshes_legacy_point_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.jsonl")
            legacy_cr = _chunk_result((28, 30), None)
            export_training_data([legacy_cr], path, task="TASK-A")
            rec = load_training_records(path)[0]
            self.assertNotIn("vmaf_p1", rec["sweep"][0])

            fresh = _chunk_result((28, 30), None)
            for i, p in enumerate(fresh.sweep_results):
                p.vmaf_p1 = 96.1 + i * 0.1
                p.vmaf_p5 = 97.0
                p.vmaf_min = 94.2
            export_training_data([fresh], path, task="TASK-A")
            rec = load_training_records(path)[0]
            self.assertEqual(len(rec["sweep"]), 2)
            self.assertEqual(rec["sweep"][0]["vmaf_p1"], 96.1)
            self.assertEqual(rec["sweep"][0]["vmaf_min"], 94.2)


if __name__ == "__main__":
    unittest.main()
