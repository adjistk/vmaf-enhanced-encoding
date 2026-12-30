"""复用训练数据 VMAF 信息直接编码模式：换 target 无需重新扫 CRF。"""

import json
import logging
import os

from ..models import QualityResult
from ..encoding.options import validate_hw_accel_support
from ..optimizer.reuse import run_reuse_training_data_controller
from ..optimizer.training_data import (
    load_task_entry,
    task_config_from_manifest,
)
from ..reporting.csv_export import export_chunk_csv, export_csv
from ..reporting.manifest import write_run_manifest
from ..utils.power import schedule_after_complete
from .add_training_data import configs_from_task_config, resolve_task_dir

log = logging.getLogger(__name__)


def _load_fallback_config(task_arg: str):
    _name, _task_dir, manifest_path = resolve_task_dir(task_arg)
    if not manifest_path:
        return None
    try:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return task_config_from_manifest(manifest)


def run_reuse_training_data(args, ffmpeg_path: str, ffprobe_path: str) -> None:
    task_arg = args.reuse_training_data
    task_name = os.path.basename(os.path.normpath(task_arg))
    entry = load_task_entry(args.training_data, task_name)
    if not entry:
        log.error(
            "Task %r not found in training data %s.",
            task_name, args.training_data,
        )
        return

    task_config = entry.get("config")
    if not isinstance(task_config, dict):
        task_config = _load_fallback_config(task_arg)
        if task_config is None:
            log.error(
                "Task %r has no config block in %s and no legacy "
                "output/%s/run_manifest.json fallback was found.",
                task_name, args.training_data, task_name,
            )
            return
        log.info("Task config source: legacy manifest for %r", task_name)
    else:
        log.info("Task config source: training data task %r", task_name)

    crfs = sorted({
        int(p["crf"])
        for chunk in (entry.get("chunks") or [])
        for p in (chunk.get("sweep") or [])
        if isinstance(p, dict) and p.get("crf") is not None
    })
    if not crfs:
        log.error("Task %r has no stored sweep points in training data.", task_name)
        return

    target = float(args.vmaf_target)
    if args.output_dir and args.output_dir != "./eval_output":
        output_dir = args.output_dir
    else:
        output_dir = os.path.join("output", f"{task_name}_target{target:g}")

    cfg, do_cfg = configs_from_task_config(
        task_config, crfs, output_dir, ffmpeg_path, ffprobe_path,
        training_sweep_only=False, vmaf_target=target,
        no_concat=bool(args.no_concat),
    )
    cfg.copy_audio = bool(args.copy_audio)
    if not cfg.reference or not os.path.exists(cfg.reference):
        log.error("Task source video not found: %r", cfg.reference)
        return
    try:
        validate_hw_accel_support(cfg.codec, cfg.hw_accel)
    except ValueError as exc:
        log.error("%s", exc)
        return

    log.info("=== Reuse Training Data Encode ===")
    log.info("Task      : %s  (config from %s)", task_name, args.training_data)
    log.info("Source    : %s", cfg.reference)
    log.info("Codec     : %s  hw=%s  decode=%s  preset=%s",
             cfg.codec, cfg.hw_accel, cfg.decode_accel, cfg.preset)
    log.info("VMAF target: %.1f  (reusing stored sweep CRFs %s)", target, crfs)
    log.info("Output    : %s", output_dir)

    try:
        do_result = run_reuse_training_data_controller(
            cfg, do_cfg, entry, target,
        )
    except ValueError as exc:
        log.error("Reuse-training-data encoding failed: %s", exc)
        return
    if not do_result.chunk_results:
        log.error("No chunk results produced. Check errors above.")
        return

    chunk_csv = os.path.join(output_dir, "chunks_results.csv")
    export_chunk_csv(do_result.chunk_results, chunk_csv)
    agg_result = QualityResult(
        label="reuse_training_data",
        bitrate_kbps=do_result.aggregate_bitrate_kbps,
        vmaf=do_result.aggregate_vmaf,
        psnr=do_result.aggregate_psnr,
        output_path=do_result.final_video_path,
    )
    export_csv([agg_result], os.path.join(output_dir, "results.csv"))
    write_run_manifest(
        cfg, args, mode="reuse_training_data",
        do_cfg=do_cfg, chunk_results=do_result.chunk_results,
    )

    log.info("=== Reuse Training Data Encode complete. Outputs in %s ===", output_dir)
    if do_result.final_video_path:
        log.info("Final video  : %s", do_result.final_video_path)
    log.info("Per-chunk CSV: %s", chunk_csv)
    schedule_after_complete(args.after_complete)
