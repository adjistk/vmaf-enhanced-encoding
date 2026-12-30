"""“添加训练数据”模式：从训练数据任务的 config 块复用编码参数，仅扫描新 CRF 并合并进训练集。"""

import json
import logging
import os

from ..models import DynamicOptimizerConfig, EvalConfig
from ..encoding.options import validate_hw_accel_support
from ..optimizer.dynamic import run_dynamic_optimizer
from ..optimizer.training_data import (
    export_training_data,
    load_task_config,
    task_config_from_manifest,
)
from ..utils.power import schedule_after_complete

log = logging.getLogger(__name__)


def resolve_task_dir(task: str):
    """Legacy fallback: resolve a task output directory containing run_manifest.json.

    Returns (task_name, task_dir, manifest_path) or (None, None, None).
    """
    candidates = [task]
    if not os.path.isabs(task) and os.sep not in task and "/" not in task:
        candidates.append(os.path.join("output", task))
    for candidate in candidates:
        manifest_path = os.path.join(candidate, "run_manifest.json")
        if os.path.isdir(candidate) and os.path.isfile(manifest_path):
            task_dir = os.path.abspath(candidate)
            return os.path.basename(task_dir), task_dir, os.path.abspath(manifest_path)
    return None, None, None


def configs_from_task_config(config: dict, crfs: list, output_dir: str,
                             ffmpeg_path: str, ffprobe_path: str,
                             *, training_sweep_only: bool = True,
                             vmaf_target: float | None = None,
                             no_concat: bool | None = None):
    """Build EvalConfig / DynamicOptimizerConfig from a task's stored config."""
    source = config.get("source") or {}
    ec = config.get("encode_config") or {}
    do = config.get("dynamic_optimizer") or {}
    metrics = ec.get("metrics") or {}
    hdr = config.get("hdr_vmaf") or {}

    reference = source.get("path", "")
    vmaf_model = ec.get("vmaf_model", "")
    if vmaf_model == "FFmpeg built-in default":
        vmaf_model = ""
    force_pix_fmt = ec.get("force_pix_fmt", "auto")
    if force_pix_fmt == "auto":
        force_pix_fmt = ""

    cfg = EvalConfig(
        reference=reference,
        output_dir=output_dir,
        codec=ec.get("codec", "libx264"),
        preset=ec.get("preset", "medium"),
        crfs=list(crfs),
        enable_vmaf=bool(metrics.get("vmaf", True)),
        enable_psnr=bool(metrics.get("psnr", True)),
        enable_ssim=bool(metrics.get("ssim", False)),
        enable_avqt=bool(metrics.get("avqt", False)),
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        vmaf_model=vmaf_model,
        vmaf_accel=ec.get("vmaf_accel", "auto"),
        vmaf_cuda_jobs=int(ec.get("vmaf_cuda_jobs", 4)),
        hw_encoder_jobs=int(ec.get("hw_encoder_jobs", 1)),
        hw_encoder_sessions=int(ec.get("hw_encoder_sessions", 8)),
        threads=int(ec.get("threads", 0)),
        hw_accel=ec.get("hw_accel", "none"),
        decode_accel=ec.get("decode_accel", "auto"),
        parallel_jobs=int(ec.get("parallel_jobs", 2)),
        keyframe_interval=int(ec.get("keyframe_interval", 0)),
        force_pix_fmt=force_pix_fmt,
        preserve_hdr=bool(ec.get("preserve_hdr", True)),
        hdr_vmaf_normalise=bool(hdr.get("hdr_vmaf_normalise", False)),
        hdr_vmaf_normalise_locked=True,
    )

    if vmaf_target is None:
        vmaf_target = float(do.get("vmaf_target", 93.0))
    if no_concat is None:
        no_concat = bool(training_sweep_only)
    do_cfg = DynamicOptimizerConfig(
        scene_threshold=float(do.get("scene_threshold", 27.0)),
        min_chunk_duration=float(do.get("min_chunk_duration_s", 2.0)),
        vmaf_target=float(vmaf_target),
        optimize_mode=(
            do.get("optimize_mode", "crf") if training_sweep_only else "crf"
        ),
        detector=do.get("detector", "ffmpeg"),
        no_concat=no_concat,
        encoder_context_duration=float(do.get("encoder_context_s", 2.0)),
        export_training_data=bool(training_sweep_only),
        training_sweep_only=bool(training_sweep_only),
    )
    return cfg, do_cfg


def run_add_training_data(args, ffmpeg_path: str, ffprobe_path: str) -> None:
    task_arg = args.add_training_data
    task_name = os.path.basename(os.path.normpath(task_arg))

    # 优先从训练数据文件的任务 config 块读取（不依赖输出目录仍存在）
    task_config = load_task_config(args.training_data, task_name)
    task_dir = None
    if task_config:
        log.info("Task config source: training data task %r", task_name)
    else:
        # 兼容旧数据：回退到 output/<task>/run_manifest.json
        resolved_name, task_dir, manifest_path = resolve_task_dir(task_arg)
        if not manifest_path:
            log.error(
                "Task %r has no config in %s and no legacy task output directory "
                "containing run_manifest.json was found.",
                task_name, args.training_data,
            )
            return
        try:
            with open(manifest_path, encoding="utf-8") as f:
                manifest = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            log.error("Could not read task manifest %s: %s", manifest_path, exc)
            return
        task_name = resolved_name
        task_config = task_config_from_manifest(manifest)
        log.info("Task config source: legacy manifest %s", manifest_path)

    if args.output_dir and args.output_dir != "./eval_output":
        output_dir = args.output_dir
    else:
        crf_tag = "_".join(str(v) for v in sorted(set(args.crfs)))
        scratch_base = task_dir or os.path.dirname(os.path.abspath(args.training_data))
        output_dir = os.path.join(
            scratch_base, f"{task_name}_training_sweep_{crf_tag}"
        )

    cfg, do_cfg = configs_from_task_config(
        task_config, args.crfs, output_dir, ffmpeg_path, ffprobe_path,
    )
    if not cfg.reference or not os.path.exists(cfg.reference):
        log.error("Task source video not found: %r", cfg.reference)
        return
    try:
        validate_hw_accel_support(cfg.codec, cfg.hw_accel)
    except ValueError as exc:
        log.error("%s", exc)
        return

    log.info("=== Add Training Data ===")
    log.info("Task      : %s", task_name)
    log.info("Source    : %s", cfg.reference)
    log.info("Codec     : %s  hw=%s  decode=%s  preset=%s",
             cfg.codec, cfg.hw_accel, cfg.decode_accel, cfg.preset)
    log.info("Sweep     : CRF %s (sweep-only, no final encode / metrics / concat)",
             cfg.crfs)
    log.info("Data file : %s", args.training_data)
    log.info("Work dir  : %s", output_dir)

    do_result = run_dynamic_optimizer(cfg, do_cfg)
    if not do_result.chunk_results:
        log.error("No chunk results produced. Check errors above.")
        return

    export_training_data(
        do_result.chunk_results, args.training_data,
        task=task_name, task_config=task_config,
    )
    log.info("=== Add Training Data complete: %s ===", args.training_data)
    schedule_after_complete(args.after_complete)
