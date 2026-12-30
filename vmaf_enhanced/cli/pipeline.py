"""`pipeline` subcommand: standard sweep, dynamic optimizer, learned controller."""

import argparse
import json
import logging
import os
import re
from pathlib import Path

from ..models import DynamicOptimizerConfig, EvalConfig, QualityResult
from ..encoding.options import CODEC_PROFILES, validate_hw_accel_support
from ..ffmpeg.binaries import resolve_ffmpeg_path, resolve_ffprobe_path
from ..ffmpeg.resources import default_hw_encoder_jobs
from ..optimizer.dynamic import run_dynamic_optimizer
from ..optimizer.learned import run_learned_controller
from ..optimizer.model import HAS_NUMPY, RDCurveModel, tail_gap_field
from ..optimizer.pipeline import run_pipeline
from ..optimizer.training_data import (
    export_training_data,
    load_training_records,
    task_config_from_manifest,
)
from .add_training_data import run_add_training_data
from .reuse_training_data import run_reuse_training_data
from ..reporting.csv_export import (
    export_chunk_csv,
    export_csv,
    export_prediction_accuracy_csv,
)
from ..reporting.manifest import (
    build_run_manifest,
    save_run_manifest,
    write_run_manifest,
)
from ..reporting.plots import plot_rd_curves, plot_temporal
from ..source.validation import validate_source
from ..utils.power import AFTER_COMPLETE_CHOICES, schedule_after_complete

log = logging.getLogger(__name__)

_CRF_RANGE_RE = re.compile(r"(\d+)\s*-\s*(\d+)(?::(\d+))?")
_CRF_SLICE_RE = re.compile(r"(\d+):(\d+)(?::(\d+))?")


def expand_crf_spec(tokens) -> list:
    """Expand --crfs tokens into a flat list of ints.

    Each token is either a plain integer or an inclusive range:
    START-END[:STEP] or START:END[:STEP] (STEP defaults to 1).
    """
    values = []
    for token in tokens:
        text = str(token).strip()
        match = _CRF_RANGE_RE.fullmatch(text) or _CRF_SLICE_RE.fullmatch(text)
        if match:
            start, end = int(match.group(1)), int(match.group(2))
            step = int(match.group(3)) if match.group(3) else 1
            if step <= 0:
                raise ValueError(f"invalid CRF step in '{token}' (must be > 0)")
            if start > end:
                raise ValueError(f"invalid CRF range '{token}' (start > end)")
            values.extend(range(start, end + 1, step))
            continue
        try:
            values.append(int(text))
        except ValueError:
            raise ValueError(
                f"invalid CRF value '{token}' "
                "(expected an integer or START-END[:STEP])"
            ) from None
    return values


class CrfSpecAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        tokens = values if isinstance(values, (list, tuple)) else [values]
        try:
            expanded = expand_crf_spec(tokens)
        except ValueError as exc:
            parser.error(f"argument {option_string}: {exc}")
        existing = list(getattr(namespace, self.dest, None) or [])
        for value in expanded:
            if value not in existing:
                existing.append(value)
        setattr(namespace, self.dest, existing)


def _effective_crf_search(args) -> str:
    """Resolve the effective CRF search mode from CLI arguments."""
    if args.crf_search:
        return args.crf_search
    if args.auto_quality and args.dynamic_optimizer:
        return "adaptive"
    return "full"


def _validate_auto_args(args) -> bool:
    """Validate auto-quality / CRF-range / criterion arguments."""
    if args.auto_quality:
        if args.no_vmaf:
            log.error("--auto-quality requires VMAF (cannot be used with --no-vmaf)")
            return False
        if (not args.dynamic_optimizer and not args.reuse_training_data
                and not args.model_path):
            log.error("--auto-quality is only supported with --dynamic-optimizer, "
                      "--reuse-training-data or --model-path")
            return False
        if args.model_path and args.bit_budget_kbps > 0:
            log.error("--auto-quality cannot be combined with --bit-budget-kbps")
            return False
        if args.dynamic_optimizer and args.optimize_mode == "bitrate":
            log.error("--auto-quality only supports --optimize-mode crf")
            return False
    if args.crf_search == "adaptive" and not args.auto_quality:
        log.error("--crf-search adaptive requires --auto-quality")
        return False
    lo, hi = args.crf_range
    if lo < 0 or hi > 63 or lo > hi:
        log.error("--crf-range must satisfy 0 <= LO <= HI <= 63 (got %s %s)", lo, hi)
        return False
    if not (0.0 <= float(args.tail_min_vmaf) <= 100.0):
        log.error("--tail-min-vmaf must be between 0 and 100")
        return False
    if float(args.plateau_slope) <= 0:
        log.error("--plateau-slope must be > 0")
        return False
    if int(getattr(args, "training_anchor_step", 6)) < 2:
        log.error("--training-anchor-step must be >= 2")
        return False
    if args.resweep and not args.add_training_data:
        log.warning("--resweep only applies to --add-training-data; ignoring")
    return True


def build_parser(prog=None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Video quality evaluation pipeline (VMAF, PSNR, SSIM, AVQT) with RD-curve graphs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("reference", nargs="?", default="",
                   help="Path to reference (original) video file. Not used in "
                        "--train-model / --add-training-data modes.")
    p.add_argument("-o", "--output-dir", default="./eval_output",
                   help="Directory for outputs")
    p.add_argument("--validate", action="store_true",
                   help="Run source validation checks and exit without processing. "
                        "Use before batch runs to catch bad source files early.")
    p.add_argument("--codec", default="libx264",
                   choices=list(CODEC_PROFILES.keys()),
                   help="Video codec to use for encoding "
                        "(libsvtav1 is the fastest AV1 software encoder; "
                        "libaom-av1 is reference AV1 — very slow)")
    p.add_argument("--preset", default="medium", help="Encoder preset")
    p.add_argument("--bitrates", nargs="+", type=float,
                   default=[200, 500, 1000, 2000, 4000, 8000],
                   metavar="KBPS", help="Bitrate sweep values in kbps")
    p.add_argument("--crfs", nargs="+", default=[], metavar="CRF",
                   action=CrfSpecAction,
                   help="CRF sweep values (overrides --bitrates). Accepts plain "
                        "integers and inclusive ranges START-END[:STEP] (or "
                        "START:END[:STEP]), e.g. '--crfs 24-36:2 40'")
    p.add_argument("--no-vmaf", action="store_true", help="Disable VMAF")
    p.add_argument("--no-psnr", action="store_true", help="Disable PSNR")
    p.add_argument("--ssim", action=argparse.BooleanOptionalAction, default=False,
                   help="Enable SSIM measurement (disabled by default; "
                        "libvmaf_cuda's float_ssim feature is by far the slowest part of the sweep)")
    p.add_argument("--avqt", action="store_true", help="Enable AVQT evaluation")
    p.add_argument("--avqt-path", default="avqt", help="Path to AVQT binary")
    p.add_argument("--vmaf-model", default="",
                   help="Path to custom VMAF model .json.  Auto-selected if not set: "
                        "4K source → vmaf_4k_v0.6.1.json, HD → vmaf_v0.6.1.json. "
                        "Omit to use the auto-detected model or FFmpeg's built-in default.")
    p.add_argument("--pix-fmt", default="",
                   help="Force output pixel format (e.g. 'yuv420p' to downgrade 10-bit HDR "
                        "source to 8-bit for Finder preview, or 'yuv420p10le' to preserve bit "
                        "depth). Default: auto-match source (10-bit source → yuv420p10le). "
                        "Note: 10-bit H.264 (High 10) is not previewed by macOS QuickTime — "
                        "use --codec libx265 to preserve HDR and get Finder preview.")
    p.add_argument("--no-preserve-hdr", action="store_true",
                   help="Disable HDR metadata passthrough (color primaries, transfer, "
                        "mastering display, MaxCLL/MaxFALL). Use when intentionally "
                        "converting HDR to SDR or the encoder rejects the metadata.")
    # HDR VMAF normalisation: auto-enabled for PQ/HLG sources; explicit flags override.
    hdr_norm = p.add_mutually_exclusive_group()
    hdr_norm.add_argument("--hdr-vmaf-normalise", action="store_true", default=False,
                          help="Force-enable HDR VMAF normalisation: PQ → scene-linear "
                               "(npl=203) → BT.709 gamma before scoring. Auto-enabled for "
                               "PQ/HLG sources; use this flag to apply it to SDR content too.")
    hdr_norm.add_argument("--no-hdr-vmaf-normalise", action="store_true", default=False,
                          help="Disable HDR VMAF normalisation even for PQ/HLG sources. "
                               "Use when comparing results to pre-normalised SDR VMAF scores "
                               "or when your FFmpeg build lacks zscale support.")
    p.add_argument("--ffmpeg", default="",
                   help="Path to ffmpeg binary (default: AVENC_FFMPEG env var, else 'ffmpeg')")
    p.add_argument("--ffprobe", default="",
                   help="Path to ffprobe binary (default: AVENC_FFPROBE env var, else sibling of ffmpeg, else 'ffprobe')")
    p.add_argument("--vmaf-accel", default="auto", choices=["auto", "cuda", "cpu"],
                   help="VMAF feature extraction backend: auto (CUDA if FFmpeg has "
                        "libvmaf_cuda and source height >= 1080), cuda, or cpu. "
                        "HDR VMAF normalisation uses CPU-only zscale and always "
                        "forces the CPU backend.")
    p.add_argument("--vmaf-cuda-jobs", type=int, default=4, metavar="N",
                   help="Max concurrent libvmaf_cuda measurement processes (default 4; "
                        "counts FFmpeg processes, not lanes within a process). "
                        "4 lets up to four chunk-final measurements run in parallel "
                        "while staying within sweep-phase VRAM; raise only if VRAM permits.")
    p.add_argument("--keep-encoded", action="store_true",
                   help="Keep encoded video files after evaluation")
    p.add_argument("--copy-audio", action=argparse.BooleanOptionalAction, default=True,
                   help="Copy the source audio track into the final assembled video "
                        "(stream copy, video is not re-encoded). Enabled by default; "
                        "use --no-copy-audio for video-only output. Applies to dynamic "
                        "optimizer / learned controller final output.")
    p.add_argument("--linear-scale", action="store_true",
                   help="Use linear x-axis instead of log scale for RD curves")
    p.add_argument("--after-complete", default="none", choices=list(AFTER_COMPLETE_CHOICES),
                   help="Action to perform 60 seconds after the task finishes successfully: "
                        "none, shutdown, or sleep.")
    p.add_argument("--threads", type=int, default=0,
                   help="Number of encoder threads (0=auto)")
    p.add_argument("--hw-accel", default="none",
                   choices=["none", "videotoolbox", "nvenc", "qsv", "amf"],
                   help="GPU/hardware acceleration backend (videotoolbox=Apple, nvenc=NVIDIA, qsv=Intel, amf=AMD). "
                        "Combinations unsupported by the chosen codec are rejected at startup.")
    p.add_argument("--decode-accel", default="auto", choices=["auto", "cpu"],
                   help="Video decode backend, independent of --hw-accel: "
                        "auto follows the encoder backend's hardware decoder; "
                        "cpu forces software decode (useful when GPU encode/VMAF "
                        "already saturate the GPU).")
    p.add_argument("--hw-encoder-jobs", type=int, default=None, metavar="N",
                   help="Max concurrent hardware-encoder FFmpeg processes for non-NVENC "
                        "backends (default 1). Raising this on VideoToolbox overlaps "
                        "sweep/final encodes but may cause media-engine contention. "
                        "NVENC uses --hw-encoder-sessions instead.")
    p.add_argument("--hw-encoder-sessions", type=int, default=8, metavar="N",
                   help="Max concurrent NVENC encode sessions system-wide (default 8). "
                        "One multi-lane sweep opens one session per lane, so 8 lets a "
                        "7-lane sweep overlap with a 1-session final encode.")
    p.add_argument("--jobs", type=int, default=2,
                   help="Parallel chunk workers (dynamic optimizer / learned controller). "
                        "Ignored in standard single-sweep mode.")
    p.add_argument("--keyframe-interval", type=int, default=0, metavar="FRAMES",
                   help="Force keyframe every N frames in all encodes (-g N). "
                        "Recommended for ABR streaming: 48 for 24fps/2s, 60 for 30fps/2s. "
                        "0 = encoder default.")

    # ── Dynamic Optimizer ─────────────────────────────────────────────────────
    do = p.add_argument_group("Dynamic Optimizer (Netflix-style per-shot encoding)")
    do.add_argument("--dynamic-optimizer", action="store_true",
                    help="Enable per-shot adaptive encode sweep")
    do.add_argument("--scene-threshold", type=float, default=27.0, metavar="N",
                    help="Shot detection sensitivity 0–100. FFmpeg: divided by 100 for "
                         "scene expr. PySceneDetect: used directly. Higher = fewer cuts. (default: 27)")
    do.add_argument("--min-chunk-duration", type=float, default=2.0, metavar="SECONDS",
                    help="Merge chunks shorter than this into the next one (default: 2.0s)")
    do.add_argument("--vmaf-target", type=float, default=93.0,
                    help="VMAF floor for optimal encode selection (default: 93.0)")
    do.add_argument("--optimize-mode", default="crf", choices=["crf", "bitrate"],
                    help="Whether to sweep and select using CRF or bitrate ladder (default: crf)")
    do.add_argument("--detector", default="ffmpeg", choices=["ffmpeg", "pyscenedetect"],
                    help="Scene detection backend; pyscenedetect requires: pip install scenedetect")
    do.add_argument("--no-concat", action="store_true",
                    help="Skip final FFmpeg concat; leave per-chunk encodes in place")
    do.add_argument("--encoder-context", type=float, default=2.0, metavar="SECONDS",
                    help="Pre-roll context duration for encoder look-ahead warm-up (default: 2.0s). "
                         "The encoder sees this many seconds of prior frames before the chunk "
                         "boundary, improving rate allocation at the start of each chunk. "
                         "Set to 0 to disable (faster but cold look-ahead at every boundary).")
    do.add_argument("--export-training-data", default="", metavar="PATH",
                    help="After a --dynamic-optimizer run, export oracle training data to this "
                         "JSON Lines file. Each line contains {features, sweep, optimal_crf, …} "
                         "for one chunk. Accumulate across titles, then train with --train-model.")
    do.add_argument("--training-sweep-only", action="store_true",
                    help="With --dynamic-optimizer --export-training-data: run only the "
                         "per-chunk sweep and feature extraction, then export training "
                         "records. Skips optimal selection, per-chunk final encode, final "
                         "quality measurement, and final concat.")
    do.add_argument("--add-training-data", default="", metavar="TASK",
                    help="添加训练数据模式: TASK is an existing task name stored in "
                         "--training-data (legacy fallback: output/<task>/run_manifest.json). "
                         "Reuses that task's source + encoding parameters from its "
                         "config block, runs a sweep-only pass for --crfs, and merges "
                         "the records into --training-data under that task.")
    do.add_argument("--auto-quality", action="store_true",
                    help="逐 chunk 自动质量判定: 用逐帧 VMAF 低分位(默认 P1>=95)作为下限, "
                         "达不到时按 VMAF(CRF) 均值曲线的饱和拐点停止; 配合 "
                         "--dynamic-optimizer 时自动做自适应 CRF 搜索, 配合 "
                         "--reuse-training-data 时用存量逐帧分位统计自动选档, 配合 "
                         "--model-path 时用模型预测尾帧差值得到有效目标后预测 CRF。")
    do.add_argument("--tail-percentile", type=float, default=1.0,
                    choices=[0.0, 1.0, 5.0],
                    help="自动判定使用的逐帧 VMAF 分位口径 (0=最低帧, 1=P1, 5=P5; 默认 1.0)")
    do.add_argument("--tail-min-vmaf", type=float, default=95.0,
                    help="自动判定的分位下限, 选中最低码率满足该下限的 CRF (默认 95.0)")
    do.add_argument("--plateau-slope", type=float, default=0.05,
                    help="分位下限不可达时的饱和拐点阈值: 均值 VMAF 每 1 CRF 增益低于该值即停止 (默认 0.05)")
    do.add_argument("--crf-range", nargs=2, type=int, default=[10, 46], metavar=("LO", "HI"),
                    help="自适应搜索的 CRF 闭区间 (默认 10 46); 显式 --crfs 优先")
    do.add_argument("--crf-search", default=None, choices=["adaptive", "full"],
                    help="动态优化 CRF 搜索模式: adaptive=粗探+二分, full=全量扫描。"
                         "默认: --auto-quality 时 adaptive, 否则 full")
    do.add_argument("--training-anchor-step", type=int, default=6, metavar="N",
                    help="--auto-quality 与 --export-training-data/--training-sweep-only "
                         "同时使用时的训练锚点 CRF 步长: 先均匀探测锚点保证 RD 曲线拟合精度, "
                         "再做自适应细化 (默认 6; 越大编码越少但拟合样本越稀)")
    do.add_argument("--resweep", action="store_true",
                    help="仅配合 --add-training-data: 即使 CRF 已存在也重新扫描, "
                         "覆盖更新该点的逐帧分位统计")

    # ── Learned Encoding Controller ───────────────────────────────────────────
    lc = p.add_argument_group(
        "Learned Encoding Controller",
        description=(
            "Train an RDCurveModel from oracle data, then run a predict-mode pipeline "
            "that replaces per-chunk CRF sweeps with a single cheap feature pass + model inference."
        ),
    )
    lc.add_argument("--train-model", default="", metavar="OUTPUT_JSON",
                    help="Train RDCurveModel from --training-data and save weights to OUTPUT_JSON. "
                         "Requires numpy.  Example: --train-model model.json --training-data records.jsonl")
    lc.add_argument("--training-data", default="", metavar="JSONL_PATH",
                    help="JSON Lines file produced by one or more --export-training-data runs. "
                         "Required when using --train-model, --add-training-data, or "
                         "--reuse-training-data.")
    lc.add_argument("--reuse-training-data", default="", metavar="TASK",
                    help="复用训练数据直接编码: TASK is a task name stored in "
                         "--training-data. Reuses its config and stored per-chunk "
                         "VMAF sweeps to pick the best stored CRF for --vmaf-target "
                         "and encode each chunk once (no sweep). Reference positional "
                         "is not used.")
    lc.add_argument("--model-path", default="", metavar="JSON_PATH",
                    help="Path to a trained RDCurveModel JSON (from --train-model). "
                         "Activates predict mode: one encode per chunk instead of a full CRF sweep.")
    lc.add_argument("--bit-budget-kbps", type=float, default=0.0, metavar="KBPS",
                    help="Title-level mean bitrate target in kbps. Activates the "
                         "TitleBudgetAllocator which assigns per-chunk CRFs via Lagrange "
                         "optimisation to hit the budget while maximising aggregate VMAF. "
                         "Requires --model-path. If omitted, per-chunk prediction uses --vmaf-target.")
    return p


def main(argv=None):
    args = build_parser(prog="python -m vmaf_enhanced pipeline").parse_args(argv)
    if not _validate_auto_args(args):
        return

    # ── Add-training-data mode ────────────────────────────────────────────────
    # python pipeline.py --add-training-data output/JUFE-622-LTX --crfs 28 30 \
    #     --training-data output/data_nvenc_1080p.jsonl
    if args.add_training_data:
        if args.train_model or args.model_path or args.dynamic_optimizer:
            log.error("--add-training-data cannot be combined with --train-model / "
                      "--model-path / --dynamic-optimizer")
            return
        if not args.crfs:
            log.error("--add-training-data requires --crfs (new CRF values to add)")
            return
        data_path = args.training_data or args.export_training_data
        if not data_path:
            log.error("--add-training-data requires --training-data <jsonl_path>")
            return
        args.training_data = data_path
        ffmpeg_path = resolve_ffmpeg_path(args.ffmpeg)
        ffprobe_path = resolve_ffprobe_path(args.ffprobe, ffmpeg_path)
        run_add_training_data(args, ffmpeg_path, ffprobe_path)
        return

    # ── Reuse-training-data mode ──────────────────────────────────────────────
    # python pipeline.py --reuse-training-data JUFE-622-LTX --vmaf-target 95 \
    #     --training-data output/data_nvenc_1080p.jsonl -o output/JUFE-622-LTX-target95
    if args.reuse_training_data:
        if args.train_model or args.model_path or args.dynamic_optimizer:
            log.error("--reuse-training-data cannot be combined with --train-model / "
                      "--model-path / --dynamic-optimizer")
            return
        if not args.training_data:
            log.error("--reuse-training-data requires --training-data <jsonl_path>")
            return
        ffmpeg_path = resolve_ffmpeg_path(args.ffmpeg)
        ffprobe_path = resolve_ffprobe_path(args.ffprobe, ffmpeg_path)
        run_reuse_training_data(args, ffmpeg_path, ffprobe_path)
        return

    if not args.reference:
        log.error("reference video path is required")
        return
    if args.training_sweep_only and not (args.dynamic_optimizer and args.export_training_data):
        log.error("--training-sweep-only requires --dynamic-optimizer and --export-training-data")
        return
    if args.hw_encoder_jobs is None:
        args.hw_encoder_jobs = default_hw_encoder_jobs(args.hw_accel)
    else:
        args.hw_encoder_jobs = max(1, int(args.hw_encoder_jobs))
    ffmpeg_path = resolve_ffmpeg_path(args.ffmpeg)
    ffprobe_path = resolve_ffprobe_path(args.ffprobe, ffmpeg_path)
    args.ffmpeg = ffmpeg_path
    args.ffprobe = ffprobe_path

    cfg = EvalConfig(
        reference=args.reference,
        output_dir=args.output_dir,
        codec=args.codec,
        preset=args.preset,
        bitrates_kbps=args.bitrates,
        crfs=args.crfs,
        enable_vmaf=not args.no_vmaf,
        enable_psnr=not args.no_psnr,
        enable_ssim=args.ssim,
        enable_avqt=args.avqt,
        avqt_path=args.avqt_path,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        vmaf_model=args.vmaf_model,
        vmaf_accel=args.vmaf_accel,
        vmaf_cuda_jobs=args.vmaf_cuda_jobs,
        hw_encoder_jobs=args.hw_encoder_jobs,
        hw_encoder_sessions=args.hw_encoder_sessions,
        keep_encoded=args.keep_encoded,
        copy_audio=args.copy_audio,
        threads=args.threads,
        hw_accel=args.hw_accel,
        decode_accel=args.decode_accel,
        parallel_jobs=args.jobs,
        keyframe_interval=args.keyframe_interval,
        force_pix_fmt=args.pix_fmt,
        preserve_hdr=not args.no_preserve_hdr,
        hdr_vmaf_normalise=args.hdr_vmaf_normalise,
        hdr_vmaf_normalise_locked=args.hdr_vmaf_normalise or args.no_hdr_vmaf_normalise,
    )

    # ── Train-model-only mode ─────────────────────────────────────────────────
    # python pipeline.py placeholder.mov --train-model model.json --training-data records.jsonl
    # This mode never reads the reference path, so it runs before source validation.
    if args.train_model:
        if not args.training_data:
            log.error("--train-model requires --training-data <path_to_jsonl>")
            return
        if not HAS_NUMPY:
            log.error("--train-model requires numpy.  pip install numpy")
            return
        log.info("=== Training RDCurveModel from %s ===", args.training_data)
        try:
            records = load_training_records(args.training_data)
        except (OSError, ValueError) as e:
            log.error("Could not read training data %s: %s", args.training_data, e)
            return
        task_counts = {}
        for rec in records:
            task = rec.get("task") or "(untagged)"
            task_counts[task] = task_counts.get(task, 0) + 1
        log.info("  Loaded %d training records  tasks=%s", len(records), task_counts)
        model = RDCurveModel()
        try:
            model.fit(records)
        except ValueError as e:
            log.error("Training failed: %s", e)
            return
        model.save(args.train_model)
        log.info("=== Model saved → %s ===", args.train_model)
        schedule_after_complete(args.after_complete)
        return

    try:
        validate_hw_accel_support(cfg.codec, cfg.hw_accel)
    except ValueError as exc:
        log.error("%s", exc)
        return

    log.info("=== Video Quality Evaluation Pipeline ===")
    log.info("Reference : %s", cfg.reference)
    log.info("Codec     : %s (preset=%s)", cfg.codec, cfg.preset)

    # ── Source validation (always runs; --validate exits after report) ────────
    validation = validate_source(args.reference, ffprobe_path=ffprobe_path)
    validation.print_report()
    if not validation.ok:
        log.error("Source validation failed — aborting. Fix errors above and retry.")
        return
    if args.validate:
        return  # --validate flag: report only, no processing
    if cfg.crfs:
        log.info("Sweep     : CRF %s", cfg.crfs)
    else:
        log.info("Sweep     : Bitrates %s kbps", cfg.bitrates_kbps)
    log.info("Metrics   : VMAF=%s  PSNR=%s  SSIM=%s  AVQT=%s",
             cfg.enable_vmaf, cfg.enable_psnr, cfg.enable_ssim, cfg.enable_avqt)
    log.info("HW Accel  : %s  Decode=%s  Jobs=%d  HW-enc-jobs=%d",
             cfg.hw_accel, cfg.decode_accel, cfg.parallel_jobs, cfg.hw_encoder_jobs)
    log.info("FFmpeg    : %s", cfg.ffmpeg_path)

    # Shared DO config builder (used by both oracle and learned-controller modes)
    def _build_do_cfg() -> DynamicOptimizerConfig:
        return DynamicOptimizerConfig(
            scene_threshold=args.scene_threshold,
            min_chunk_duration=args.min_chunk_duration,
            vmaf_target=args.vmaf_target,
            optimize_mode=args.optimize_mode,
            detector=args.detector,
            no_concat=args.no_concat or args.training_sweep_only,
            encoder_context_duration=args.encoder_context,
            export_training_data=bool(args.export_training_data),
            training_sweep_only=bool(args.training_sweep_only),
            auto_quality=bool(args.auto_quality),
            tail_percentile=float(args.tail_percentile),
            tail_min_vmaf=float(args.tail_min_vmaf),
            plateau_slope=float(args.plateau_slope),
            crf_search=_effective_crf_search(args),
            crf_range=tuple(args.crf_range),
            training_anchor_step=int(args.training_anchor_step),
        )

    # ── Learned Controller mode (predict — no full CRF sweep) ─────────────────
    # python pipeline.py ref.mp4 --model-path model.json [--bit-budget-kbps 2000]
    if args.model_path:
        do_cfg = _build_do_cfg()
        log.info("── Learned Controller (predict mode) ──────────────────────────")
        log.info("Model         : %s", args.model_path)
        if args.bit_budget_kbps > 0:
            log.info("Budget        : %.0f kbps (TitleBudgetAllocator)", args.bit_budget_kbps)
        else:
            log.info("VMAF target   : %.1f (per-chunk CRF prediction)", do_cfg.vmaf_target)

        model = RDCurveModel.load(args.model_path)
        if do_cfg.auto_quality:
            gap_field = tail_gap_field(do_cfg.tail_percentile)
            if not model.has_tail_gap(do_cfg.tail_percentile):
                log.error(
                    "--auto-quality with --model-path requires '%s' tail-gap weights "
                    "in %s. Re-train the model from training data containing per-frame "
                    "percentile stats (vmaf_p1/vmaf_p5/vmaf_min).",
                    gap_field, args.model_path,
                )
                return
            log.info(
                "Auto quality  : %s >= %.1f  (predicted tail gap → effective target)",
                "P%g" % do_cfg.tail_percentile if do_cfg.tail_percentile else "min",
                do_cfg.tail_min_vmaf,
            )
        budget = args.bit_budget_kbps if args.bit_budget_kbps > 0 else None
        do_result = run_learned_controller(cfg, do_cfg, model, budget_kbps=budget)

        if not do_result.chunk_results:
            log.error("No chunk results produced. Check errors above.")
            return

        chunk_csv    = os.path.join(cfg.output_dir, "chunks_results.csv")
        accuracy_csv = os.path.join(cfg.output_dir, "prediction_accuracy.csv")
        export_chunk_csv(do_result.chunk_results, chunk_csv)
        export_prediction_accuracy_csv(do_result.chunk_results, accuracy_csv)
        agg_result = QualityResult(
            label="learned_controller",
            bitrate_kbps=do_result.aggregate_bitrate_kbps,
            vmaf=do_result.aggregate_vmaf,
            psnr=do_result.aggregate_psnr,
            output_path=do_result.final_video_path,
        )
        export_csv([agg_result], os.path.join(cfg.output_dir, "results.csv"))
        write_run_manifest(cfg, args, mode="learned_controller",
                           do_cfg=_build_do_cfg(),
                           chunk_results=do_result.chunk_results)
        log.info("=== Learned Controller complete. Outputs in %s ===", cfg.output_dir)
        if do_result.final_video_path:
            log.info("Final video     : %s", do_result.final_video_path)
        log.info("Per-chunk CSV   : %s", chunk_csv)
        log.info("Prediction acc. : %s", accuracy_csv)
        schedule_after_complete(args.after_complete)
        return

    # ── Dynamic Optimizer mode (oracle — full CRF sweep) ──────────────────────
    if args.dynamic_optimizer:
        do_cfg = _build_do_cfg()
        log.info("── Dynamic Optimizer ──────────────────────────────────────────")
        log.info("Detector      : %s  threshold=%.1f", do_cfg.detector, do_cfg.scene_threshold)
        log.info("Min chunk     : %.1fs  VMAF target=%.1f  Mode=%s",
                 do_cfg.min_chunk_duration, do_cfg.vmaf_target, do_cfg.optimize_mode)
        if do_cfg.auto_quality:
            log.info("Auto quality  : %s >= %.1f  plateau_slope=%.3f  search=%s  range=%s  anchor_step=%d",
                     "P%g" % do_cfg.tail_percentile if do_cfg.tail_percentile else "min",
                     do_cfg.tail_min_vmaf, do_cfg.plateau_slope,
                     do_cfg.crf_search, do_cfg.crf_range,
                     do_cfg.training_anchor_step)

        do_result = run_dynamic_optimizer(cfg, do_cfg)

        if not do_result.chunk_results:
            log.error("No chunk results produced. Check errors above.")
            return

        title = Path(cfg.reference).stem
        chunk_csv = os.path.join(cfg.output_dir, "chunks_results.csv")
        export_chunk_csv(do_result.chunk_results, chunk_csv)

        manifest = build_run_manifest(
            cfg, args, mode="dynamic_optimizer",
            do_cfg=do_cfg, chunk_results=do_result.chunk_results,
        )

        # Optionally export oracle training records (embed task config from manifest)
        if args.export_training_data:
            task_name = os.path.basename(os.path.normpath(cfg.output_dir))
            export_training_data(
                do_result.chunk_results, args.export_training_data,
                task=task_name,
                task_config=task_config_from_manifest(manifest),
            )

        # Build a synthetic aggregate QualityResult so existing CSV + plots still work
        agg_result = QualityResult(
            label="dynamic_optimized",
            bitrate_kbps=do_result.aggregate_bitrate_kbps,
            vmaf=do_result.aggregate_vmaf,
            psnr=do_result.aggregate_psnr,
            output_path=do_result.final_video_path,
        )
        export_csv([agg_result], os.path.join(cfg.output_dir, "results.csv"))

        save_run_manifest(cfg, manifest)

        log.info("=== Dynamic Optimizer complete. Outputs in %s ===", cfg.output_dir)
        if do_result.final_video_path:
            log.info("Final video  : %s", do_result.final_video_path)
        log.info("Per-chunk CSV: %s", chunk_csv)
        if args.export_training_data:
            log.info("Training data: %s", args.export_training_data)
        schedule_after_complete(args.after_complete)
        return

    # ── Standard pipeline mode ────────────────────────────────────────────────
    if cfg.parallel_jobs > 1:
        if args.jobs != 2:
            log.warning(
                "--jobs=%d has no effect in standard mode (single multi-lane sweep); "
                "use --dynamic-optimizer or --model-path for parallel chunk workers.",
                cfg.parallel_jobs,
            )
        cfg.parallel_jobs = 1
    results = run_pipeline(cfg)

    if not results:
        log.error("No results produced. Check errors above.")
        return

    title = Path(cfg.reference).stem

    # Export CSV
    csv_path = os.path.join(cfg.output_dir, "results.csv")
    export_csv(results, csv_path)

    # Write run manifest
    write_run_manifest(cfg, args, mode="standard")

    # Plot RD curves
    graphs_dir = os.path.join(cfg.output_dir, "graphs")
    plot_rd_curves(results, graphs_dir, title_prefix=title,
                   log_scale=not args.linear_scale)
    plot_temporal(results, graphs_dir, title_prefix=title)

    log.info("=== Done. Outputs in %s ===", cfg.output_dir)
    schedule_after_complete(args.after_complete)
