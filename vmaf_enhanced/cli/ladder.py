"""`ladder` subcommand: content-adaptive ABR ladder generation."""

import argparse
import logging
import os
import sys

from ..encoding.options import validate_hw_accel_support
from ..ffmpeg.binaries import resolve_ffmpeg_path, resolve_ffprobe_path
from ..ffmpeg.resources import default_hw_encoder_jobs
from ..ladder.generator import LadderGenerator
from ..ladder.manifests import print_ladder_report
from ..ladder.models import DEFAULT_RESOLUTIONS, DEFAULT_VMAF_TARGETS
from ..ladder.packaging import encode_ladder_renditions
from ..ladder.surface import HAS_NUMPY
from ..optimizer.model import RDCurveModel
from ..utils.power import AFTER_COMPLETE_CHOICES, schedule_after_complete

log = logging.getLogger(__name__)


def build_parser(prog=None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Generate a content-adaptive ABR bitrate ladder using a trained RDCurveModel.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("source", help="Path to source video (high-quality master)")
    p.add_argument("--model",       required=True, help="Path to trained RDCurveModel JSON (from pipeline --train-model)")
    p.add_argument("-o", "--output-dir", default="./ladder_output", help="Output directory")

    # Ladder configuration
    p.add_argument("--resolutions",   nargs="+", type=int, default=DEFAULT_RESOLUTIONS,
                   metavar="H", help="Rendition heights to include in surface scan e.g. 360 540 720 1080")
    p.add_argument("--vmaf-targets",  nargs="+", type=float, default=DEFAULT_VMAF_TARGETS,
                   metavar="V", help="VMAF quality levels for ladder rungs")

    # Encoding
    p.add_argument("--codec",   default="libx264", help="Encoding codec")
    p.add_argument("--preset",  default="medium",  help="Encoder preset")
    p.add_argument("--encode",  action="store_true",
                   help="Encode all renditions after ladder generation (slow)")
    p.add_argument("--copy-audio", action=argparse.BooleanOptionalAction, default=True,
                   help="Copy the source audio track into each encoded rendition "
                        "(stream copy, video is not re-encoded). Enabled by default; "
                        "use --no-copy-audio for video-only output.")

    # Scene detection
    p.add_argument("--detector",         default="pyscenedetect",
                   choices=["pyscenedetect", "ffmpeg"])
    p.add_argument("--scene-threshold",  type=float, default=27.0)
    p.add_argument("--min-chunk-duration", type=float, default=2.0, metavar="S")

    # Tool paths
    p.add_argument("--ffmpeg",  default="",  dest="ffmpeg_path",
                   help="Path to ffmpeg binary (default: AVENC_FFMPEG env var, else 'ffmpeg')")
    p.add_argument("--ffprobe", default="", dest="ffprobe_path",
                   help="Path to ffprobe binary (default: AVENC_FFPROBE env var, else sibling of ffmpeg)")
    p.add_argument("--vmaf-accel", default="auto", choices=["auto", "cuda", "cpu"],
                   help="VMAF feature extraction backend: auto (CUDA if FFmpeg has libvmaf_cuda), cuda, or cpu "
                        "(HDR normalisation uses CPU-only zscale and forces CPU)")
    p.add_argument("--jobs", type=int, default=1, metavar="N",
                   help="Parallel chunk workers for feature extraction and --encode (default 1)")
    p.add_argument("--hw-accel", default="none",
                   choices=["none", "videotoolbox", "nvenc", "qsv", "amf"],
                   help="Hardware encoder backend for --encode (default none)")
    p.add_argument("--decode-accel", default="auto", choices=["auto", "cpu"],
                   help="Video decode backend for --encode, independent of --hw-accel: "
                        "auto follows the encoder backend's hardware decoder; "
                        "cpu forces software decode.")
    p.add_argument("--hw-encoder-jobs", type=int, default=None, metavar="N",
                   help="Max concurrent hardware-encoder FFmpeg processes for --encode "
                        "(default 1; VideoToolbox can experiment with 2)")
    p.add_argument("--vmaf-cuda-jobs", type=int, default=1, metavar="N",
                   help="Max concurrent libvmaf_cuda measurement processes (default 1)")
    p.add_argument("--after-complete", default="none", choices=list(AFTER_COMPLETE_CHOICES),
                   help="Action to perform 60 seconds after the task finishes successfully: "
                        "none, shutdown, or sleep.")

    return p


def main(argv=None):
    if not HAS_NUMPY:
        log.error("numpy is required: pip install numpy")
        sys.exit(1)

    args = build_parser(prog="python -m vmaf_enhanced ladder").parse_args(argv)
    if args.hw_encoder_jobs is None:
        args.hw_encoder_jobs = default_hw_encoder_jobs(args.hw_accel)
    else:
        args.hw_encoder_jobs = max(1, int(args.hw_encoder_jobs))
    args.ffmpeg_path  = resolve_ffmpeg_path(args.ffmpeg_path)
    args.ffprobe_path = resolve_ffprobe_path(args.ffprobe_path, args.ffmpeg_path)

    # Load model
    if not os.path.exists(args.model):
        log.error("Model file not found: %s", args.model)
        sys.exit(1)

    model = RDCurveModel.load(args.model)
    if not model._weights:
        log.error("Model has no trained weights. Run "
                  "'python -m vmaf_enhanced pipeline --train-model' first.")
        sys.exit(1)

    try:
        validate_hw_accel_support(args.codec, args.hw_accel)
    except ValueError as exc:
        log.error("%s", exc)
        sys.exit(2)

    # Generate ladder
    generator = LadderGenerator(model=model)
    result = generator.generate(
        source_path      = args.source,
        output_dir       = args.output_dir,
        resolutions      = args.resolutions,
        vmaf_targets     = args.vmaf_targets,
        codec            = args.codec,
        preset           = args.preset,
        ffmpeg_path      = args.ffmpeg_path,
        ffprobe_path     = args.ffprobe_path,
        scene_threshold  = args.scene_threshold,
        detector         = args.detector,
        min_chunk_s      = args.min_chunk_duration,
        vmaf_accel       = args.vmaf_accel,
        parallel_jobs    = args.jobs,
    )

    print_ladder_report(result)

    if args.encode:
        log.info("--encode flag set — encoding all renditions with multi-lane parallel encoder...")
        encode_ladder_renditions(result, args.output_dir, args)
    schedule_after_complete(args.after_complete)
