"""Standard full-title sweep pipeline and optimal-result selection."""

import logging
import os
from pathlib import Path
from typing import Optional

from ..models import DynamicOptimizerConfig, EvalConfig, QualityResult
from ..encoding.multilane import LaneSpec, encode_multilane, encode_multilane_with_vmaf
from ..encoding.options import warn_codec_mismatch
from ..ffmpeg.probe import probe_bitrate, probe_color_metadata
from ..metrics.avqt import run_avqt
from ..metrics.runner import auto_configure_metrics
from ..metrics.vmaf import parse_vmaf_log
from ..utils.fs import safe_remove
from .auto_quality import compute_frame_stats

log = logging.getLogger(__name__)


def _sweep_label(mode: str, value) -> str:
    return f"crf{value}" if mode == "crf" else f"{int(value)}kbps"


def run_pipeline(
    cfg: EvalConfig,
    logical_offset_frames: int = 0,
    logical_frame_count: Optional[int] = None,
) -> list[QualityResult]:
    """Run full encode + evaluate pipeline. Returns list of QualityResult.

    The sweep is encoded with encode_multilane() — one decode pass fans out to
    all variants.  When VMAF/PSNR/SSIM are requested, encode_multilane_with_vmaf()
    measures them in-loop on CUDA, or with parallel per-lane FFmpeg processes
    on CPU (libvmaf is single-threaded per filter instance).

    logical_offset_frames / logical_frame_count restrict metric measurement to
    the logical chunk window inside a stream-copy sweep reference clip (the
    encoded outputs may keep keyframe pre-roll frames).
    """
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Probe source color/HDR metadata once — propagated to all encodes via cfg.color_meta.
    if not cfg.color_meta:
        cfg.color_meta = probe_color_metadata(cfg)
    auto_configure_metrics(cfg)
    warn_codec_mismatch(cfg)

    sweep = [("crf", v) for v in cfg.crfs] if cfg.crfs else [("bitrate", v) for v in cfg.bitrates_kbps]
    if not sweep:
        return []
    ref_name = Path(cfg.reference).stem

    lanes: list[LaneSpec] = []
    lane_meta = []
    for mode, value in sweep:
        label = _sweep_label(mode, value)
        enc_path = os.path.join(cfg.output_dir, f"{ref_name}_{label}.mp4")
        vmaf_log = os.path.join(cfg.output_dir, f"{ref_name}_{label}_vmaf.json")
        lane = LaneSpec(
            crf=value if mode == "crf" else None,
            bitrate_kbps=value if mode == "bitrate" else None,
            output_path=enc_path,
            vmaf_log_path=vmaf_log,
        )
        lanes.append(lane)
        lane_meta.append((mode, value, label, enc_path, vmaf_log))

    wants_metrics = cfg.enable_vmaf or cfg.enable_psnr or cfg.enable_ssim
    if wants_metrics:
        outcomes = encode_multilane_with_vmaf(
            cfg, lanes,
            logical_offset_frames=logical_offset_frames,
            logical_frame_count=logical_frame_count,
        )
    else:
        enc_ok = encode_multilane(cfg, lanes)
        outcomes = {}
        for lane in lanes:
            ok = bool(enc_ok.get(lane.output_path))
            outcomes[lane.output_path] = {
                "encode_ok":    ok,
                "vmaf":         None,
                "psnr":         None,
                "ssim":         None,
                "bitrate_kbps": probe_bitrate(cfg, lane.output_path) if ok else 0.0,
            }

    results: list[QualityResult] = []
    for lane, (mode, value, label, enc_path, vmaf_log) in zip(lanes, lane_meta):
        outcome = outcomes.get(enc_path, {})
        ok = outcome.get("encode_ok", False)
        if not ok:
            log.warning("Skipping %s (encode failed)", label)
            continue

        enc_exists = os.path.exists(enc_path)
        result = QualityResult(
            label=label,
            bitrate_kbps=outcome.get("bitrate_kbps") or (
                probe_bitrate(cfg, enc_path) if enc_exists else 0.0
            ),
            target_bitrate_kbps=value if mode == "bitrate" else None,
            crf=value if mode == "crf" else None,
            file_size_bytes=os.path.getsize(enc_path) if enc_exists else 0,
            output_path=enc_path,
        )

        # Per-frame data for temporal plots comes from the VMAF JSON log.
        if wants_metrics:
            metrics = {}
            if cfg.enable_vmaf and os.path.exists(vmaf_log):
                try:
                    metrics = parse_vmaf_log(vmaf_log)
                except Exception as e:
                    log.warning("Could not parse VMAF log %s: %s", vmaf_log, e)
            if cfg.enable_vmaf:
                result.vmaf = (
                    metrics.get("vmaf") if metrics.get("vmaf") is not None
                    else outcome.get("vmaf")
                )
                result.vmaf_frames = metrics.get("vmaf_frames", [])
                if result.vmaf_frames:
                    stats = compute_frame_stats(result.vmaf_frames)
                    result.vmaf_p1 = stats["vmaf_p1"]
                    result.vmaf_p5 = stats["vmaf_p5"]
                    result.vmaf_min = stats["vmaf_min"]
            result.psnr = metrics.get("psnr") if metrics.get("psnr") is not None else outcome.get("psnr")
            result.ssim = metrics.get("ssim") if metrics.get("ssim") is not None else outcome.get("ssim")
            result.psnr_frames = metrics.get("psnr_frames") or outcome.get("psnr_frames", [])

        # AVQT
        if cfg.enable_avqt and enc_exists:
            avqt_csv = os.path.join(cfg.output_dir, f"{ref_name}_{label}_avqt.csv")
            avqt_data = run_avqt(cfg, enc_path, avqt_csv)
            result.avqt = avqt_data.get("avqt")
            result.avqt_frames = avqt_data.get("avqt_frames", [])

        log.info(
            "  %-12s  BR=%.0f kbps  VMAF=%s  PSNR=%s  AVQT=%s",
            label,
            result.bitrate_kbps,
            f"{result.vmaf:.2f}" if result.vmaf is not None else "N/A",
            f"{result.psnr:.2f}" if result.psnr is not None else "N/A",
            f"{result.avqt:.2f}" if result.avqt is not None else "N/A",
        )

        if not cfg.keep_encoded:
            safe_remove(enc_path)

        results.append(result)

    results.sort(key=lambda r: r.bitrate_kbps)
    return results


def select_optimal(
    sweep_results: list,
    do_cfg: DynamicOptimizerConfig,
) -> Optional[QualityResult]:
    """
    Select the lowest-bitrate encode that meets do_cfg.vmaf_target.
    Falls back to the highest-VMAF result available if none reach the target.
    Assumes sweep_results is already sorted ascending by bitrate (run_pipeline guarantees this).
    """
    if not sweep_results:
        return None
    with_vmaf = [r for r in sweep_results if r.vmaf is not None]
    if not with_vmaf:
        return sweep_results[0]
    meeting = [r for r in with_vmaf if r.vmaf >= do_cfg.vmaf_target]
    if meeting:
        return meeting[0]   # already sorted ascending; first = lowest bitrate
    log.warning("No encode meets VMAF target %.1f; using best available.", do_cfg.vmaf_target)
    return max(with_vmaf, key=lambda r: r.vmaf)
