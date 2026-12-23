"""Parsers for standalone PSNR/SSIM stats files."""

import math
import re


def parse_psnr_stats(path: str) -> list:
    """Parse FFmpeg psnr filter stats_file → per-frame psnr_y list."""
    frames = []
    try:
        with open(path) as f:
            for line in f:
                m = re.search(r"\bpsnr_y:([^\s]+)", line)
                if not m:
                    continue
                try:
                    val = float(m.group(1))
                except ValueError:
                    continue
                if not math.isfinite(val):
                    val = 60.0  # match libvmaf's psnr_y ceiling
                frames.append(val)
    except OSError:
        pass
    return frames


def parse_ssim_stats(path: str) -> list:
    """Parse FFmpeg ssim filter stats_file → per-frame luma SSIM list."""
    frames = []
    try:
        with open(path) as f:
            for line in f:
                m = re.search(r"\bY:([0-9eE+\-.]+)", line)
                if not m:
                    m = re.search(r"\bAll:([0-9eE+\-.]+)", line)
                if m:
                    try:
                        frames.append(float(m.group(1)))
                    except ValueError:
                        pass
    except OSError:
        pass
    return frames


def merge_stats_metrics(out: dict, psnr_stats: str, ssim_stats: str) -> dict:
    """Merge separate CPU PSNR/SSIM stats into a parse_vmaf_log() result dict."""
    if psnr_stats:
        frames = parse_psnr_stats(psnr_stats)
        if frames:
            out["psnr_frames"] = frames
            out["psnr"] = sum(frames) / len(frames)
    if ssim_stats:
        frames = parse_ssim_stats(ssim_stats)
        if frames:
            out["ssim_frames"] = frames
            out["ssim"] = sum(frames) / len(frames)
    return out
