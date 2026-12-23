"""Pre-flight validation of source media files."""

import json
import logging
import os
import subprocess
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


# Codecs that indicate a high-quality master (pass without bitrate warning)
_MASTER_CODECS = {
    "prores", "dnxhd", "dnxhr", "v210", "v410",   # professional video
    "ffv1", "huffyuv", "utvideo",                   # lossless
    "mjpeg",                                         # motion JPEG (common in cameras)
    "cineform", "cfhd",                             # GoPro CineForm
}

# Codecs that are delivery formats — warn unless bitrate is very high
_DELIVERY_CODECS = {"h264", "hevc", "vp9", "av1", "mpeg4", "mpeg2video"}

# Minimum bitrate threshold below which an H.264/H.265 source is likely a
# delivery encode rather than a usable master (kbps)
_MIN_MASTER_BITRATE_KBPS = 30_000   # 30 Mbps


@dataclass
class ValidationResult:
    """Result of a source file pre-validation check."""
    path: str
    ok: bool                          # True = safe to process
    errors: list = field(default_factory=list)    # blocking issues
    warnings: list = field(default_factory=list)  # non-blocking concerns
    info: dict = field(default_factory=dict)      # metadata summary

    def print_report(self) -> None:
        """Print a human-readable validation report to the log."""
        status = "PASS" if self.ok else "FAIL"
        log.info("=== Source Validation: %s ===", status)
        log.info("  File     : %s", self.path)
        for k, v in self.info.items():
            log.info("  %-10s: %s", k, v)
        if self.errors:
            log.error("  ERRORS (blocking):")
            for e in self.errors:
                log.error("    ✗  %s", e)
        if self.warnings:
            log.warning("  WARNINGS (non-blocking):")
            for w in self.warnings:
                log.warning("    ⚠  %s", w)
        if self.ok and not self.warnings:
            log.info("  All checks passed — source looks good.")
        log.info("=" * 50)


def validate_source(path: str, ffprobe_path: str = "ffprobe") -> ValidationResult:
    """
    Pre-flight validation of a source video file before running the oracle.

    Checks:
      - File exists and is readable
      - Contains a valid video stream
      - Duration is sufficient for meaningful chunking (>= 60s)
      - Resolution is adequate for VMAF scoring (>= 720p)
      - Frame rate is in a reasonable range
      - Codec and bitrate suggest a high-quality master, not a delivery encode
      - HDR metadata is present and will trigger normalisation correctly
      - Pixel format is compatible with target encoding

    Returns a ValidationResult with ok=True if safe to process.
    Errors are blocking; warnings are informational.
    """
    result = ValidationResult(path=path, ok=True)

    # ── 1. File accessibility ─────────────────────────────────────────────────
    if not os.path.exists(path):
        result.errors.append(f"File not found: {path}")
        result.ok = False
        return result

    if not os.access(path, os.R_OK):
        result.errors.append(f"File is not readable (permission denied): {path}")
        result.ok = False
        return result

    file_size_gb = os.path.getsize(path) / 1_000_000_000
    result.info["file_size"] = f"{file_size_gb:.2f} GB"

    # ── 2. FFprobe — stream-level metadata ────────────────────────────────────
    r = subprocess.run(
        [ffprobe_path, "-v", "quiet",
         "-print_format", "json",
         "-show_streams", "-show_format",
         path],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        result.errors.append(
            f"ffprobe failed — file may be corrupt or in an unsupported format. "
            f"stderr: {r.stderr.strip()[:200]}"
        )
        result.ok = False
        return result

    try:
        probe = json.loads(r.stdout)
    except json.JSONDecodeError:
        result.errors.append("ffprobe output could not be parsed — file may be corrupt.")
        result.ok = False
        return result

    # ── 3. Video stream presence ──────────────────────────────────────────────
    video_streams = [s for s in probe.get("streams", [])
                     if s.get("codec_type") == "video"]
    if not video_streams:
        result.errors.append("No video stream found in file.")
        result.ok = False
        return result

    vs = video_streams[0]
    codec = vs.get("codec_name", "unknown").lower()
    width  = int(vs.get("width",  0))
    height = int(vs.get("height", 0))
    pix_fmt = vs.get("pix_fmt", "unknown")
    color_trc = vs.get("color_transfer", "") or ""
    color_primaries = vs.get("color_primaries", "") or ""

    # Frame rate
    rfr = vs.get("r_frame_rate") or vs.get("avg_frame_rate") or "0/1"
    try:
        fn, fd = rfr.split("/")
        fps = int(fn) / int(fd) if int(fd) else 0.0
    except (ValueError, ZeroDivisionError):
        fps = 0.0

    # Duration — prefer format-level, fall back to stream-level
    fmt = probe.get("format", {})
    try:
        duration = float(fmt.get("duration") or vs.get("duration") or 0)
    except (ValueError, TypeError):
        duration = 0.0

    # Bitrate — prefer stream-level, fall back to format-level
    try:
        bitrate_kbps = float(vs.get("bit_rate") or fmt.get("bit_rate") or 0) / 1000.0
    except (ValueError, TypeError):
        bitrate_kbps = 0.0

    # If stream bitrate missing, estimate from file size / duration
    if bitrate_kbps == 0 and duration > 0:
        bitrate_kbps = (os.path.getsize(path) * 8) / (duration * 1000.0)

    result.info["codec"]      = codec
    result.info["resolution"] = f"{width}x{height}"
    result.info["fps"]        = f"{fps:.3g}"
    result.info["duration"]   = f"{duration:.1f}s ({duration/60:.1f} min)"
    result.info["bitrate"]    = f"{bitrate_kbps:.0f} kbps ({bitrate_kbps/1000:.1f} Mbps)"
    result.info["pix_fmt"]    = pix_fmt
    result.info["color_trc"]  = color_trc or "unset"
    result.info["color_primaries"] = color_primaries or "unset"

    # ── 4. Duration check ─────────────────────────────────────────────────────
    if duration == 0:
        result.errors.append(
            "Could not determine video duration. File may be incomplete or corrupt."
        )
        result.ok = False
    elif duration < 60:
        result.warnings.append(
            f"Duration is only {duration:.0f}s. Clips shorter than 60s produce very "
            f"few chunks and limited training value. Consider using a longer clip."
        )

    # ── 5. Resolution check ───────────────────────────────────────────────────
    if width == 0 or height == 0:
        result.errors.append("Could not determine video resolution.")
        result.ok = False
    elif height < 720:
        result.warnings.append(
            f"Resolution {width}x{height} is below 720p. VMAF scores are less "
            f"reliable at low resolutions and the 4K model will not be selected."
        )

    # ── 6. Frame rate check ───────────────────────────────────────────────────
    if fps == 0:
        result.errors.append("Could not determine frame rate.")
        result.ok = False
    elif fps < 10:
        result.warnings.append(
            f"Frame rate is unusually low ({fps:.2g} fps). "
            f"Scene detection and VMAF may behave unexpectedly."
        )
    elif fps > 120:
        result.warnings.append(
            f"Frame rate is very high ({fps:.2g} fps). "
            f"Processing will be slow and chunk counts will be large."
        )

    # ── 7. Codec / master quality check ──────────────────────────────────────
    if codec in _MASTER_CODECS:
        result.info["source_type"] = "master (professional codec)"
    elif codec in _DELIVERY_CODECS:
        if bitrate_kbps >= _MIN_MASTER_BITRATE_KBPS:
            result.info["source_type"] = f"delivery codec ({codec}) at high bitrate — probably OK"
            result.warnings.append(
                f"Codec is {codec.upper()} (a delivery format), but bitrate is "
                f"{bitrate_kbps/1000:.1f} Mbps which suggests a high-quality intermediate. "
                f"Verify this is not a re-encode of a lossy source."
            )
        else:
            result.info["source_type"] = f"delivery encode ({codec} at {bitrate_kbps/1000:.1f} Mbps)"
            result.warnings.append(
                f"Source appears to be a delivery encode: codec={codec.upper()}, "
                f"bitrate={bitrate_kbps/1000:.1f} Mbps (below {_MIN_MASTER_BITRATE_KBPS//1000} Mbps "
                f"threshold). VMAF scores will measure re-encode quality, not master→delivery "
                f"quality. Training data from this source will have limited generalization value. "
                f"Use a ProRes, DNxHD, or lossless master if available."
            )
    else:
        result.info["source_type"] = f"unknown codec: {codec}"
        result.warnings.append(
            f"Unrecognized codec '{codec}'. Verify this is a high-quality source."
        )

    # ── 8. HDR check ─────────────────────────────────────────────────────────
    is_hdr = color_trc.lower() in {"smpte2084", "arib-std-b67", "smpte428"}
    bit_depth = 8
    pf = pix_fmt or ""
    if "12" in pf:
        bit_depth = 12
    elif "10" in pf:
        bit_depth = 10

    if is_hdr:
        result.info["hdr"] = f"YES — trc={color_trc}  (HDR normalisation will auto-enable)"
    elif bit_depth >= 10 and color_primaries.lower() in {"bt2020", "bt2020nc", "bt2020c"}:
        result.warnings.append(
            f"Source is {bit_depth}-bit with bt2020 primaries but trc='{color_trc}' "
            f"is not a recognised HDR transfer function. HDR normalisation will NOT "
            f"auto-enable. If this is HDR content, pass --hdr-vmaf-normalise explicitly."
        )
        result.info["hdr"] = f"UNCERTAIN — 10-bit bt2020 but trc={color_trc or 'unset'}"
    else:
        result.info["hdr"] = "no"

    # ── 9. Pixel format compatibility ─────────────────────────────────────────
    if pix_fmt and "yuv" not in pix_fmt and "rgb" not in pix_fmt:
        result.warnings.append(
            f"Unusual pixel format '{pix_fmt}'. FFmpeg may need to convert before "
            f"encoding. Verify output looks correct."
        )

    return result
