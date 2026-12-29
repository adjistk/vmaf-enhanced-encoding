"""Encoder profiles and FFmpeg flag construction."""

import logging
from typing import Optional

from ..models import EvalConfig
from ..utils.logging import log_once

log = logging.getLogger(__name__)


# Maps (software_codec, hw_accel) → FFmpeg hardware encoder name
HW_CODEC_MAP = {
    ("libx264", "videotoolbox"): "h264_videotoolbox",
    ("libx265", "videotoolbox"): "hevc_videotoolbox",
    ("libx264", "nvenc"):        "h264_nvenc",
    ("libx265", "nvenc"):        "hevc_nvenc",
    ("libaom-av1", "nvenc"):     "av1_nvenc",
    ("libsvtav1", "nvenc"):      "av1_nvenc",
    ("libx264", "qsv"):          "h264_qsv",
    ("libx265", "qsv"):          "hevc_qsv",
    ("libx264", "amf"):          "h264_amf",
    ("libx265", "amf"):          "hevc_amf",
}

# Maps libx264/libx265 preset names → NVENC p-scale (p1=fastest … p7=slowest)
NVENC_PRESET_MAP = {
    "ultrafast": "p1", "superfast": "p1", "veryfast": "p2",
    "faster":    "p3", "fast":      "p4", "medium":   "p4",
    "slow":      "p5", "slower":    "p6", "veryslow": "p7",
}

# AMF's -preset is an integer enum in FFmpeg (0=speed, 1=balanced, 2=quality)
AMF_PRESET_MAP = {
    "ultrafast": "0", "superfast": "0", "veryfast": "0",
    "faster":    "0", "fast":      "0", "medium":   "1",
    "slow":      "2", "slower":    "2", "veryslow": "2",
}


# ──────────────────────────────────────────────────────────────────────────────
# Codec Profile Table
# ──────────────────────────────────────────────────────────────────────────────
#
# One entry per software encoder.  Fields:
#   hw_variants    — {hw_accel_name: ffmpeg_encoder_name}  (empty = no HW variant)
#   qt_tag         — container tag required for QuickTime/Finder; None = not needed
#   max_bit_depth  — highest bit depth the encoder supports for yuv420p* output
#   hdr_metadata   — True if the encoder can carry full HDR10 SEI (master display, MaxCLL)
#   source_codec   — canonical ffprobe codec_name string for this codec family (for mismatch warn)
#   extra_crf_flags — additional flags required when using CRF mode (e.g. VP9 needs -b:v 0)
#   preset_flag    — FFmpeg flag name for preset-equivalent (None = uses -preset)
#   preset_map     — {x264_preset_name: encoder_value}  (empty = pass preset name as-is)
#
CODEC_PROFILES = {
    "libx264": {
        "hw_variants": {
            "videotoolbox": "h264_videotoolbox",
            "nvenc":        "h264_nvenc",
            "qsv":          "h264_qsv",
            "amf":          "h264_amf",
        },
        "qt_tag":        None,
        "max_bit_depth": 10,
        "hdr_metadata":  False,
        "source_codec":  "h264",
        "extra_crf_flags": [],
        "preset_flag":   None,
        "preset_map":    {},
    },
    "libx265": {
        "hw_variants": {
            "videotoolbox": "hevc_videotoolbox",
            "nvenc":        "hevc_nvenc",
            "qsv":          "hevc_qsv",
            "amf":          "hevc_amf",
        },
        "qt_tag":        "hvc1",
        "max_bit_depth": 12,
        "hdr_metadata":  True,
        "source_codec":  "hevc",
        "extra_crf_flags": [],
        "preset_flag":   None,
        "preset_map":    {},
    },
    "libvpx-vp9": {
        "hw_variants":   {},
        "qt_tag":        None,
        "max_bit_depth": 10,
        "hdr_metadata":  False,
        "source_codec":  "vp9",
        "extra_crf_flags": ["-b:v", "0"],   # VP9 CRF requires constrained-quality mode
        "preset_flag":   "cpu-used",
        "preset_map": {
            "ultrafast": "8", "superfast": "8", "veryfast": "7", "faster": "6",
            "fast": "5", "medium": "4", "slow": "3", "slower": "2", "veryslow": "1",
        },
    },
    "libaom-av1": {
        "hw_variants": {
            "nvenc":        "av1_nvenc",
        },
        "qt_tag":        "av01",
        "max_bit_depth": 10,
        "hdr_metadata":  True,
        "source_codec":  "av1",
        "extra_crf_flags": [],
        "preset_flag":   "cpu-used",
        "preset_map": {
            "ultrafast": "8", "superfast": "7", "veryfast": "6", "faster": "5",
            "fast": "4", "medium": "3", "slow": "2", "slower": "1", "veryslow": "0",
        },
    },
    "libsvtav1": {
        "hw_variants": {
            "nvenc":        "av1_nvenc",
        },
        "qt_tag":        "av01",
        "max_bit_depth": 10,
        "hdr_metadata":  True,
        "source_codec":  "av1",
        "extra_crf_flags": [],
        "preset_flag":   "preset",
        "preset_map": {
            "ultrafast": "13", "superfast": "12", "veryfast": "10", "faster": "9",
            "fast": "8", "medium": "6", "slow": "5", "slower": "4", "veryslow": "3",
        },
    },
}


# Source codecs that have a CUDA / cuvid hardware decoder.  Anything else
# (ProRes, DNxHD, FFV1, ...) is decoded in software: nvenc accepts software
# frames, whereas `-hwaccel cuda` on such a source aborts the whole FFmpeg
# process ("Conversion failed!").
_HWACCEL_CUDA_SOURCE_CODECS = {
    "h264", "hevc", "av1", "vp9", "vp8", "vc1",
    "mpeg1video", "mpeg2video", "mpeg4", "mjpeg",
}


def validate_hw_accel_support(sw_codec: str, hw: str) -> None:
    """Raise ValueError if hw backend has no hardware encoder for sw_codec."""
    if not hw or hw == "none":
        return
    if sw_codec not in CODEC_PROFILES:
        raise ValueError(f"Unknown codec '{sw_codec}'")
    variants = CODEC_PROFILES[sw_codec].get("hw_variants", {})
    if hw not in variants:
        supported = ", ".join(sorted(variants)) or "none"
        raise ValueError(
            f"--hw-accel {hw} is not supported for codec {sw_codec} "
            f"(supported hardware backends for {sw_codec}: {supported}; "
            f"or use --hw-accel none)."
        )


def resolve_encoder(sw_codec: str, hw: str) -> str:
    """Return the actual FFmpeg encoder name for a (software codec, hw backend) pair."""
    if hw == "none" or not hw:
        return sw_codec
    validate_hw_accel_support(sw_codec, hw)
    return CODEC_PROFILES[sw_codec]["hw_variants"][hw]


def quality_flags(
    sw_codec: str, hw: str, crf: Optional[int], bitrate_kbps: Optional[float]
) -> list:
    """Build the quality/rate flags for the chosen encoder."""
    if crf is not None:
        if hw == "videotoolbox":
            qv = max(1, min(100, int((51 - crf) * 100 / 51)))
            return ["-q:v", str(qv)]
        if hw == "nvenc":
            return ["-cq", str(crf)]
        if hw == "qsv":
            return ["-global_quality", str(crf)]
        if hw == "amf":
            q = max(0, min(51, int(crf)))
            return ["-rc", "cqp", "-qp_i", str(q), "-qp_p", str(q), "-qp_b", str(q)]
        flags = ["-crf", str(crf)]
        flags += CODEC_PROFILES.get(sw_codec, {}).get("extra_crf_flags", [])
        return flags
    if bitrate_kbps is not None:
        return ["-b:v", f"{bitrate_kbps}k"]
    raise ValueError("Must specify either crf or bitrate_kbps")


def preset_flags(sw_codec: str, hw: str, preset: str) -> list:
    """Build preset/speed flags, translating x264 preset names where needed."""
    if hw == "videotoolbox":
        return []   # VideoToolbox has no preset knob
    if hw == "nvenc":
        return ["-preset", NVENC_PRESET_MAP.get(preset, "p4")]
    if hw == "amf":
        return ["-preset", AMF_PRESET_MAP.get(preset, "1")]
    profile = CODEC_PROFILES.get(sw_codec, {})
    flag_name = profile.get("preset_flag")
    if flag_name is None:
        # Standard encoders (-preset)
        return ["-preset", preset]
    pmap = profile.get("preset_map", {})
    return [f"-{flag_name}", pmap.get(preset, pmap.get("medium", preset))]


def hwaccel_flags(hw: str, source_codec: str = "", decode_accel: str = "auto") -> list:
    """Build input-side hardware acceleration flags.

    decode_accel="cpu" forces software decoding independently of the encoder
    backend (useful when the GPU is already saturated by hardware encoding and
    CUDA VMAF); "auto" follows the encoder backend as before.
    """
    if (decode_accel or "auto").lower() == "cpu":
        return []
    codec = (source_codec or "").lower()
    if hw == "videotoolbox":
        return ["-hwaccel", "videotoolbox"]
    if hw == "nvenc":
        if codec not in _HWACCEL_CUDA_SOURCE_CODECS:
            if log_once(("hwaccel_skip", hw, codec)):
                log.info(
                    "NVENC hardware decode skipped for source codec '%s' "
                    "(no CUDA decoder); using software decode + nvenc encode.",
                    codec or "unknown",
                )
            return []
        # Decode on GPU but let FFmpeg download frames back to system memory:
        # -hwaccel_output_format cuda keeps frames on the GPU, which breaks
        # software filter_complex graphs (split/scale/format/zscale) and the
        # loopback VMAF graph.  nvenc accepts software frames and uploads
        # internally.
        return ["-hwaccel", "cuda"]
    if hw == "qsv":
        # Same as nvenc: decode via QSV but download frames to system memory
        # so software filter_complex graphs and loopback VMAF work; qsv
        # encoders accept software frames and upload internally.
        return ["-hwaccel", "qsv"]
    return []


def container_tag_flags(sw_codec: str, encoder: str) -> list:
    """Return [-tag:v, TAG] if the encoder needs a container tag for QuickTime compat."""
    qt_tag = CODEC_PROFILES.get(sw_codec, {}).get("qt_tag")
    if qt_tag:
        return ["-tag:v", qt_tag]
    return []


def warn_codec_mismatch(cfg: EvalConfig) -> None:
    """Warn when the chosen output codec family doesn't match the source codec family."""
    src = (cfg.color_meta or {}).get("source_codec", "")
    if not src:
        return
    profile = CODEC_PROFILES.get(cfg.codec, {})
    expected_src = profile.get("source_codec", "")
    if expected_src and src != expected_src:
        log.warning(
            "Codec mismatch: source is %s but encoding with %s (%s family). "
            "This is intentional if you are cross-codec comparing, but HDR metadata "
            "and lossless passthrough are only guaranteed within the same codec family.",
            src, cfg.codec, expected_src,
        )


def build_color_flags(color_meta: dict, codec: str, preserve_hdr: bool) -> list:
    """
    Build FFmpeg output flags to carry color-space and HDR10 metadata through an encode.

    Color primaries / transfer / colorspace — passed via standard AVOption flags for all
    codecs, so the container and codec signal the correct color interpretation to players.

    Mastering display + MaxCLL/MaxFALL — only libx265 supports full HDR10 metadata
    embedding via x265-params.  For H.264 the VUI carries color flags but has no
    mastering display SEI; those fields will be silently absent from H.264 output.

    10-bit H.264 warning: macOS VideoToolbox (and therefore Finder/QuickTime) cannot
    hardware-decode H.264 High 10 profile.  The caller should switch to libx265 or
    hevc_videotoolbox for HDR10 source material.
    """
    if not preserve_hdr or not color_meta:
        return []

    flags = []

    if color_meta.get("color_primaries"):
        flags += ["-color_primaries", color_meta["color_primaries"]]
    if color_meta.get("color_trc"):
        flags += ["-color_trc", color_meta["color_trc"]]
    if color_meta.get("colorspace"):
        flags += ["-colorspace", color_meta["colorspace"]]

    # x265-params for full HDR10 SEI (mastering display + content light level)
    if codec == "libx265" and color_meta.get("has_hdr_meta"):
        x265 = ["hdr-opt=1", "repeat-headers=1"]
        if color_meta.get("color_primaries"):
            x265.append(f"colorprim={color_meta['color_primaries']}")
        if color_meta.get("color_trc"):
            x265.append(f"transfer={color_meta['color_trc']}")
        if color_meta.get("colorspace"):
            x265.append(f"colormatrix={color_meta['colorspace']}")
        if color_meta.get("mastering_display"):
            x265.append(f"master-display={color_meta['mastering_display']}")
        if color_meta.get("content_light_level"):
            x265.append(f"max-cll={color_meta['content_light_level']}")
        flags += ["-x265-params", ":".join(x265)]

    return flags


def resolve_pix_fmt(color_meta: dict, codec: str, force_pix_fmt: str = "") -> list:
    """
    Choose the output pixel format for an encode.

    - force_pix_fmt overrides everything (e.g. "yuv420p" to downgrade HDR to SDR preview).
    - 10-bit source + H.264 → keeps 10-bit (correct) but logs a warning about macOS
      preview incompatibility.  Recommend switching to libx265 or hevc_videotoolbox.
    - 10-bit source + HEVC / other → yuv420p10le.
    - 8-bit or unknown source → yuv420p.
    """
    if force_pix_fmt:
        return ["-pix_fmt", force_pix_fmt]

    bit_depth = (color_meta or {}).get("bit_depth", 8)

    if bit_depth >= 10:
        hw_h264 = ("h264_videotoolbox", "h264_nvenc", "h264_qsv", "h264_amf")
        if codec in hw_h264:
            log.warning(
                "Source is %d-bit but hardware H.264 encoder %s does not reliably "
                "support 10-bit output; forcing 8-bit yuv420p. Use --codec libx265 "
                "or an HEVC hardware backend to preserve HDR.",
                bit_depth, codec,
            )
            return ["-pix_fmt", "yuv420p"]
        if codec == "libx264":
            log.warning(
                "Source is %d-bit but codec is libx264 (H.264 High 10 profile). "
                "macOS QuickTime/Finder CANNOT preview H.264 High 10 — VideoToolbox only "
                "decodes H.264 up to the High (8-bit) profile. "
                "Switch to --codec libx265 (or hevc_videotoolbox) to preserve HDR and get "
                "Finder preview, or use --pix-fmt yuv420p to downgrade to 8-bit SDR.",
                bit_depth,
            )
        return ["-pix_fmt", "yuv420p10le"]

    return ["-pix_fmt", "yuv420p"]
