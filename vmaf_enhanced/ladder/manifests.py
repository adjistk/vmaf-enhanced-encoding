"""Ladder JSON, HLS/DASH manifest writers and terminal report."""

import json
import logging
import os

from .models import LadderResult

log = logging.getLogger(__name__)


def video_range_label(color_meta: dict) -> str:
    """Map source transfer characteristic to an HLS VIDEO-RANGE value."""
    trc = (color_meta or {}).get("color_trc") or ""
    if trc == "smpte2084":
        return "PQ"
    if trc == "arib-std-b67":
        return "HLG"
    return "SDR"


def codec_string(codec: str, height: int) -> str:
    """Return an RFC 6381 / HLS codec string for the configured encoder."""
    codec = (codec or "").lower()
    if codec in ("libx264", "h264_videotoolbox", "h264_nvenc", "h264_qsv", "h264_amf") \
            or "264" in codec:
        if height >= 2160:
            return "avc1.640033"   # High@L5.1
        if height > 720:
            return "avc1.640028"   # High@L4.0
        return "avc1.64001f"       # High@L3.1
    if codec in ("libx265", "hevc_videotoolbox", "hevc_nvenc", "hevc_qsv", "hevc_amf") \
            or "265" in codec or "hevc" in codec:
        if height >= 2160:
            level = 153             # 5.1
        elif height > 720:
            level = 120             # 4.0
        else:
            level = 93              # 3.1
        return f"hvc1.1.6.L{level}.90"
    if "av1" in codec:
        return "av01.0.08M.08"
    if "vp9" in codec:
        return "vp09.00.31.08"
    return "avc1.640028"


def audio_codec_string(codec_name: str, profile: str = "") -> str:
    """Return an RFC 6381 / HLS codec string for an audio stream.

    Used in the HLS master playlist CODECS attribute (and DASH manifests) so
    players know which audio decoder to use.  Returns "" when the codec is
    unknown so callers can fall back to not advertising an audio codec.
    """
    c = (codec_name or "").lower()
    p = (profile or "").lower()
    if c == "aac":
        if "hev2" in p or "he-aacv2" in p:
            return "mp4a.40.29"
        if "hev1" in p or "he-aac" in p:
            return "mp4a.40.5"
        return "mp4a.40.2"      # AAC-LC
    if c == "ac3":
        return "ac-3"
    if c == "eac3":
        return "ec-3"
    if c == "mp3":
        return "mp4a.40.34"
    if c == "opus":
        return "opus"
    if c == "flac":
        return "flac"
    if c == "alac":
        return "alac"
    if c == "vorbis":
        return "vorbis"
    return ""


def write_ladder_json(result: LadderResult, output_dir: str) -> str:
    path = os.path.join(output_dir, "ladder.json")
    with open(path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    log.info("Ladder definition → %s", path)
    return path


def write_hls_manifest(result: LadderResult, output_dir: str) -> str:
    """
    Write a master HLS playlist (master.m3u8) referencing one media playlist
    per rung.

    Before encoding, media playlists are placeholders.  Running --encode
    replaces them with real fMP4 segment playlists and rewrites this master
    playlist with actual measured bitrates.  Encoded masters advertise an
    audio codec when a source audio track was copied into the renditions.

    HLS spec references:
      - EXT-X-STREAM-INF: BANDWIDTH, AVERAGE-BANDWIDTH, RESOLUTION, CODECS
      - BANDWIDTH = peak bitrate (we use predicted + 15% headroom)
      - AVERAGE-BANDWIDTH = mean predicted bitrate
    """
    lines = ["#EXTM3U", "#EXT-X-VERSION:6", ""]

    for rung in result.rungs:
        avg_bw   = int(rung.predicted_bitrate_kbps * 1000)
        peak_bw  = int(avg_bw * 1.15)   # 15% headroom for VBR peaks

        # Video-only output: do not advertise an audio codec that is not encoded.
        codecs = codec_string(result.encoding_codec, rung.resolution_height)

        lines.append(
            f'#EXT-X-STREAM-INF:BANDWIDTH={peak_bw},'
            f'AVERAGE-BANDWIDTH={avg_bw},'
            f'RESOLUTION={rung.resolution_str},'
            f'CODECS="{codecs}",'
            f'FRAME-RATE={result.source_fps:.3f},'
            f'VIDEO-RANGE={result.video_range}'
        )
        lines.append(f"{rung.label}/media.m3u8")
        lines.append("")

        # Write stub media playlist
        media_dir  = os.path.join(output_dir, rung.label)
        os.makedirs(media_dir, exist_ok=True)
        media_path = os.path.join(media_dir, "media.m3u8")
        with open(media_path, "w") as f:
            f.write("#EXTM3U\n")
            f.write("#EXT-X-VERSION:6\n")
            f.write("#EXT-X-TARGETDURATION:6\n")
            f.write(f"# Rendition: {rung.label}\n")
            f.write(f"# Predicted VMAF: {rung.predicted_vmaf:.2f}\n")
            f.write(f"# Predicted bitrate: {rung.predicted_bitrate_kbps:.0f} kbps\n")
            f.write("# Segments will be populated after encoding run\n")
            f.write("#EXT-X-ENDLIST\n")

    master_path = os.path.join(output_dir, "master.m3u8")
    with open(master_path, "w") as f:
        f.write("\n".join(lines))
    log.info("HLS master manifest → %s", master_path)
    return master_path


def write_dash_manifest(result: LadderResult, output_dir: str) -> str:
    """
    Write a DASH MPD (manifest.mpd) referencing one AdaptationSet with one
    Representation per rung.

    Produces a stub MPD before encoding; running --encode replaces it with a
    real playable MPD and fMP4 segments generated by FFmpeg's DASH muxer.
    Structure follows ISO/IEC 23009-1 (MPEG-DASH) with CMAF segments.
    """
    fps_frac  = f"{result.source_fps:.3f}"
    duration  = result.duration_s
    dur_str   = f"PT{int(duration // 3600)}H{int((duration % 3600) // 60)}M{duration % 60:.3f}S"
    seg_duration_ms = 6000   # 6 s nominal segments, timescale fixed at 1000

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<MPD xmlns="urn:mpeg:dash:schema:mpd:2011"',
        f'     profiles="urn:mpeg:dash:profile:isoff-live:2011"',
        f'     type="static"',
        f'     mediaPresentationDuration="{dur_str}"',
        f'     minBufferTime="PT2S">',
        f'  <Period id="1" duration="{dur_str}">',
        f'    <AdaptationSet mimeType="video/mp4"',
        f'                   frameRate="{fps_frac}" segmentAlignment="true"',
        f'                   bitstreamSwitching="true">',
    ]

    for rung in result.rungs:
        avg_bw = int(rung.predicted_bitrate_kbps * 1000)
        codecs = codec_string(result.encoding_codec, rung.resolution_height)
        lines += [
            f'      <Representation id="{rung.label}"',
            f'                      mimeType="video/mp4"',
            f'                      codecs="{codecs}"',
            f'                      bandwidth="{avg_bw}"',
            f'                      width="{rung.resolution_width}"',
            f'                      height="{rung.resolution_height}">',
            f'        <!-- Predicted VMAF: {rung.predicted_vmaf:.2f} -->',
            f'        <!-- Predicted bitrate: {rung.predicted_bitrate_kbps:.0f} kbps -->',
            f'        <!-- Segments populated after encoding run -->',
            f'        <SegmentTemplate media="{rung.label}/seg-$Number$.m4s"',
            f'                         initialization="{rung.label}/init.mp4"',
            f'                         startNumber="1" duration="{seg_duration_ms}" timescale="1000"/>',
            f'      </Representation>',
        ]

    lines += [
        '    </AdaptationSet>',
        '  </Period>',
        '</MPD>',
    ]

    mpd_path = os.path.join(output_dir, "manifest.mpd")
    with open(mpd_path, "w") as f:
        f.write("\n".join(lines))
    log.info("DASH MPD manifest → %s", mpd_path)
    return mpd_path


def print_ladder_report(result: LadderResult) -> None:
    """Print a human-readable ladder summary to the log."""
    divider = "─" * 72
    log.info("")
    log.info("  CONTENT-ADAPTIVE BITRATE LADDER")
    log.info("  %s", divider)
    log.info("  Source    : %s", os.path.basename(result.source_path))
    log.info("  Resolution: %dx%d  %.3g fps  %.1fs",
             result.source_width, result.source_height,
             result.source_fps, result.duration_s)
    log.info("  Chunks    : %d shots", result.chunk_count)
    log.info("  Generated : %.1fs", result.generation_time_s)
    log.info("  %s", divider)
    log.info("  %-20s  %-10s  %-12s  %-10s",
             "Rung", "Resolution", "Bitrate", "VMAF (pred)")
    log.info("  %s", divider)
    for rung in result.rungs:
        log.info("  %-20s  %-10s  %-12s  %.1f",
                 rung.label,
                 rung.resolution_str,
                 f"{rung.predicted_bitrate_kbps:.0f} kbps",
                 rung.predicted_vmaf)
    log.info("  %s", divider)
    log.info("")
