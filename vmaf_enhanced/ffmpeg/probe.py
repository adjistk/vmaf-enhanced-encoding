"""FFprobe-based media inspection helpers."""

import json
import logging
import math
import os
import subprocess

from ..models import EvalConfig

log = logging.getLogger(__name__)


def probe_has_audio(cfg: EvalConfig, path: str) -> bool:
    """Return True when path contains at least one audio stream."""
    cmd = [
        cfg.ffprobe_path, "-v", "quiet",
        "-select_streams", "a",
        "-show_entries", "stream=index",
        "-of", "csv=p=0",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return bool(result.stdout.strip())


def probe_audio_info(cfg: EvalConfig, path: str) -> dict:
    """Return {'codec_name': ..., 'profile': ...} for the first audio stream.

    Returns an empty dict when the file has no audio or ffprobe fails.
    """
    cmd = [
        cfg.ffprobe_path, "-v", "quiet",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_name,profile",
        "-of", "json",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        streams = json.loads(result.stdout).get("streams", [])
        if not streams:
            return {}
        return {
            "codec_name": streams[0].get("codec_name") or "",
            "profile": streams[0].get("profile") or "",
        }
    except (ValueError, json.JSONDecodeError):
        return {}


def probe_bitrate(cfg: EvalConfig, video_path: str) -> float:
    """Return actual video bitrate in kbps using ffprobe."""
    cmd = [
        cfg.ffprobe_path, "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.warning("ffprobe failed for %s", video_path)
        return 0.0
    data = json.loads(result.stdout)
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            br = stream.get("bit_rate")
            if br:
                return float(br) / 1000.0
    # fallback: file size / duration
    size = os.path.getsize(video_path)
    for stream in data.get("streams", []):
        dur = stream.get("duration")
        if dur:
            return (size * 8) / (float(dur) * 1000.0)
    return 0.0


def probe_window_bitrate(
    cfg: EvalConfig,
    video_path: str,
    start_frame: int,
    frame_count: int,
    fps: float = 0.0,
) -> float:
    """Return video bitrate (kbps) over a logical frame window using packet sizes.

    Reads only packet headers (no decoding) via ffprobe and sums encoded bytes
    for frames in ``[start_frame, start_frame + frame_count)``.  Used by the
    per-chunk sweep so keyframe pre-roll frames outside the logical chunk do
    not distort the bitrate estimate.  Falls back to probe_bitrate() when the
    window cannot be measured.
    """
    meta = cfg.color_meta or {}
    frame_rate = float(fps or meta.get("fps") or 0.0)
    fps_num = int(meta.get("fps_num") or 0)
    fps_den = int(meta.get("fps_den") or 1)
    if fps_num > 0 and fps_den > 0:
        frame_rate = fps_num / fps_den
    if frame_rate <= 0 or frame_count is None or frame_count <= 0:
        return probe_bitrate(cfg, video_path)

    cmd = [
        cfg.ffprobe_path, "-v", "quiet",
        "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,size",
        "-of", "json",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.warning("ffprobe packet scan failed for %s", video_path)
        return probe_bitrate(cfg, video_path)
    try:
        packets = json.loads(result.stdout).get("packets", [])
    except (ValueError, json.JSONDecodeError):
        return probe_bitrate(cfg, video_path)

    start = max(0, int(start_frame or 0))
    end = start + int(frame_count)
    total_bytes = 0
    for packet in packets:
        try:
            pts_time = float(packet.get("pts_time"))
            size = int(packet.get("size", 0))
        except (TypeError, ValueError):
            continue
        frame_idx = int(round(pts_time * frame_rate))
        if start <= frame_idx < end:
            total_bytes += size
    if total_bytes <= 0:
        return probe_bitrate(cfg, video_path)

    duration_s = int(frame_count) / frame_rate
    return (total_bytes * 8.0) / (duration_s * 1000.0)


def probe_duration(cfg: EvalConfig, path: str = "") -> float:
    """Return video duration in seconds via ffprobe."""
    target = path or cfg.reference
    cmd = [
        cfg.ffprobe_path, "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        target,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        data = json.loads(result.stdout)
        return float(data.get("format", {}).get("duration", 0))
    except (ValueError, json.JSONDecodeError):
        return 0.0


def probe_frame_count(cfg: EvalConfig, path: str) -> int:
    """Return frame count for a video file via ffprobe, with packet-count fallback."""
    cmd = [
        cfg.ffprobe_path, "-v", "quiet",
        "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames",
        "-of", "csv=p=0",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return int(result.stdout.strip())
    except ValueError:
        pass
    # Fallback: count packets (slower but works for container formats without nb_frames)
    cmd2 = [
        cfg.ffprobe_path, "-v", "quiet",
        "-select_streams", "v:0",
        "-count_packets",
        "-show_entries", "stream=nb_read_packets",
        "-of", "csv=p=0",
        path,
    ]
    result2 = subprocess.run(cmd2, capture_output=True, text=True)
    try:
        return int(result2.stdout.strip())
    except ValueError:
        return 0


def probe_color_metadata(cfg: EvalConfig, path: str = "") -> dict:
    """
    Probe color-space and HDR10 metadata from the video file.

    Returns a dict with:
      pix_fmt          — e.g. "yuv420p10le"
      bit_depth        — 8, 10, or 12 (inferred from pix_fmt if not explicit)
      color_primaries  — e.g. "bt2020"
      color_trc        — e.g. "smpte2084"  (PQ = HDR10)
      colorspace       — e.g. "bt2020nc"
      has_hdr_meta     — True if mastering display side-data was found
      mastering_display — x265-params string e.g. "G(13250,34500)B(…)R(…)WP(…)L(…)"
      content_light_level — x265-params string e.g. "1000,120"

    Two ffprobe passes are needed: one for stream-level color flags, one for
    first-frame side-data (mastering display + content light level).
    """
    target = path or cfg.reference
    meta = {
        "pix_fmt":             None,
        "bit_depth":           8,
        "width":               0,
        "height":              0,
        "fps":                 0.0,     # exact frame rate (from r_frame_rate rational)
        "fps_num":             0,       # r_frame_rate numerator   e.g. 60000 for 59.94 fps
        "fps_den":             1,       # r_frame_rate denominator e.g. 1001  for 59.94 fps
        "total_frames":        0,       # total video frame count
        "source_codec":        "",      # e.g. "h264", "hevc", "vp9", "av1"
        "color_primaries":     None,
        "color_trc":           None,
        "colorspace":          None,
        "has_hdr_meta":        False,
        "mastering_display":   None,
        "content_light_level": None,
    }

    # ── Pass 1: stream-level color fields ─────────────────────────────────────
    r1 = subprocess.run(
        [cfg.ffprobe_path, "-v", "quiet",
         "-select_streams", "v:0",
         "-show_streams", "-show_format", "-print_format", "json", target],
        capture_output=True, text=True,
    )
    try:
        probe_data = json.loads(r1.stdout)
        stream = probe_data.get("streams", [{}])[0]
        fmt = probe_data.get("format", {})
        meta["pix_fmt"]        = stream.get("pix_fmt") or ""
        meta["width"]          = int(stream.get("width") or 0)
        meta["height"]         = int(stream.get("height") or 0)
        meta["source_codec"]   = stream.get("codec_name") or ""
        meta["color_primaries"] = stream.get("color_primaries") or ""
        meta["color_trc"]      = stream.get("color_transfer") or ""
        meta["colorspace"]     = stream.get("color_space") or ""

        # bit_depth: prefer explicit field, fall back to pix_fmt heuristic
        bps = stream.get("bits_per_raw_sample") or stream.get("bits_per_coded_sample")
        try:
            meta["bit_depth"] = int(bps)
        except (TypeError, ValueError):
            pf = meta["pix_fmt"] or ""
            meta["bit_depth"] = 12 if "12" in pf else (10 if "10" in pf else 8)

        # fps from r_frame_rate (exact rational e.g. "24/1" or "30000/1001").
        # We keep both the float and the integer num/den so callers can use
        # fps_num as the MP4 video_track_timescale without any float rounding.
        rfr = stream.get("r_frame_rate") or stream.get("avg_frame_rate") or "0/1"
        try:
            n, d = rfr.split("/")
            ni, di = int(n), int(d)
            meta["fps"]     = ni / di if di else 0.0
            meta["fps_num"] = ni
            meta["fps_den"] = di if di else 1
        except (ValueError, ZeroDivisionError):
            meta["fps"] = 0.0

        # total_frames: cheap header-based estimate only — never full-decode the
        # source with ffprobe -count_frames here.  When PySceneDetect is used,
        # detect_boundaries_pyscenedetect() overwrites this with the exact frame
        # count observed during its full decode pass.
        total_frames = 0
        try:
            nbf = int(stream.get("nb_frames") or 0)
            if nbf > 0:
                total_frames = nbf
                log.debug("total_frames from container nb_frames: %d", total_frames)
        except (TypeError, ValueError):
            pass
        if total_frames <= 0 and meta["fps"] > 0:
            duration_s = 0.0
            for raw_duration in (stream.get("duration"), fmt.get("duration")):
                try:
                    duration_s = float(raw_duration or 0)
                except (TypeError, ValueError):
                    duration_s = 0.0
                if duration_s > 0:
                    break
            if duration_s > 0:
                total_frames = int(round(duration_s * meta["fps"]))
                if total_frames > 0:
                    log.debug("total_frames from duration×fps: %d", total_frames)
        if total_frames <= 0:
            total_frames = probe_frame_count(cfg, target)
            if total_frames > 0:
                log.debug("total_frames from packet count: %d", total_frames)

        if total_frames > 0:
            meta["total_frames"] = total_frames
        else:
            log.warning("Could not determine total_frames from any source; using 0")
            meta["total_frames"] = 0
    except (json.JSONDecodeError, IndexError):
        pass

    # ── Pass 2: first-frame side-data (mastering display + MaxCLL) ────────────
    r2 = subprocess.run(
        [cfg.ffprobe_path, "-v", "quiet",
         "-select_streams", "v:0",
         "-show_frames", "-read_intervals", "%+#1",
         "-print_format", "json", target],
        capture_output=True, text=True,
    )
    try:
        frames = json.loads(r2.stdout).get("frames", [])
        if frames:
            for sd in frames[0].get("side_data_list", []):
                sd_type = sd.get("side_data_type", "").lower()

                if "mastering" in sd_type:
                    meta["has_hdr_meta"] = True

                    def _chroma(s: str) -> int:
                        """Rational "num/den" → integer in 1/50000 units."""
                        try:
                            n, d = map(int, str(s).split("/"))
                            return int(round(n * 50000 / d))
                        except Exception:
                            return 0

                    def _lum(s: str) -> int:
                        """Rational "num/den" → integer in 1/10000 cd/m² units."""
                        try:
                            n, d = map(int, str(s).split("/"))
                            return int(round(n * 10000 / d))
                        except Exception:
                            return 0

                    gx = _chroma(sd.get("green_x", "0/1"))
                    gy = _chroma(sd.get("green_y", "0/1"))
                    bx = _chroma(sd.get("blue_x", "0/1"))
                    by = _chroma(sd.get("blue_y", "0/1"))
                    rx = _chroma(sd.get("red_x", "0/1"))
                    ry = _chroma(sd.get("red_y", "0/1"))
                    wx = _chroma(sd.get("white_point_x", "0/1"))
                    wy = _chroma(sd.get("white_point_y", "0/1"))
                    max_l = _lum(sd.get("max_luminance", "0/1"))
                    min_l = _lum(sd.get("min_luminance", "0/1"))
                    meta["mastering_display"] = (
                        f"G({gx},{gy})B({bx},{by})R({rx},{ry})"
                        f"WP({wx},{wy})L({max_l},{min_l})"
                    )

                elif "content light" in sd_type:
                    maxcll  = sd.get("max_content", 0)
                    maxfall = sd.get("max_average", 0)
                    meta["content_light_level"] = f"{maxcll},{maxfall}"
    except (json.JSONDecodeError, IndexError, KeyError):
        pass

    log.info(
        "Source: %s  %dx%d  %d-bit  %.4g fps  %d frames  codec=%s  "
        "primaries=%s  trc=%s  HDR=%s",
        meta["pix_fmt"], meta["width"], meta["height"], meta["bit_depth"],
        meta["fps"], meta["total_frames"],
        meta["source_codec"] or "unknown",
        meta["color_primaries"] or "unset",
        meta["color_trc"] or "unset",
        "yes (MaxCLL=%s)" % meta["content_light_level"] if meta["has_hdr_meta"] else "no",
    )
    return meta


def probe_keyframe_times(cfg: EvalConfig, path: str) -> list[float]:
    """Return sorted keyframe timestamps for any video file (packet headers only)."""
    cmd = [
        cfg.ffprobe_path, "-v", "quiet",
        "-select_streams", "v:0",
        "-show_packets",
        "-show_entries", "packet=pts_time,flags",
        "-of", "csv=p=0",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    timestamps: list[float] = []
    for line in result.stdout.splitlines():
        parts = line.strip().split(",")
        if len(parts) >= 2:
            try:
                pts = float(parts[0])
                if "K" in parts[1]:   # K flag = keyframe
                    timestamps.append(round(pts, 4))
            except (ValueError, IndexError):
                pass
    return sorted(timestamps)


def get_keyframe_timestamps(cfg: EvalConfig) -> list[float]:
    """
    Return all keyframe (IDR/I-frame) timestamps from the reference video.
    Uses ffprobe packet flags — much faster than decoding frames since it only
    reads packet headers. A 'K' in the flags field indicates a keyframe.
    """
    timestamps = probe_keyframe_times(cfg, cfg.reference)
    log.info("  Source keyframes: %d found", len(timestamps))
    return timestamps


def get_keyframe_frames(cfg: EvalConfig) -> list[int]:
    """
    Return source keyframe positions as frame indices.
    Converts get_keyframe_timestamps() results using the fps from color_meta.

    Negative timestamps are filtered out: HEVC/H.264 streams often have an
    initial negative DTS (encoder delay buffer) that appears as a keyframe in
    ffprobe output but does not correspond to any presentable frame.  Using it
    as a context_start_frame would cause FFmpeg to seek to t<0, which either
    clamps to 0 (silently) or errors, and produces wrong preroll_frames counts.
    """
    fps = (cfg.color_meta or {}).get("fps", 0.0)
    if not fps:
        return []
    frames = []
    for t in get_keyframe_timestamps(cfg):
        if t < 0.0:
            continue   # drop negative-DTS sentinel frames common in HEVC streams
        frames.append(int(math.floor(t * fps + 0.5)))
    return sorted(set(frames))


def probe_tool_versions(cfg: EvalConfig) -> dict:
    """Collect FFmpeg, FFprobe, and libvmaf version strings."""
    versions = {}

    # FFmpeg version line
    try:
        r = subprocess.run(
            [cfg.ffmpeg_path, "-version"],
            capture_output=True, text=True, timeout=10,
        )
        first_line = r.stdout.splitlines()[0] if r.stdout else ""
        versions["ffmpeg"] = first_line.strip()
        # libvmaf version embedded in build config
        for line in r.stdout.splitlines():
            if "libvmaf" in line.lower():
                versions["libvmaf_build"] = line.strip()
                break
    except Exception as e:
        versions["ffmpeg"] = f"probe failed: {e}"

    # FFprobe version line
    try:
        r = subprocess.run(
            [cfg.ffprobe_path, "-version"],
            capture_output=True, text=True, timeout=10,
        )
        first_line = r.stdout.splitlines()[0] if r.stdout else ""
        versions["ffprobe"] = first_line.strip()
    except Exception as e:
        versions["ffprobe"] = f"probe failed: {e}"

    return versions
