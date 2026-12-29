"""Single-output FFmpeg encode helper."""

import logging
from typing import Optional

from ..models import EvalConfig
from ..ffmpeg.process import run_ffmpeg_guarded
from ..ffmpeg.resources import is_hw_encoder, thread_plan
from .options import (
    build_color_flags,
    container_tag_flags,
    hwaccel_flags,
    preset_flags,
    quality_flags,
    resolve_encoder,
    resolve_pix_fmt,
)

log = logging.getLogger(__name__)


def encode_video(
    cfg: EvalConfig,
    output_path: str,
    bitrate_kbps: Optional[float] = None,
    crf: Optional[int] = None,
) -> bool:
    """Encode reference video at a given bitrate or CRF, with optional GPU acceleration."""
    hw = cfg.hw_accel
    encoder = resolve_encoder(cfg.codec, hw)
    dec_threads, filt_threads, lane_threads = thread_plan(
        cfg, 1, hw_encoder=is_hw_encoder(encoder)
    )

    cmd = [cfg.ffmpeg_path, "-y"]
    if filt_threads:
        cmd += ["-filter_threads", str(filt_threads)]
    cmd += hwaccel_flags(hw, (cfg.color_meta or {}).get("source_codec", ""), cfg.decode_accel)
    if dec_threads and hw == "none":
        cmd += ["-threads", str(dec_threads)]
    cmd += ["-i", cfg.reference, "-c:v", encoder, "-an"]
    cmd += container_tag_flags(cfg.codec, encoder)
    cmd += quality_flags(cfg.codec, hw, crf, bitrate_kbps)
    cmd += preset_flags(cfg.codec, hw, cfg.preset)
    cmd += resolve_pix_fmt(cfg.color_meta, encoder, cfg.force_pix_fmt)
    cmd += build_color_flags(cfg.color_meta, encoder, cfg.preserve_hdr)

    # Keyframe interval — ensures regular GOP structure (critical for ABR streaming)
    if cfg.keyframe_interval > 0:
        cmd += ["-g", str(cfg.keyframe_interval)]
        # keyint_min prevents shorter GOPs between forced frames (software encoders only)
        if hw not in ("nvenc", "videotoolbox", "qsv", "amf"):
            cmd += ["-keyint_min", str(cfg.keyframe_interval)]

    if cfg.threads > 0:
        cmd += ["-threads", str(cfg.threads)]
    elif lane_threads and not is_hw_encoder(encoder):
        cmd += ["-threads", str(lane_threads)]

    # Exact PTS timing: use fps_num as the MP4 timescale so each frame
    # occupies exactly fps_den ticks with no rounding.  For 59.94 fps
    # (60000/1001) this avoids the ~1 ms/frame drift that occurs when
    # libx264's default 12800 Hz timescale rounds 1001/60000 s per frame.
    fps_num = (cfg.color_meta or {}).get("fps_num", 0)
    if fps_num > 0 and output_path.lower().endswith(".mp4"):
        cmd += ["-video_track_timescale", str(fps_num)]

    cmd.append(output_path)

    log.info("Encoding [%s] → %s", encoder, output_path)
    result = run_ffmpeg_guarded(cmd, cfg, hw_gate=True)
    if result.returncode != 0:
        log.error("FFmpeg encode failed:\n%s", result.stderr[-2000:])
        return False
    return True
