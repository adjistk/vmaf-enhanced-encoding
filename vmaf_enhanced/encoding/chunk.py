"""Final per-chunk encode at the selected quality parameters."""

import logging
import os
import subprocess
from typing import Optional

from ..models import (
    ChunkInfo,
    DynamicOptimizerConfig,
    EvalConfig,
    QualityResult,
)
from ..ffmpeg.process import run_ffmpeg_guarded
from ..ffmpeg.probe import probe_frame_count, probe_keyframe_times
from ..ffmpeg.resources import is_hw_encoder, thread_plan
from ..utils.fs import safe_remove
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


def resolve_quality_params(
    optimal: Optional[QualityResult],
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
) -> tuple[Optional[int], Optional[float]]:
    """
    Extract (crf, bitrate_kbps) from the optimal result.
    Returns the pair to pass to encode_video() or a raw FFmpeg command.
    """
    if optimal is None:
        return (cfg.crfs[0] if cfg.crfs else None,
                cfg.bitrates_kbps[0] if not cfg.crfs else None)
    if do_cfg.optimize_mode == "crf" and optimal.crf is not None:
        return (optimal.crf, None)
    if optimal.target_bitrate_kbps is not None:
        return (None, optimal.target_bitrate_kbps)
    if optimal.crf is not None:
        return (optimal.crf, None)
    return (None, optimal.bitrate_kbps)


def encode_chunk_final(
    chunk: ChunkInfo,
    optimal: Optional[QualityResult],
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
) -> str:
    """
    Final encode of a chunk at optimal quality settings.  Always reads from the
    original reference (cfg.reference) — never from the approximate sweep ref.

    No-preroll path  (chunk.preroll_frames == 0):
        Encodes [chunk.start_time … chunk.end_time] directly from the source.
        Forces an IDR at the very first frame (encoder always opens with IDR) so the concat demuxer
        gets a clean segment boundary.  Exactly chunk.frame_count frames are
        written via -frames:v.

    Context path  (chunk.preroll_frames > 0):
        Encodes [chunk.context_start_time … chunk.end_time] from the source so
        the encoder's look-ahead and rate-control see real prior frames.
        context_start_frame is already keyframe-aligned (computed by
        _context_start_frame()), so the input-side -ss lands on an I-frame and
        chunk.preroll_frames is exact integer arithmetic — no float rounding.
        An IDR is forced at frame index chunk.preroll_frames (= the logical
        chunk start).  The pre-roll is then stripped by a stream-copy trim that
        starts at preroll_frames / fps seconds and hard-stops at chunk.frame_count
        frames, leaving a clean segment that starts with an IDR and contains
        exactly chunk.frame_count frames.
    """
    out_path = os.path.join(do_cfg.chunk_dir, f"chunk_{chunk.index:04d}_final.mp4")
    crf_val, br_val = resolve_quality_params(optimal, cfg, do_cfg)

    hw = cfg.hw_accel
    encoder = resolve_encoder(cfg.codec, hw)
    dec_threads, filt_threads, lane_threads = thread_plan(
        cfg, 1, hw_encoder=is_hw_encoder(encoder)
    )

    fps_num = int((cfg.color_meta or {}).get("fps_num") or 0)
    fps_den = int((cfg.color_meta or {}).get("fps_den") or 1)

    def _seek_time(frame_index: int) -> float:
        """Input-side seek time for a frame index, pulled back slightly.

        Accurate seek emits the first frame with pts >= ss.  Rounding the
        frame-aligned timestamp to 6 decimals (or the source container's ms
        timebase) can put the frame's PTS below the computed time, silently
        dropping the first frame of the window; a 1 ms pull-back guarantees the
        intended first frame is always included.
        """
        if frame_index <= 0:
            return 0.0
        exact = (
            frame_index * fps_den / fps_num if fps_num > 0
            else frame_index / chunk.fps
        )
        return round(max(0.0, exact - 0.001), 6)

    def _encode_cmd(seek_time: float, frame_limit: int) -> list[str]:
        """Shared FFmpeg encode command fragment.

        The window is bounded by an exact frame count (-frames:v) instead of
        -t duration: timestamp rounding at the frame boundary used to shorten
        the context encode by one frame and trigger a no-preroll re-encode.
        """
        cmd = [cfg.ffmpeg_path, "-y"]
        if filt_threads:
            cmd += ["-filter_threads", str(filt_threads)]
        cmd += hwaccel_flags(hw, (cfg.color_meta or {}).get("source_codec", ""), cfg.decode_accel)
        if dec_threads and hw == "none":
            cmd += ["-threads", str(dec_threads)]
        cmd += ["-ss", str(seek_time),
                "-i", cfg.reference,
                "-frames:v", str(frame_limit),
                "-c:v", encoder, "-an"]
        cmd += container_tag_flags(cfg.codec, encoder)
        cmd += quality_flags(cfg.codec, hw, crf_val, br_val)
        cmd += preset_flags(cfg.codec, hw, cfg.preset)
        cmd += resolve_pix_fmt(cfg.color_meta, encoder, cfg.force_pix_fmt)
        cmd += build_color_flags(cfg.color_meta, encoder, cfg.preserve_hdr)
        # -forced-idr / -forced_idr promotes forced I-frames to true IDRs so each segment
        # fully resets decoder state — required for clean concat demuxer output.
        # This is a *private encoder option* only understood by nvenc, qsv and
        # amf hardware encoders (nvenc spells it with a hyphen, qsv/amf with an
        # underscore).  Software encoders (libx264, libx265) and VideoToolbox
        # already produce IDRs from force_key_frames by default; passing the
        # option to them triggers "Unrecognized option" and aborts.
        if hw == "nvenc":
            cmd += ["-forced-idr", "1"]
        elif hw in ("qsv", "amf"):
            cmd += ["-forced_idr", "1"]
        if cfg.keyframe_interval > 0:
            cmd += ["-g", str(cfg.keyframe_interval)]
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
        if fps_num > 0 and out_path.lower().endswith(".mp4"):
            cmd += ["-video_track_timescale", str(fps_num)]
        return cmd

    # ── No-preroll path ────────────────────────────────────────────────────────
    # Flags appended to every no-preroll segment encode (shared between the main
    # no-preroll path and the context-encode fallback so they stay in sync).
    #
    # -force_key_frames is omitted here: the encoder always opens with an IDR
    # frame so the flag is redundant and avoids dealing with the expr: syntax
    # for the trivial frame-0 case.
    _no_preroll_tail = [
        "-avoid_negative_ts", "make_zero",   # reset PTS for concat demuxer
    ]

    def _encode_no_preroll() -> str:
        """Frame-exact cold-start encode (primary or fallback path)."""
        cmd_np = (
            _encode_cmd(_seek_time(chunk.start_frame), chunk.frame_count)
            + _no_preroll_tail + [out_path]
        )
        log.info("[Chunk %04d] No-preroll encode: %d frames from %.3fs",
                 chunk.index, chunk.frame_count, chunk.start_time)
        res = run_ffmpeg_guarded(cmd_np, cfg, hw_gate=True)
        if res.returncode != 0:
            log.error("No-preroll encode failed:\n%s", res.stderr)
            safe_remove(out_path)
            return ""
        return out_path

    if chunk.preroll_frames == 0:
        return _encode_no_preroll()

    # ── Context path ───────────────────────────────────────────────────────────
    temp_path = out_path + "_ctx.mp4"
    ctx_frames = chunk.end_frame - chunk.context_start_frame

    cmd = _encode_cmd(_seek_time(chunk.context_start_frame), ctx_frames)
    # Force IDR at the logical chunk start (integer frame count from the start
    # of the temp output).  Because context_start_frame is keyframe-aligned, the
    # decoder lands exactly there on the input-side seek, so preroll_frames is
    # the exact count of frames that precede the IDR in temp_path.
    #
    # -force_key_frames expr:EXPR is the only valid way to trigger on a frame
    # index; n is the 0-based output frame counter.  The other forms accepted by
    # -force_key_frames are timestamp lists and "chapters" — neither can address
    # an arbitrary frame index.
    cmd += ["-force_key_frames", f"expr:eq(n,{chunk.preroll_frames})"]
    cmd.append(temp_path)

    log.info("[Chunk %04d] Context encode: %d preroll frames from %.3fs (IDR @ frame %d)",
             chunk.index, chunk.preroll_frames, chunk.context_start_time,
             chunk.preroll_frames)
    result = run_ffmpeg_guarded(cmd, cfg, hw_gate=True)

    if result.returncode != 0:
        log.error("Context encode failed — falling back to no-preroll:\n%s", result.stderr)
        safe_remove(temp_path)
        return _encode_no_preroll()

    # Verify the forced IDR exists at the expected position before stream-copy
    # trimming.  Timestamp rounding could otherwise make -ss snap to frame 0.
    target_trim_t = chunk.preroll_frames / chunk.fps
    temp_kfs = probe_keyframe_times(cfg, temp_path)
    matched_kf = None
    if temp_kfs and chunk.fps:
        nearest = min(temp_kfs, key=lambda t: abs(t - target_trim_t))
        if abs(nearest - target_trim_t) <= 0.5 / chunk.fps:
            matched_kf = nearest
    if matched_kf is None:
        log.warning(
            "[Chunk %04d] Forced IDR not found near %.3fs in context encode "
            "(keyframes=%s) — falling back to no-preroll.",
            chunk.index, target_trim_t, temp_kfs[:10],
        )
        safe_remove(temp_path)
        return _encode_no_preroll()

    # Stream-copy trim: discard the pre-roll, output exactly chunk.frame_count frames.
    #
    # -ss matched_kf + half a frame → floor keyframe seek selects the verified
    #   forced IDR, never the preceding keyframe despite timestamp rounding.
    # -frames:v frame_count         → authoritative frame-count stop.  No -t:
    #   the half-frame seek offset consumed part of the timestamp window and
    #   -t chunk.duration then ended the input one frame early (1238/1239),
    #   triggering a full no-preroll re-encode fallback.
    # -avoid_negative_ts make_zero  → resets PTS to 0 for clean concat input.
    trim_ss = matched_kf + 0.5 / chunk.fps
    trim_cmd = [
        cfg.ffmpeg_path, "-y",
        "-ss", str(trim_ss),
        "-i", temp_path,
        "-c", "copy",
        "-frames:v", str(chunk.frame_count),
        "-avoid_negative_ts", "make_zero",
    ]
    # Match the no-preroll path's timescale (fps_num).  Without this the MP4
    # muxer falls back to its default (15360 for 60fps), leaving chunks with
    # different time_bases; the concat demuxer requires identical timebases
    # and otherwise emits 256x-stretched timestamps that players cannot seek.
    if fps_num > 0 and out_path.lower().endswith(".mp4"):
        trim_cmd += ["-video_track_timescale", str(fps_num)]
    trim_cmd.append(out_path)
    result2 = subprocess.run(trim_cmd, capture_output=True, text=True)
    safe_remove(temp_path)

    if result2.returncode != 0:
        log.error("Context trim failed:\n%s", result2.stderr)
        return ""

    actual_frames = probe_frame_count(cfg, out_path)
    if actual_frames > 0 and actual_frames != chunk.frame_count:
        log.warning(
            "[Chunk %04d] Context trim produced %d frames (expected %d) — "
            "falling back to no-preroll encode.",
            chunk.index, actual_frames, chunk.frame_count,
        )
        safe_remove(out_path)
        return _encode_no_preroll()

    return out_path
