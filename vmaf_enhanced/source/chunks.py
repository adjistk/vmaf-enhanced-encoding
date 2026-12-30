"""Shot-boundary detection, frame-exact chunk construction, and assembly."""

import logging
import os
import re
import subprocess
from pathlib import Path

from ..models import ChunkInfo, DynamicOptimizerConfig, EvalConfig
from ..ffmpeg.probe import (
    get_keyframe_frames,
    probe_color_metadata,
    probe_has_audio,
)
from ..utils.fs import safe_remove

try:
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector
    HAS_PYSCENEDETECT = True
except ImportError:
    open_video = None
    SceneManager = None
    ContentDetector = None
    HAS_PYSCENEDETECT = False

log = logging.getLogger(__name__)


def context_start_frame(
    start_frame: int,
    context_frames: int,
    kf_frames: list[int],
) -> int:
    """
    Find the keyframe-aligned decode start for encoder preroll.

    Expands start_frame backward by context_frames, then snaps to the nearest
    keyframe at or before that position.  Always returns a value <= start_frame.

    If no keyframes exist or context is disabled (context_frames == 0),
    returns start_frame (no preroll).
    """
    if context_frames <= 0 or not kf_frames:
        return start_frame
    target = max(0, start_frame - context_frames)
    # Keyframes that fall at or before start_frame are candidates
    candidates = [kf for kf in kf_frames if kf <= start_frame]
    if not candidates:
        return start_frame
    # Prefer the largest keyframe that is at or before target
    at_or_before = [kf for kf in candidates if kf <= target]
    if at_or_before:
        return max(0, max(at_or_before))
    # All source keyframes are between target and start_frame — take the earliest
    return max(0, min(candidates))


def detect_boundaries_ffmpeg(cfg: EvalConfig, do_cfg: DynamicOptimizerConfig) -> list[int]:
    """
    Detect shot boundaries using FFmpeg's select+showinfo filter.
    Returns sorted list of boundary frame indices (not including frame 0).
    scene_threshold (0–100) is divided by 100 to match FFmpeg's 0.0–1.0 scale.
    """
    threshold = do_cfg.scene_threshold / 100.0
    cmd = [
        cfg.ffmpeg_path, "-i", cfg.reference,
        "-vf", f"select='gt(scene,{threshold})',showinfo",
        "-fps_mode", "vfr",
        "-an", "-f", "null", "-",
    ]
    log.info("Shot detection: FFmpeg select filter (threshold=%.3f) …", threshold)
    result = subprocess.run(cmd, capture_output=True, text=True)

    fps = (cfg.color_meta or {}).get("fps", 0.0)
    if not fps:
        cfg.color_meta = probe_color_metadata(cfg)
        fps = (cfg.color_meta or {}).get("fps", 0.0)
    if not fps:
        log.warning("Shot detection: source fps unavailable — cannot convert timestamps to frames.")
        return []

    boundaries: list[int] = []
    for line in result.stderr.splitlines():
        if "Parsed_showinfo" not in line:
            continue
        # With select(), showinfo's `n:` is the POST-select output counter, not the
        # source frame index.  The source timeline position is pts_time (seconds),
        # which we convert to an integer frame index using the source fps.
        m = re.search(r"pts_time:\s*([-+]?[0-9]*\.?[0-9]+)", line)
        if not m:
            continue
        try:
            t = float(m.group(1))
        except ValueError:
            continue
        frame = int(round(t * fps))
        if frame > 0:           # exclude frame 0 (always the start, not a boundary)
            boundaries.append(frame)

    unique = sorted(set(boundaries))
    log.info("  Detected %d shot boundaries (frame indices)", len(unique))
    return unique


def detect_boundaries_pyscenedetect(cfg: EvalConfig, do_cfg: DynamicOptimizerConfig) -> list[int]:
    """
    Detect shot boundaries using PySceneDetect ContentDetector.
    Returns sorted list of boundary frame indices (not including frame 0).
    Falls back gracefully to FFmpeg if PySceneDetect is not installed.
    """
    if not HAS_PYSCENEDETECT:
        log.warning("PySceneDetect not installed (pip install scenedetect). Falling back to FFmpeg.")
        return detect_boundaries_ffmpeg(cfg, do_cfg)

    log.info("Shot detection: PySceneDetect ContentDetector (threshold=%.1f) …", do_cfg.scene_threshold)
    video = open_video(cfg.reference)
    manager = SceneManager()
    manager.add_detector(ContentDetector(threshold=do_cfg.scene_threshold))
    frames_processed = manager.detect_scenes(video)
    if frames_processed > 0:
        meta = cfg.color_meta if isinstance(cfg.color_meta, dict) else {}
        estimated = meta.get("total_frames", 0)
        meta["total_frames"] = int(frames_processed)
        cfg.color_meta = meta
        log.info(
            "  Decoded %d frames (PySceneDetect pass; replaces probe estimate %s)",
            frames_processed, estimated if estimated else "n/a",
        )
    scenes = manager.get_scene_list()
    # Each scene is (start_tc, end_tc); FrameTimecode.get_frames() is the exact integer frame index.
    boundaries = [s[0].get_frames() for s in scenes[1:]]
    log.info("  Detected %d shot boundaries (frame indices)", len(boundaries))
    return sorted(set(boundaries))


def split_chunk(cfg: EvalConfig, start: float, end: float, out_path: str) -> bool:
    """
    Extract [start, end) from reference to out_path via FFmpeg stream copy.
    Uses input-side -ss for fast keyframe-accurate seek; -avoid_negative_ts
    resets PTS to zero so each chunk is self-contained.
    """
    cmd = [
        cfg.ffmpeg_path, "-y",
        "-ss", str(start),
        "-to", str(end),
        "-i", cfg.reference,
        "-c", "copy",
        "-avoid_negative_ts", "make_zero",
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.error("Chunk split failed:\n%s", result.stderr[-800:])
        return False
    return True


def build_chunks(
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
    boundary_frames: list[int],
    kf_frames: list[int],
) -> list[ChunkInfo]:
    """
    Convert shot boundary frame indices into ChunkInfo objects.

    Frame indices are the authoritative coordinates throughout.  No stream-copy
    extraction is performed here — each ChunkInfo records the original source
    path, and the quality-sweep reference is extracted lazily in _process_chunk().

    The total frame count is conserved by construction:
        sum(chunk.frame_count for chunk in chunks) == total_frames
    because the chunks tile [0, total_frames) with no gaps or overlaps.
    """
    fps = (cfg.color_meta or {}).get("fps", 0.0)
    total_frames = (cfg.color_meta or {}).get("total_frames", 0)

    if not fps or not total_frames:
        raise ValueError(
            "build_chunks() requires probe_color_metadata() to have been called first "
            "(fps and total_frames must be set in cfg.color_meta)."
        )

    # Tile [0, total_frames) with the detected boundaries
    all_frames = sorted({0} | set(boundary_frames) | {total_frames})
    raw = [(all_frames[i], all_frames[i + 1]) for i in range(len(all_frames) - 1)]

    # Forward-merge: absorb chunks shorter than min_chunk_duration into the next one.
    # All arithmetic is integer (frames), not float (seconds), so no rounding drift.
    min_frames = max(1, round(do_cfg.min_chunk_duration * fps))
    merged: list[tuple[int, int]] = []
    i = 0
    while i < len(raw):
        start_f, end_f = raw[i]
        while (end_f - start_f) < min_frames and i + 1 < len(raw):
            i += 1
            end_f = raw[i][1]
        merged.append((start_f, end_f))
        i += 1

    context_frames = round(do_cfg.encoder_context_duration * fps)
    os.makedirs(do_cfg.chunk_dir, exist_ok=True)

    chunks: list[ChunkInfo] = []
    for idx, (start_f, end_f) in enumerate(merged):
        ctx_start = context_start_frame(start_f, context_frames, kf_frames)
        # split_chunk() uses input-side -ss with stream-copy, which starts at the
        # nearest source keyframe at or before the logical chunk start.
        kfs_before = [kf for kf in kf_frames if kf <= start_f]
        sweep_start = max(kfs_before) if kfs_before else None
        chunk = ChunkInfo(
            index=idx,
            start_frame=start_f,
            end_frame=end_f,
            fps=fps,
            context_start_frame=ctx_start,
            sweep_ref_start_frame=sweep_start,
            source_path=cfg.reference,   # always the original; sweep ref extracted per-chunk
        )
        chunks.append(chunk)
        log.info(
            "  Chunk %04d: frames %d–%d  (%.3f–%.3f s  |  %d frames  |  "
            "context from frame %d, %d preroll frames)",
            idx, start_f, end_f - 1,
            chunk.start_time, chunk.end_time,
            chunk.frame_count,
            ctx_start, chunk.preroll_frames,
        )

    # Sanity-check: chunks must tile the full frame range exactly
    reconstructed = sum(c.frame_count for c in chunks)
    if reconstructed != total_frames:
        log.warning(
            "Frame-count mismatch after build_chunks: chunks sum to %d frames "
            "but source has %d.  Boundary rounding may have introduced drift.",
            reconstructed, total_frames,
        )
    else:
        log.info("  Frame conservation check: %d chunks × total = %d frames ✓",
                 len(chunks), total_frames)

    return chunks


def concat_chunks(
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
    chunk_results: list,
) -> str:
    """
    Assemble final encoded chunks into one video via FFmpeg concat demuxer.
    Uses stream copy — no re-encode. Chunks are sorted by index before assembly.
    """
    ordered = sorted(chunk_results, key=lambda cr: cr.chunk.index)
    manifest = os.path.join(do_cfg.chunk_dir, "concat_manifest.txt")
    with open(manifest, "w") as f:
        for cr in ordered:
            path = os.path.abspath(cr.final_encoded_path).replace("\\", "/")
            f.write(f"file '{path}'\n")

    out_path = os.path.join(cfg.output_dir,
                            Path(cfg.reference).stem + "_dynamic_optimized.mp4")
    cmd = [
        cfg.ffmpeg_path, "-y",
        "-f", "concat", "-safe", "0",
        "-i", manifest,
        "-c", "copy",
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.error("Concat failed:\n%s", result.stderr[-2000:])
        return ""
    log.info("Assembled %d chunks → %s", len(ordered), out_path)
    if cfg.copy_audio:
        mux_source_audio(cfg, out_path)
    return out_path


def mux_source_audio(cfg: EvalConfig, video_path: str, source_path: str = "") -> bool:
    """Copy the source audio track into video_path without re-encoding video.

    The encode pipeline outputs video-only (-an) for VMAF evaluation.  When
    --copy-audio is passed, this remuxes the first audio stream from the
    original reference into the finished video.  Returns True on success.
    """
    source = source_path or cfg.reference
    if not probe_has_audio(cfg, source):
        log.warning("--copy-audio: source has no audio stream (%s)", source)
        return False

    root, ext = os.path.splitext(video_path)
    temp_path = f"{root}_audio_tmp{ext}"
    cmd = [
        cfg.ffmpeg_path, "-y",
        "-i", video_path,
        "-i", source,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c", "copy",
        temp_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.warning("--copy-audio mux failed:\n%s", result.stderr[-1500:])
        safe_remove(temp_path)
        return False

    os.replace(temp_path, video_path)
    log.info("Copied source audio track → %s", video_path)
    return True


def prepare_chunks(cfg: EvalConfig, do_cfg: DynamicOptimizerConfig) -> list:
    """Run shot detection, read keyframes, and build frame-exact chunks."""
    os.makedirs(do_cfg.chunk_dir, exist_ok=True)
    if do_cfg.detector == "pyscenedetect":
        boundaries = detect_boundaries_pyscenedetect(cfg, do_cfg)
    else:
        boundaries = detect_boundaries_ffmpeg(cfg, do_cfg)
    kf_frames = get_keyframe_frames(cfg)
    do_cfg.keyframe_frames = list(kf_frames)
    if not kf_frames:
        log.warning(
            "Could not read source keyframes; preroll windows will start at boundary."
        )
    return build_chunks(cfg, do_cfg, boundaries, kf_frames)
