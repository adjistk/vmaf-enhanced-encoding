"""Encode ladder renditions and package HLS/DASH outputs."""

import logging
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..models import DynamicOptimizerConfig, EvalConfig
from ..encoding.multilane import LaneSpec, encode_multilane_with_vmaf
from ..encoding.options import validate_hw_accel_support
from ..ffmpeg.probe import (
    probe_audio_info,
    probe_bitrate,
    probe_color_metadata,
    probe_has_audio,
)
from ..ffmpeg.resources import default_hw_encoder_jobs
from ..metrics.runner import auto_configure_metrics
from ..source.chunks import mux_source_audio, prepare_chunks
from ..utils.fs import safe_remove
from .manifests import audio_codec_string, codec_string
from .models import LadderResult

log = logging.getLogger(__name__)


def _extract_chunk_reference(cfg: "EvalConfig", chunk, out_path: str) -> bool:
    """Extract a frame-exact lossless reference clip for one shot."""
    cmd = [
        cfg.ffmpeg_path, "-y",
        "-ss", f"{chunk.start_time:.6f}",
        "-i", cfg.reference,
        "-t", f"{chunk.duration:.6f}",
        "-map", "0:v:0", "-an",
        "-c:v", "ffv1", "-level", "3", "-g", "1",
        "-frames:v", str(chunk.frame_count),
        out_path,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        log.error(
            "[Chunk %04d] Reference extraction failed:\n%s",
            chunk.index, r.stderr[-1500:],
        )
        return False
    return True


def _concat_rendition_chunks(
    rung_label: str,
    rung_dir: str,
    chunk_paths: list,
    out_path: str,
    ffmpeg_path: str,
) -> bool:
    """Concatenate one rung's encoded chunks into a full rendition MP4."""
    manifest = os.path.join(rung_dir, "concat_list.txt")
    with open(manifest, "w") as f:
        for p in chunk_paths:
            f.write("file '%s'\n" % os.path.abspath(p).replace("\\", "/"))
    cmd = [
        ffmpeg_path, "-y",
        "-f", "concat", "-safe", "0",
        "-i", manifest,
        "-c", "copy",
        out_path,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        log.error("[%s] Rendition concat failed:\n%s", rung_label, r.stderr[-1500:])
        return False
    return True


def _package_rung_hls(ffmpeg_path: str, rung_dir: str, has_audio: bool = False) -> bool:
    """Segment one rung's rendition.mp4 into a real fMP4 HLS media playlist.

    When rendition.mp4 carries a source audio track (--copy-audio), the audio
    stream is muxed into the same fMP4 segments as the video; otherwise the
    output stays video-only.
    """
    import glob as _glob
    for stale in _glob.glob(os.path.join(rung_dir, "seg_*.m4s")):
        safe_remove(stale)
    safe_remove(os.path.join(rung_dir, "init.mp4"))

    cmd = [
        ffmpeg_path, "-y",
        "-i", "rendition.mp4",
        "-c", "copy",
    ]
    if not has_audio:
        cmd += ["-an"]
    cmd += [
        "-f", "hls",
        "-hls_time", "6",
        "-hls_playlist_type", "vod",
        "-hls_segment_type", "fmp4",
        "-hls_fmp4_init_filename", "init.mp4",
        "-hls_segment_filename", "seg_%05d.m4s",
        "-hls_flags", "independent_segments",
        "media.m3u8",
    ]
    r = subprocess.run(cmd, cwd=rung_dir, capture_output=True, text=True)
    if r.returncode != 0:
        log.error("HLS packaging failed for %s:\n%s", rung_dir, r.stderr[-1500:])
        return False
    return True


def _write_encoded_hls_master(
    result: LadderResult,
    output_dir: str,
    rungs: list,
    bitrate_by_label: dict,
    audio_codec: str = "",
) -> str:
    """Write the HLS master playlist for the packaged renditions.

    When audio_codec is non-empty the audio track is embedded in each
    rendition's media segments and advertised in STREAM-INF CODECS.
    """
    lines = ["#EXTM3U", "#EXT-X-VERSION:7", "#EXT-X-INDEPENDENT-SEGMENTS", ""]
    for rung in rungs:
        avg_kbps = bitrate_by_label.get(rung.label, rung.predicted_bitrate_kbps)
        avg_bw = int(round(avg_kbps * 1000))
        peak_bw = int(avg_bw * 1.15)
        codecs = codec_string(result.encoding_codec, rung.resolution_height)
        if audio_codec:
            codecs = f"{codecs},{audio_codec}"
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
    master_path = os.path.join(output_dir, "master.m3u8")
    with open(master_path, "w") as f:
        f.write("\n".join(lines))
    return master_path


def _package_dash_manifest(
    ffmpeg_path: str,
    output_dir: str,
    rungs: list,
    has_audio: bool = False,
) -> str:
    """Generate a real playable DASH MPD + fMP4 segments from the renditions.

    When has_audio is True, the first rendition's audio stream (identical
    across rungs, copied from the source) is packaged as a separate audio
    AdaptationSet alongside the video AdaptationSet.
    """
    import glob as _glob
    for pattern in ("init-stream*.m4s", "chunk-stream*.m4s"):
        for stale in _glob.glob(os.path.join(output_dir, pattern)):
            safe_remove(stale)

    cmd = [ffmpeg_path, "-y"]
    for rung in rungs:
        cmd += ["-i", f"{rung.label}/rendition.mp4"]
    for i in range(len(rungs)):
        cmd += ["-map", f"{i}:v:0"]
    streams = ",".join(str(i) for i in range(len(rungs)))
    adaptation_sets = f"id=0,streams={streams}"
    if has_audio:
        audio_stream = len(rungs)
        cmd += ["-map", "0:a:0"]
        adaptation_sets += f" id=1,streams={audio_stream}"
    cmd += [
        "-c", "copy",
        "-f", "dash",
        "-seg_duration", "6",
        "-adaptation_sets", adaptation_sets,
        "manifest.mpd",
    ]
    r = subprocess.run(cmd, cwd=output_dir, capture_output=True, text=True)
    if r.returncode != 0:
        log.error("DASH packaging failed:\n%s", r.stderr[-1500:])
        return ""
    return os.path.join(output_dir, "manifest.mpd")


def encode_ladder_renditions(
    result:     LadderResult,
    output_dir: str,
    args,
) -> None:
    """
    Encode all ladder renditions using multi-lane parallel encoding with
    in-loop VMAF measurement where the FFmpeg build supports it (older builds
    fall back to parallel encode + sequential VMAF).

    All renditions for a chunk share a single decode pass. VMAF is measured
    inline when available without a separate pass.

    For each rung, per-chunk CRF assignments from the ladder definition
    are used — different shots within a rung use different CRF values to
    maintain consistent perceptual quality.

    Output structure:
        output_dir/
            master.m3u8            (rewritten to match real packaged rungs)
            manifest.mpd           (rewritten with real DASH segments)
            chunk-streamN-*.m4s    (DASH segments)
            init-streamN.m4s       (DASH init segments)
            {rung_label}/
                chunk_0000.mp4
                chunk_0001.mp4
                ...
                vmaf_0000.json
                vmaf_0001.json
                rendition.mp4
                init.mp4
                seg_00000.m4s
                ...
                media.m3u8         (real fMP4 HLS media playlist)
    """
    cfg = EvalConfig(reference=result.source_path)
    cfg.ffmpeg_path  = args.ffmpeg_path
    cfg.ffprobe_path = args.ffprobe_path
    cfg.codec        = args.codec
    cfg.preset       = args.preset
    cfg.vmaf_accel   = getattr(args, "vmaf_accel", "auto")
    cfg.copy_audio   = bool(getattr(args, "copy_audio", True))
    cfg.hw_accel     = getattr(args, "hw_accel", "none") or "none"
    cfg.decode_accel = getattr(args, "decode_accel", "auto") or "auto"
    hw_encoder_jobs = getattr(args, "hw_encoder_jobs", None)
    cfg.hw_encoder_jobs = (
        max(1, int(hw_encoder_jobs)) if hw_encoder_jobs is not None
        else default_hw_encoder_jobs(cfg.hw_accel)
    )
    cfg.vmaf_cuda_jobs  = max(1, int(getattr(args, "vmaf_cuda_jobs", 1) or 1))
    cfg.parallel_jobs = max(1, int(getattr(args, "jobs", 1) or 1))
    validate_hw_accel_support(cfg.codec, cfg.hw_accel)
    if result.color_meta:
        cfg.color_meta = dict(result.color_meta)
    else:
        cfg.color_meta = probe_color_metadata(cfg)
    auto_configure_metrics(cfg)

    # Reuse the chunks produced during generate() — no second shot detection pass.
    do_cfg = DynamicOptimizerConfig(
        scene_threshold    = args.scene_threshold,
        min_chunk_duration = args.min_chunk_duration,
        detector           = args.detector,
        chunk_dir          = os.path.join(output_dir, "chunks"),
    )
    os.makedirs(do_cfg.chunk_dir, exist_ok=True)
    chunks = result.chunks if result.chunks else prepare_chunks(cfg, do_cfg)

    log.info(
        "Encoding %d rungs × %d chunks = %d total encodes "
        "(multi-lane per chunk, jobs=%d, hw_accel=%s)",
        len(result.rungs), len(chunks), len(result.rungs) * len(chunks),
        cfg.parallel_jobs, cfg.hw_accel,
    )

    def _encode_one_chunk(chunk_idx: int, chunk) -> tuple:
        log.info(
            "[Chunk %04d/%04d]  %.2fs–%.2fs  (%d frames)",
            chunk_idx, len(chunks) - 1,
            chunk.start_time, chunk.end_time, chunk.frame_count,
        )

        lanes = []
        for rung in result.rungs:
            rung_dir = os.path.join(output_dir, rung.label)
            os.makedirs(rung_dir, exist_ok=True)

            chunk_crf = rung.per_chunk_crfs.get(chunk.index, 23)
            lane = LaneSpec(
                crf           = chunk_crf,
                output_path   = os.path.join(
                    rung_dir, f"chunk_{chunk_idx:04d}.mp4"
                ),
                vmaf_log_path = os.path.join(
                    rung_dir, f"vmaf_{chunk_idx:04d}.json"
                ),
                width  = rung.resolution_width,
                height = rung.resolution_height,
            )
            lanes.append(lane)

        # Extract this shot's exact reference clip so encoding and VMAF are
        # scoped to the chunk rather than the full title.
        chunk_ref = os.path.join(do_cfg.chunk_dir, f"chunk_{chunk.index:04d}_ref.mkv")
        if not _extract_chunk_reference(cfg, chunk, chunk_ref):
            return chunk_idx, lanes, {}

        try:
            outcomes = encode_multilane_with_vmaf(
                cfg             = cfg,
                lanes           = lanes,
                source_override = chunk_ref,
            )
        finally:
            try:
                os.remove(chunk_ref)
            except OSError:
                pass
        return chunk_idx, lanes, outcomes

    results_by_chunk: dict = {}
    with ThreadPoolExecutor(max_workers=cfg.parallel_jobs) as executor:
        futures = {
            executor.submit(_encode_one_chunk, idx, chunk): chunk
            for idx, chunk in enumerate(chunks)
        }
        for future in as_completed(futures):
            chunk = futures[future]
            try:
                chunk_idx, lanes, outcomes = future.result()
                results_by_chunk[chunk_idx] = (lanes, outcomes)
            except Exception as exc:
                log.exception(
                    "[Chunk %04d] Ladder encode failed: %s", chunk.index, exc,
                )

    for chunk_idx in sorted(results_by_chunk):
        lanes, outcomes = results_by_chunk[chunk_idx]
        for lane, rung in zip(lanes, result.rungs):
            outcome = outcomes.get(lane.output_path, {})
            vmaf    = outcome.get("vmaf")
            br      = outcome.get("bitrate_kbps", 0)
            log.info(
                "  [Chunk %04d] %-20s  CRF=%-3d  VMAF=%-6s  %.0f kbps",
                chunk_idx, rung.label, lane.crf,
                f"{vmaf:.2f}" if vmaf is not None else "—",
                br,
            )

    # ── Package playable HLS + DASH manifests ────────────────────────────────
    rung_chunk_paths = {rung.label: [] for rung in result.rungs}
    rung_complete = {rung.label: True for rung in result.rungs}
    for chunk_idx in range(len(chunks)):
        entry = results_by_chunk.get(chunk_idx)
        if entry is None:
            for rung in result.rungs:
                rung_complete[rung.label] = False
            continue
        lanes, outcomes = entry
        for lane, rung in zip(lanes, result.rungs):
            outcome = outcomes.get(lane.output_path, {})
            ok = (
                bool(outcome.get("encode_ok"))
                and os.path.exists(lane.output_path)
                and os.path.getsize(lane.output_path) > 0
            )
            if ok:
                rung_chunk_paths[rung.label].append((chunk_idx, lane.output_path))
            else:
                rung_complete[rung.label] = False

    complete_rungs = []
    bitrate_by_label = {}
    audio_present = False
    audio_codec = ""
    for rung in result.rungs:
        rung_dir = os.path.join(output_dir, rung.label)
        if not rung_complete.get(rung.label, False):
            log.error(
                "Skipping rendition %s: one or more chunks failed to encode.",
                rung.label,
            )
            continue
        entries = sorted(rung_chunk_paths[rung.label], key=lambda t: t[0])
        if len(entries) != len(chunks):
            log.error(
                "Skipping rendition %s: only %d/%d chunks available.",
                rung.label, len(entries), len(chunks),
            )
            continue
        rendition_path = os.path.join(rung_dir, "rendition.mp4")
        if not _concat_rendition_chunks(
            rung.label, rung_dir, [p for _, p in entries],
            rendition_path, cfg.ffmpeg_path,
        ):
            continue
        if cfg.copy_audio:
            mux_source_audio(cfg, rendition_path)
        has_audio = probe_has_audio(cfg, rendition_path)
        if has_audio:
            audio_present = True
            if not audio_codec:
                info = probe_audio_info(cfg, rendition_path)
                audio_codec = audio_codec_string(
                    info.get("codec_name", ""), info.get("profile", ""),
                )
                if not audio_codec:
                    log.warning(
                        "Unknown audio codec %s — HLS master will not advertise "
                        "an audio codec.",
                        info.get("codec_name", "unknown"),
                    )
        if not _package_rung_hls(cfg.ffmpeg_path, rung_dir, has_audio=has_audio):
            continue
        br = probe_bitrate(cfg, rendition_path)
        if not br or br <= 0:
            br = rung.predicted_bitrate_kbps
        bitrate_by_label[rung.label] = br
        complete_rungs.append(rung)
        log.info("  Packaged %s → %s  (%.0f kbps)", rung.label, rendition_path, br)

    if complete_rungs:
        master = _write_encoded_hls_master(
            result, output_dir, complete_rungs, bitrate_by_label,
            audio_codec=audio_codec,
        )
        log.info("HLS master manifest → %s", master)
        mpd = _package_dash_manifest(
            cfg.ffmpeg_path, output_dir, complete_rungs, has_audio=audio_present,
        )
        if mpd:
            log.info("DASH manifest → %s", mpd)
        if len(complete_rungs) < len(result.rungs):
            log.warning(
                "Packaged %d/%d rungs into final manifests (incomplete rungs skipped).",
                len(complete_rungs), len(result.rungs),
            )
    else:
        log.error(
            "No complete rungs — final HLS/DASH manifests were not updated."
        )

    log.info("=== Ladder encoding complete ===")
