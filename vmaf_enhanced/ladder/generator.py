"""Content-adaptive ABR ladder generation from a trained RD model."""

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..models import DynamicOptimizerConfig, EvalConfig
from ..ffmpeg.probe import probe_color_metadata
from ..metrics.runner import auto_configure_metrics
from ..source.chunks import prepare_chunks
from ..source.features import extract_shot_features
from ..source.validation import validate_source
from .manifests import (
    video_range_label,
    write_dash_manifest,
    write_hls_manifest,
    write_ladder_json,
)
from .models import (
    CRF_SCAN_RANGE,
    CRF_SCAN_STEP,
    DEFAULT_RESOLUTIONS,
    DEFAULT_VMAF_TARGETS,
    LadderResult,
    LadderRung,
)
from .selection import (
    convex_hull_rd,
    per_shot_crfs_for_rung,
    select_rungs_from_hull,
)
from .surface import predict_rung_stats, predict_surface

log = logging.getLogger(__name__)


class LadderGenerator:
    """
    Generates a content-adaptive ABR bitrate ladder from a trained RDCurveModel.

    The ladder is computed entirely from model predictions — no encoding is
    required for generation. The optional --encode flag runs the actual encodes
    after the ladder is defined.

    Workflow:
      1. Source validation and metadata probe
      2. Shot boundary detection (PySceneDetect or FFmpeg)
      3. Per-chunk content feature extraction (signalstats)
      4. RD surface prediction across resolutions × CRF values
      5. Pareto frontier selection — optimal operating points
      6. Rung selection — one point per VMAF target
      7. Per-shot CRF assignment per rung
      8. Manifest generation (HLS + DASH)
      9. Optional: encode all renditions
    """

    def __init__(self, model: "RDCurveModel"):
        self.model = model

    def generate(
        self,
        source_path:   str,
        output_dir:    str,
        resolutions:   list  = None,
        vmaf_targets:  list  = None,
        codec:         str   = "libx264",
        preset:        str   = "medium",
        ffmpeg_path:   str   = "ffmpeg",
        ffprobe_path:  str   = "ffprobe",
        scene_threshold: float = 27.0,
        detector:      str   = "pyscenedetect",
        min_chunk_s:   float = 2.0,
        vmaf_accel:    str   = "auto",
        parallel_jobs: int   = 1,
    ) -> LadderResult:
        """
        Generate a content-adaptive ladder for source_path.

        Parameters
        ----------
        source_path   : Path to the source video (high-quality master).
        output_dir    : Directory for ladder JSON and manifests.
        resolutions   : List of height values e.g. [360, 540, 720, 1080].
                        Defaults to DEFAULT_RESOLUTIONS.
        vmaf_targets  : VMAF quality levels for ladder rungs.
                        Defaults to DEFAULT_VMAF_TARGETS.
        codec         : Encoding codec for manifest generation.
        preset        : Encoder preset.
        ffmpeg_path   : Path to ffmpeg binary.
        ffprobe_path  : Path to ffprobe binary.
        scene_threshold: PySceneDetect ContentDetector threshold.
        detector      : 'pyscenedetect' or 'ffmpeg'.
        min_chunk_s   : Minimum chunk duration in seconds.

        Returns a LadderResult with rungs sorted by bitrate ascending.
        """
        t_start = time.time()
        resolutions  = resolutions  or DEFAULT_RESOLUTIONS
        vmaf_targets = vmaf_targets or DEFAULT_VMAF_TARGETS
        os.makedirs(output_dir, exist_ok=True)

        # ── 1. Source validation ──────────────────────────────────────────────
        log.info("=== Ladder Generator ===")
        log.info("Source    : %s", source_path)
        log.info("Resolutions: %s", resolutions)
        log.info("VMAF targets: %s", vmaf_targets)

        validation = validate_source(source_path, ffprobe_path=ffprobe_path)
        validation.print_report()
        if not validation.ok:
            raise ValueError(f"Source validation failed: {validation.errors}")

        # ── 2. Probe source metadata ──────────────────────────────────────────
        cfg = EvalConfig(reference=source_path)
        cfg.ffmpeg_path  = ffmpeg_path
        cfg.ffprobe_path = ffprobe_path
        cfg.codec        = codec
        cfg.preset       = preset
        cfg.output_dir   = output_dir
        cfg.vmaf_accel   = vmaf_accel
        cfg.parallel_jobs = max(1, int(parallel_jobs or 1))

        cfg.color_meta = probe_color_metadata(cfg)
        auto_configure_metrics(cfg)
        meta = cfg.color_meta or {}
        source_height = int(meta.get("height") or 1080)
        source_width  = int(meta.get("width")  or 1920)
        source_fps    = float(meta.get("fps")   or 24.0)
        duration_s    = float(meta.get("total_frames") or 0) / source_fps if source_fps else 0.0
        source_codec  = meta.get("source_codec") or "unknown"

        log.info(
            "Source metadata: %dx%d  %.3g fps  %.1fs  codec=%s",
            source_width, source_height, source_fps, duration_s, source_codec,
        )

        # Filter out resolutions larger than the source — no upscale benefit
        resolutions = [r for r in resolutions if r <= source_height]
        if not resolutions:
            resolutions = [source_height]
            log.warning("All requested resolutions exceed source height %dpx — "
                        "using source resolution only.", source_height)

        # ── 3. Shot boundary detection + chunk extraction ─────────────────────
        log.info("=== Shot Detection ===")
        do_cfg = DynamicOptimizerConfig(
            scene_threshold      = scene_threshold,
            min_chunk_duration   = min_chunk_s,
            detector             = detector,
            chunk_dir            = os.path.join(output_dir, "chunks"),
        )
        chunks = prepare_chunks(cfg, do_cfg)
        log.info("  %d chunks detected", len(chunks))

        # ── 4. Per-chunk feature extraction ───────────────────────────────────
        log.info("=== Feature Extraction (%d chunks, jobs=%d) ===",
                 len(chunks), cfg.parallel_jobs)
        feats_by_index = {}
        with ThreadPoolExecutor(max_workers=cfg.parallel_jobs) as executor:
            futures = {
                executor.submit(extract_shot_features, chunk, cfg): chunk
                for chunk in chunks
            }
            done = 0
            for future in as_completed(futures):
                chunk = futures[future]
                try:
                    feats_by_index[chunk.index] = future.result()
                except Exception as exc:
                    log.exception(
                        "[Chunk %04d] Feature extraction failed: %s", chunk.index, exc,
                    )
                    feats_by_index[chunk.index] = {
                        "chunk_index": chunk.index,
                        "start_time":  round(chunk.start_time, 4),
                        "end_time":    round(chunk.end_time, 4),
                        "duration":    round(chunk.duration, 4),
                        "frame_count": chunk.frame_count,
                        "si": None, "ti": None, "mean_luma": None, "luma_range": None,
                    }
                done += 1
                if done % 10 == 0:
                    log.info("  Extracted features for %d / %d chunks", done, len(chunks))
        chunk_features = [feats_by_index[c.index] for c in chunks]

        log.info("  Feature extraction complete")

        # ── 5. RD surface prediction ──────────────────────────────────────────
        log.info("=== RD Surface Prediction ===")
        log.info(
            "  Scanning %d resolutions × %d CRF values × %d chunks",
            len(resolutions),
            len(range(CRF_SCAN_RANGE[0], CRF_SCAN_RANGE[1] + 1, CRF_SCAN_STEP)),
            len(chunks),
        )
        surface = predict_surface(
            chunks        = chunks,
            features      = chunk_features,
            model         = self.model,
            resolutions   = resolutions,
            source_height = source_height,
            source_width  = source_width,
        )
        log.info("  Surface has %d operating points", len(surface))

        # ── 6. Pareto frontier selection ──────────────────────────────────────
        log.info("=== Pareto Frontier Selection ===")
        hull = convex_hull_rd(surface)
        log.info("  Pareto frontier: %d operating points", len(hull))

        for pt in hull:
            log.info(
                "  Frontier point: %dp  CRF=%d  VMAF=%.1f  %.0f kbps",
                pt.resolution_height, pt.crf, pt.vmaf, pt.bitrate_kbps,
            )

        # ── 7. Rung selection from frontier ───────────────────────────────────
        log.info("=== Ladder Rung Selection ===")
        rung_selections = select_rungs_from_hull(hull, vmaf_targets)

        rungs = []
        for vmaf_target, hull_pt in rung_selections:
            # Per-shot CRF assignments for this rung
            per_chunk = per_shot_crfs_for_rung(
                chunks            = chunks,
                features          = chunk_features,
                model             = self.model,
                vmaf_target       = vmaf_target,
                resolution_height = hull_pt.resolution_height,
                source_height     = source_height,
            )

            # Predicted quality/rate must reflect the per-shot CRFs that will
            # actually be encoded, not the uniform-CRF frontier point.
            pred_vmaf, pred_rate = predict_rung_stats(
                chunks            = chunks,
                features          = chunk_features,
                model             = self.model,
                per_chunk_crfs    = per_chunk,
                resolution_height = hull_pt.resolution_height,
                source_height     = source_height,
            )
            if pred_vmaf is None or pred_rate is None:
                pred_vmaf, pred_rate = hull_pt.vmaf, hull_pt.bitrate_kbps

            rung = LadderRung(
                resolution_height     = hull_pt.resolution_height,
                resolution_width      = hull_pt.resolution_width,
                vmaf_target           = vmaf_target,
                predicted_vmaf        = pred_vmaf,
                predicted_bitrate_kbps= pred_rate,
                per_chunk_crfs        = per_chunk,
            )
            rungs.append(rung)
            log.info(
                "  Rung: %s  VMAF target=%.1f  pred VMAF=%.1f  pred rate=%.0f kbps",
                rung.label, vmaf_target, rung.predicted_vmaf, rung.predicted_bitrate_kbps,
            )

        # Sort rungs by bitrate ascending (low quality → high quality)
        rungs.sort(key=lambda r: r.predicted_bitrate_kbps)

        result = LadderResult(
            source_path        = os.path.abspath(source_path),
            rungs              = rungs,
            source_width       = source_width,
            source_height      = source_height,
            source_fps         = source_fps,
            source_codec       = source_codec,
            encoding_codec     = codec,
            video_range        = video_range_label(meta),
            duration_s         = duration_s,
            chunk_count        = len(chunks),
            generation_time_s  = time.time() - t_start,
            chunks             = chunks,
            color_meta         = dict(meta),
        )

        # ── 8. Write outputs ──────────────────────────────────────────────────
        write_ladder_json(result, output_dir)
        write_hls_manifest(result, output_dir)
        write_dash_manifest(result, output_dir)

        log.info(
            "=== Ladder complete: %d rungs in %.1fs ===",
            len(rungs), result.generation_time_s,
        )
        return result
