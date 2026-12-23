"""Netflix-style per-shot dynamic optimizer (oracle mode)."""

import copy
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..models import (
    ChunkInfo,
    ChunkOptimResult,
    DynamicOptimizerConfig,
    DynamicOptimizerResult,
    EvalConfig,
)
from ..encoding.chunk import encode_chunk_final
from ..ffmpeg.probe import probe_bitrate
from ..metrics.runner import run_ffmpeg_metrics
from ..metrics.vmaf import use_vmaf_cuda
from ..source.chunks import prepare_chunks, split_chunk
from ..source.features import extract_shot_features
from ..utils.fs import safe_remove
from .common import (
    aggregate_metrics_do,
    assemble_final_chunks,
    init_run_config,
    setup_run_dirs,
)
from .pipeline import run_pipeline, select_optimal

log = logging.getLogger(__name__)


def _process_chunk(
    chunk: ChunkInfo,
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
) -> ChunkOptimResult:
    """
    Full encode sweep + optimal selection + final encode for one chunk.
    Designed to be called concurrently from a ThreadPoolExecutor.

    Sweep reference extraction:
        A stream-copy clip is extracted here for use as the quality-sweep
        reference.  It is approximate (stream-copy snaps to the nearest source
        keyframe before the logical boundary), but that is acceptable because
        sweep VMAF scores are used only for relative CRF comparison within the
        same chunk.

    Final encode:
        encode_chunk_final() always reads from the original source and uses
        frame-count-based keyframe forcing (frames:N) so the output contains
        exactly chunk.frame_count frames regardless of any boundary drift.
    """
    sweep_dir  = os.path.join(do_cfg.chunk_dir, f"chunk_{chunk.index:04d}_sweep")
    sweep_ref  = os.path.join(do_cfg.chunk_dir, f"chunk_{chunk.index:04d}_ref.mp4")
    os.makedirs(sweep_dir, exist_ok=True)

    log.info("[Chunk %04d] Sweep  frames %d–%d  (%.3f–%.3f s  |  %d frames)",
             chunk.index, chunk.start_frame, chunk.end_frame - 1,
             chunk.start_time, chunk.end_time, chunk.frame_count)

    # Feature extraction is only needed when oracle training records are going
    # to be exported; skip those two CPU passes otherwise to avoid contention.
    features_holder: dict = {}

    def _extract_features_worker() -> None:
        try:
            features_holder["features"] = extract_shot_features(chunk, cfg)
        except Exception:
            log.exception("[Chunk %04d] Feature extraction failed", chunk.index)

    features_thread = None
    if do_cfg.export_training_data:
        features_thread = threading.Thread(
            target=_extract_features_worker, daemon=True,
            name=f"chunk-features-{chunk.index:04d}",
        )
        features_thread.start()

    # Extract approximate stream-copy reference for quality sweep.
    # Boundary drift here is fine — sweep CRF selection is a relative comparison.
    if not split_chunk(cfg, chunk.start_time, chunk.end_time, sweep_ref):
        log.error("[Chunk %04d] Sweep reference extraction failed; skipping chunk.",
                  chunk.index)
        if features_thread is not None:
            features_thread.join()
        safe_remove(sweep_ref)
        return ChunkOptimResult(chunk=chunk, final_encoded_path="", bitrate_kbps=0.0)

    chunk_cfg = copy.deepcopy(cfg)
    chunk_cfg.reference    = sweep_ref
    chunk_cfg.output_dir   = sweep_dir
    chunk_cfg.keep_encoded = False
    # Outer pool parallelises chunks; keep the outer job count as the CPU
    # thread-budget divisor (run_pipeline itself does not spawn workers).
    chunk_cfg.parallel_jobs = max(1, int(cfg.parallel_jobs or 1))

    # Propagate HDR settings explicitly — stream-copy chunk files often drop
    # color_trc metadata so auto_configure_metrics would fail to re-detect HDR.
    # Lock the normalise flag so it isn't overridden by the per-chunk probe.
    chunk_cfg.hdr_vmaf_normalise        = cfg.hdr_vmaf_normalise
    chunk_cfg.hdr_vmaf_normalise_locked = True   # prevent re-probe from clearing it
    chunk_cfg.color_meta                = cfg.color_meta  # reuse parent probe result

    # Feature extraction overlaps the sweep; join before using the result.
    sweep = run_pipeline(chunk_cfg)
    if features_thread is not None:
        features_thread.join()
    features = features_holder.get("features") or (
        {"chunk_index": chunk.index} if do_cfg.export_training_data else {}
    )
    optimal = select_optimal(sweep, do_cfg)

    if optimal:
        log.info("[Chunk %04d] Optimal → %s  VMAF=%s  BR=%.0f kbps",
                 chunk.index, optimal.label,
                 f"{optimal.vmaf:.2f}" if optimal.vmaf is not None else "N/A",
                 optimal.bitrate_kbps)

    # Final encode always reads from original source — frame-exact output
    final_path = encode_chunk_final(chunk, optimal, cfg, do_cfg)

    if not final_path or not os.path.exists(final_path):
        log.error("[Chunk %04d] Final encode failed; skipping metrics for this chunk.",
                  chunk.index)
        safe_remove(sweep_ref)
        return ChunkOptimResult(
            chunk=chunk,
            sweep_results=sweep,
            optimal=optimal,
            final_encoded_path="",
            vmaf=None,
            psnr=None,
            bitrate_kbps=0.0,
            features=features,
        )

    # Quality measurement: compare the frame-exact final encode against the
    # matching frame range decoded from the original source.  chunk_cfg.reference
    # is the keyframe-snapped stream-copy sweep ref (starts earlier than the
    # logical chunk boundary), so it cannot be used as the final-quality
    # reference — ref_frame_range aligns the original source frame-exactly.
    vmaf_json = os.path.join(do_cfg.chunk_dir, f"chunk_{chunk.index:04d}_final_vmaf.json")
    final_metrics: dict = {}
    if cfg.enable_vmaf or cfg.enable_psnr or cfg.enable_ssim:
        final_metrics = run_ffmpeg_metrics(
            chunk_cfg, final_path, vmaf_json,
            reference_override=cfg.reference,
            ref_frame_range=(chunk.start_frame, chunk.end_frame),
        )

    # Clean up temporary sweep reference (final encode no longer needs it)
    safe_remove(sweep_ref)

    return ChunkOptimResult(
        chunk=chunk,
        sweep_results=sweep,
        optimal=optimal,
        final_encoded_path=final_path,
        vmaf=final_metrics.get("vmaf"),
        psnr=final_metrics.get("psnr"),
        bitrate_kbps=probe_bitrate(cfg, final_path),
        features=features,
    )


def run_dynamic_optimizer(
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
) -> DynamicOptimizerResult:
    """
    Netflix-style per-shot adaptive encoding pipeline.

    Architecture: parallel chunks → merge VMAF data (no full-video reconstruction)
      1. Shot boundary detection (FFmpeg or PySceneDetect)
      2. Chunk extraction at boundaries (stream copy, min_chunk_duration merging)
      3. Parallel per-chunk encode sweep + optimal selection + final encode
         - Each chunk is independently evaluated against its own reference slice
         - VMAF measured per-chunk; no dependency between chunks
      4. Frame-count-weighted metric aggregation
      5. FFmpeg concat demuxer assembly (stream copy, no re-encode)
    """
    setup_run_dirs(cfg, do_cfg)
    init_run_config(cfg)
    if cfg.parallel_jobs > 1 and use_vmaf_cuda(cfg):
        gate_limit = max(1, cfg.vmaf_cuda_jobs)
        log.info(
            "VMAF CUDA gate: max %d concurrent measurement process(es) (--jobs=%d).",
            gate_limit, cfg.parallel_jobs,
        )
        if gate_limit < cfg.parallel_jobs:
            log.warning(
                "VMAF CUDA gate (%d) < --jobs (%d): in-loop CUDA sweeps are bound "
                "to the encode command, so chunk sweeps will serialize on the gate. "
                "Raise --vmaf-cuda-jobs (VRAM permitting) or use --vmaf-accel cpu "
                "for full CPU parallelism.",
                gate_limit, cfg.parallel_jobs,
            )

    # ── 1. Shot boundary detection ────────────────────────────────────────────
    log.info("=== Dynamic Optimizer: Shot Detection (%s) ===", do_cfg.detector)
    # Shot detection + keyframes are resolved by the shared chunk helper.

    # ── 1b. Source keyframe positions (frame indices) ─────────────────────────
    # Logical shot boundaries are kept in frame-index space and are NOT snapped
    # to keyframes.  Instead, context_start_frame() (called inside build_chunks)
    # snaps the encoder preroll window to the nearest source keyframe, giving the
    # encoder's lookahead the benefit of a clean I-frame start without shifting
    # the logical chunk boundaries at all.

    # ── 2. Build chunks (frame-exact, no extraction) ──────────────────────────
    chunks = prepare_chunks(cfg, do_cfg)
    log.info("=== Dynamic Optimizer: %d chunks ready (parallel_jobs=%d) ===",
             len(chunks), cfg.parallel_jobs)

    # ── 3. Parallel per-chunk sweep + final encode ────────────────────────────
    # Each chunk's encode sweep and VMAF measurement are independent.
    # Aggregation happens after all futures complete — no reconstruction step needed.
    chunk_results: list[ChunkOptimResult] = []
    with ThreadPoolExecutor(max_workers=max(1, cfg.parallel_jobs)) as executor:
        futures = {
            executor.submit(_process_chunk, chunk, cfg, do_cfg): chunk
            for chunk in chunks
        }
        for future in as_completed(futures):
            failed_chunk = futures[future]
            try:
                cr = future.result()
            except Exception as exc:
                log.exception(
                    "[Chunk %04d] Unhandled error: %s", failed_chunk.index, exc,
                )
                cr = ChunkOptimResult(
                    chunk=failed_chunk,
                    final_encoded_path="",
                    bitrate_kbps=0.0,
                )
            if cr is not None:
                chunk_results.append(cr)

    chunk_results.sort(key=lambda cr: cr.chunk.index)

    # ── 4. Aggregate metrics (frame-count weighted) ───────────────────────────
    agg = aggregate_metrics_do(chunk_results)
    log.info("Aggregate  VMAF=%.2f  PSNR=%s  BR=%.0f kbps",
             agg["vmaf"] or 0.0,
             f"{agg['psnr']:.2f}" if agg["psnr"] else "N/A",
             agg["bitrate_kbps"])

    # ── 5. Concatenate final chunks ───────────────────────────────────────────
    final_path = assemble_final_chunks(cfg, do_cfg, chunk_results)

    return DynamicOptimizerResult(
        chunk_results=chunk_results,
        aggregate_vmaf=agg["vmaf"],
        aggregate_psnr=agg["psnr"],
        aggregate_bitrate_kbps=agg["bitrate_kbps"],
        final_video_path=final_path,
    )
