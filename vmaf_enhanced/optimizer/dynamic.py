"""Netflix-style per-shot dynamic optimizer (oracle mode)."""

import copy
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..models import (
    ChunkInfo,
    ChunkOptimResult,
    DynamicOptimizerConfig,
    DynamicOptimizerResult,
    EvalConfig,
)
from ..encoding.chunk import encode_chunk_final
from ..ffmpeg.probe import probe_bitrate, probe_frame_count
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
from .auto_quality import (
    Criterion,
    build_training_anchors,
    quality_result_to_point,
    resolve_crf_candidates,
    search_adaptive_crf,
    select_auto_point,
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
        reference and sweep encode input.  Stream-copy snaps to the nearest
        source keyframe at or before the logical boundary, so the clip may
        contain pre-roll frames from the previous shot plus trailing frames.
        The sweep encode keeps the full clip (pre-roll warms up the encoder),
        but sweep VMAF/PSNR/SSIM measurement trims both the reference and
        decoded branches to the logical chunk window
        [sweep_offset, sweep_offset + chunk.frame_count) so pre-roll cannot
        bias CRF selection.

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

    # Extract approximate stream-copy reference for quality sweep.
    # Boundary drift here is fine — sweep CRF selection is a relative comparison.
    if not split_chunk(cfg, chunk.start_time, chunk.end_time, sweep_ref):
        log.error("[Chunk %04d] Sweep reference extraction failed; skipping chunk.",
                  chunk.index)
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

    # Align sweep measurements to the logical chunk frames only.  Sweep
    # encodes still read the full stream-copy clip (pre-roll retained), but
    # both reference and distorted branches are measured on the chunk window.
    sweep_offset_frames = 0
    sweep_frame_count = None
    clip_frames = probe_frame_count(cfg, sweep_ref)
    if chunk.sweep_ref_start_frame is None:
        log.warning(
            "[Chunk %04d] Source keyframes unavailable; sweep VMAF will score the "
            "full sweep reference clip including any pre-roll.",
            chunk.index,
        )
    else:
        offset = max(0, chunk.start_frame - chunk.sweep_ref_start_frame)
        if clip_frames > 0 and clip_frames >= offset + chunk.frame_count:
            sweep_offset_frames = offset
            sweep_frame_count = chunk.frame_count
            log.info(
                "[Chunk %04d] Sweep VMAF window: frames %d–%d of %d-frame sweep ref",
                chunk.index, offset, offset + chunk.frame_count - 1, clip_frames,
            )
        else:
            log.warning(
                "[Chunk %04d] Sweep reference clip has %d frames, expected at least "
                "%d (offset %d + %d logical); measuring the full clip instead.",
                chunk.index, clip_frames, offset + chunk.frame_count,
                offset, chunk.frame_count,
            )

    auto_quality = bool(getattr(do_cfg, "auto_quality", False))
    criterion = Criterion(
        tail_percentile=float(getattr(do_cfg, "tail_percentile", 1.0)),
        tail_min_vmaf=float(getattr(do_cfg, "tail_min_vmaf", 95.0)),
        plateau_slope=float(getattr(do_cfg, "plateau_slope", 0.05)),
    )
    auto_search = auto_quality and getattr(do_cfg, "crf_search", "none") == "adaptive"
    hybrid_export = bool(
        auto_search and (do_cfg.export_training_data or do_cfg.training_sweep_only)
    )

    candidates = None
    if auto_quality:
        candidates = resolve_crf_candidates(
            cfg.crfs, getattr(do_cfg, "crf_range", (10, 44))
        )
        if not candidates:
            log.warning("[Chunk %04d] No CRF candidates for auto quality search.", chunk.index)

    auto_chosen = None
    selection = None
    if auto_search and candidates:
        log.info(
            "[Chunk %04d] Auto quality search: %d candidate CRFs (%d-%d), "
            "%s >= %.1f, plateau slope %.3f/CRF",
            chunk.index, len(candidates), candidates[0], candidates[-1],
            criterion.tail_field, criterion.tail_min_vmaf,
            criterion.plateau_slope,
        )
        anchors = None
        if hybrid_export:
            anchor_step = int(getattr(do_cfg, "training_anchor_step", 6) or 6)
            anchors = build_training_anchors(candidates, anchor_step)
            log.info(
                "[Chunk %04d] Auto quality + training export: probing %d training "
                "anchors (step %d) + adaptive refinement",
                chunk.index, len(anchors), anchor_step,
            )

        def _probe_probe_crfs(crf_subset):
            probe_cfg = copy.copy(chunk_cfg)
            probe_cfg.crfs = list(crf_subset)
            return run_pipeline(
                probe_cfg,
                logical_offset_frames=sweep_offset_frames,
                logical_frame_count=sweep_frame_count,
            )

        sweep, auto_chosen, info = search_adaptive_crf(
            candidates, _probe_probe_crfs, criterion, anchors=anchors
        )
        selection = info.get("selection")
        log.info(
            "[Chunk %04d] Auto search probed CRF %s in %d round(s)%s",
            chunk.index, info["probed_crfs"], info["rounds"],
            f" (failed {info['failed_crfs']})" if info["failed_crfs"] else "",
        )
    else:
        if auto_quality and candidates:
            chunk_cfg.crfs = list(candidates)
        sweep = run_pipeline(
            chunk_cfg,
            logical_offset_frames=sweep_offset_frames,
            logical_frame_count=sweep_frame_count,
        )

    if do_cfg.training_sweep_only:
        # 仅导出训练数据：跳过最优选择、最终编码、最终质量测量与拼接
        safe_remove(sweep_ref)
        return ChunkOptimResult(
            chunk=chunk,
            sweep_results=sweep,
            optimal=None,
            final_encoded_path="",
            bitrate_kbps=0.0,
        )

    if auto_quality:
        if selection is None and not auto_search:
            selection = select_auto_point(
                [quality_result_to_point(r) for r in sweep], criterion
            )
        if selection is not None:
            chosen_crf = int(selection.point["crf"])
            if auto_chosen is not None and auto_chosen.crf == chosen_crf:
                optimal = auto_chosen
            else:
                optimal = next((r for r in sweep if r.crf == chosen_crf), None)
            log.info(
                "[Chunk %04d] Auto target → CRF %d  effective_target=%.2f  "
                "%s=%.2f  reason=%s%s",
                chunk.index, chosen_crf, selection.effective_target,
                criterion.tail_field, selection.tail_value,
                selection.reason,
                "" if selection.met_floor else " (below floor)",
            )
        else:
            optimal = None
            log.warning(
                "[Chunk %04d] Auto quality could not select a CRF "
                "(no per-frame VMAF stats available); skipping target selection.",
                chunk.index,
            )
    else:
        optimal = select_optimal(sweep, do_cfg)

    if optimal:
        log.info("[Chunk %04d] Optimal → %s  VMAF=%s  BR=%.0f kbps",
                 chunk.index, optimal.label,
                 f"{optimal.vmaf:.2f}" if optimal.vmaf is not None else "N/A",
                 optimal.bitrate_kbps)

    # Final encode always reads from original source — frame-exact output
    final_path = encode_chunk_final(chunk, optimal, cfg, do_cfg)

    # Feature extraction and final quality measurement are submitted to the
    # post-process pool as soon as this chunk returns, so the chunk worker slot
    # is released immediately for the next chunk's sweep.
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
        )

    # Clean up temporary sweep reference (final encode no longer needs it)
    safe_remove(sweep_ref)

    return ChunkOptimResult(
        chunk=chunk,
        sweep_results=sweep,
        optimal=optimal,
        final_encoded_path=final_path,
        bitrate_kbps=probe_bitrate(cfg, final_path),
    )


def _post_process_thread_budget(cfg: EvalConfig, chunk_count: int) -> int:
    """Per-process thread budget for parallel final-VMAF measurements.

    Concurrency is bounded by the post-process worker count (chunks / cpu_count)
    and, when CUDA VMAF is active, by the --vmaf-cuda-jobs process gate.  Cores
    are divided across that effective concurrency; run_ffmpeg_metrics() then
    splits the budget decode-first so the two input decoders get the threads.
    """
    cpus = max(1, os.cpu_count() or 1)
    workers = min(max(1, int(chunk_count)), cpus)
    concurrent = workers
    if cfg.enable_vmaf and use_vmaf_cuda(cfg):
        concurrent = min(concurrent, max(1, int(getattr(cfg, "vmaf_cuda_jobs", 1) or 1)))
    return max(1, cpus // max(1, concurrent))


_REQUIRED_FEATURE_VALUES = ("si", "ti", "mean_luma", "luma_range")


def _reusable_features(features, chunk: ChunkInfo) -> dict | None:
    """Return stored features when they match this chunk's geometry, else None."""
    if not isinstance(features, dict):
        return None
    if features.get("chunk_index") != chunk.index:
        return None
    if features.get("frame_count") != chunk.frame_count:
        return None
    for key, expected in (
        ("start_time", chunk.start_time),
        ("end_time", chunk.end_time),
    ):
        val = features.get(key)
        if not isinstance(val, (int, float)) or abs(float(val) - expected) > 1e-3:
            return None
    for key in _REQUIRED_FEATURE_VALUES:
        if features.get(key) is None:
            return None
    return features


def _post_process_chunk(
    cr: ChunkOptimResult,
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
    thread_budget: int = 1,
    features_by_chunk: dict | None = None,
) -> None:
    """Extract training features and measure final chunk quality.

    Runs outside the sweep worker slot: all sweeps/final encodes have already
    completed, so each chunk gets its own parallel measurement process instead
    of delaying the next chunk's sweep.
    """
    chunk = cr.chunk

    # Feature extraction is only needed when oracle training records are being
    # exported.  Always use the exact logical chunk window from the original
    # source, matching learned-controller / ladder inference; reusing the
    # approximate sweep reference would include keyframe pre-roll from the
    # previous shot and bias training features.
    reused_features = _reusable_features(
        (features_by_chunk or {}).get(chunk.index), chunk
    )
    if reused_features is not None:
        cr.features = dict(reused_features)
    elif do_cfg.export_training_data and (cr.final_encoded_path or cr.sweep_results):
        try:
            cr.features = extract_shot_features(chunk, cfg)
        except Exception:
            log.exception("[Chunk %04d] Feature extraction failed", chunk.index)
            cr.features = {"chunk_index": chunk.index}

    if not cr.final_encoded_path or not os.path.exists(cr.final_encoded_path):
        return
    if not (cfg.enable_vmaf or cfg.enable_psnr or cfg.enable_ssim):
        return

    # Compare the frame-exact final encode against the matching frame range
    # decoded from the original source (ref_frame_range aligns frame-exactly;
    # the stream-copy sweep reference starts at an earlier keyframe).
    vmaf_json = os.path.join(do_cfg.chunk_dir, f"chunk_{chunk.index:04d}_final_vmaf.json")
    try:
        final_metrics = run_ffmpeg_metrics(
            cfg, cr.final_encoded_path, vmaf_json,
            reference_override=cfg.reference,
            ref_frame_range=(chunk.start_frame, chunk.end_frame),
            thread_budget=thread_budget,
        )
        cr.vmaf = final_metrics.get("vmaf")
        cr.psnr = final_metrics.get("psnr")
    except Exception:
        log.exception("[Chunk %04d] Final quality measurement failed", chunk.index)


def _post_process_plan(cfg: EvalConfig, chunk_count: int) -> tuple[int, int]:
    """Return (worker_count, per-process thread budget) for post-processing."""
    workers = min(max(1, int(chunk_count)), max(1, os.cpu_count() or 1))
    return workers, _post_process_thread_budget(cfg, chunk_count)


def run_dynamic_optimizer(
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
    chunks: list | None = None,
    features_by_chunk: dict | None = None,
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
    if chunks is None:
        log.info("=== Dynamic Optimizer: Shot Detection (%s) ===", do_cfg.detector)
    # Shot detection + keyframes are resolved by the shared chunk helper.

    # ── 1b. Source keyframe positions (frame indices) ─────────────────────────
    # Logical shot boundaries are kept in frame-index space and are NOT snapped
    # to keyframes.  Instead, context_start_frame() (called inside build_chunks)
    # snaps the encoder preroll window to the nearest source keyframe, giving the
    # encoder's lookahead the benefit of a clean I-frame start without shifting
    # the logical chunk boundaries at all.

    # ── 2. Build chunks (frame-exact, no extraction) ──────────────────────────
    if chunks is None:
        chunks = prepare_chunks(cfg, do_cfg)
        log.info("=== Dynamic Optimizer: %d chunks ready (parallel_jobs=%d) ===",
                 len(chunks), cfg.parallel_jobs)
    else:
        chunks = list(chunks)
        log.info("=== Dynamic Optimizer: reusing %d stored chunks (parallel_jobs=%d) ===",
                 len(chunks), cfg.parallel_jobs)

    # ── 3. Parallel per-chunk sweep + final encode ────────────────────────────
    # Each chunk's encode sweep and VMAF measurement are independent.
    # Longest chunks are submitted first (LPT order) so the tail of the run is
    # a short chunk instead of a long sweep + final encode.
    # Post-processing (features + final VMAF) is submitted as each chunk
    # finishes instead of after all sweeps, so it overlaps the remaining sweeps;
    # cuda_vmaf_jobs bounds the extra GPU measurement concurrency.
    ordered_chunks = sorted(chunks, key=lambda c: c.frame_count, reverse=True)
    post_workers, post_budget = _post_process_plan(cfg, len(ordered_chunks))
    log.info(
        "Post-processing %d chunks as they complete (features + final VMAF, "
        "%d parallel workers, thread budget %d/process) …",
        len(ordered_chunks), post_workers, post_budget,
    )
    chunk_results: list[ChunkOptimResult] = []
    with ThreadPoolExecutor(max_workers=max(1, cfg.parallel_jobs)) as executor, \
            ThreadPoolExecutor(max_workers=post_workers,
                               thread_name_prefix="post-chunk") as post_executor:
        futures = {
            executor.submit(_process_chunk, chunk, cfg, do_cfg): chunk
            for chunk in ordered_chunks
        }
        post_futures = {}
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
                post_futures[post_executor.submit(
                    _post_process_chunk, cr, cfg, do_cfg, post_budget,
                    features_by_chunk,
                )] = cr

        # ── 3b. Drain post-processing tasks (pool closes after these finish) ──
        for future in as_completed(post_futures):
            cr = post_futures[future]
            try:
                future.result()
            except Exception:
                log.exception("[Chunk %04d] Post-processing failed", cr.chunk.index)

    chunk_results.sort(key=lambda cr: cr.chunk.index)

    if do_cfg.training_sweep_only:
        # 仅导出训练数据：没有最终编码，无需聚合指标或拼接成片
        agg = {"vmaf": None, "psnr": None, "bitrate_kbps": 0.0}
        final_path = ""
    else:
        # ── 4. Aggregate metrics (frame-count weighted) ───────────────────────
        agg = aggregate_metrics_do(chunk_results)
        log.info("Aggregate  VMAF=%.2f  PSNR=%s  BR=%.0f kbps",
                 agg["vmaf"] or 0.0,
                 f"{agg['psnr']:.2f}" if agg["psnr"] else "N/A",
                 agg["bitrate_kbps"])

        # ── 5. Concatenate final chunks ───────────────────────────────────────
        final_path = assemble_final_chunks(cfg, do_cfg, chunk_results)

    return DynamicOptimizerResult(
        chunk_results=chunk_results,
        aggregate_vmaf=agg["vmaf"],
        aggregate_psnr=agg["psnr"],
        aggregate_bitrate_kbps=agg["bitrate_kbps"],
        final_video_path=final_path,
    )
