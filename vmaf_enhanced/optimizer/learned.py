"""Learned-controller encoding pipeline (predict mode)."""

import copy
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from ..models import (
    ChunkInfo,
    ChunkOptimResult,
    DynamicOptimizerConfig,
    DynamicOptimizerResult,
    EvalConfig,
    QualityResult,
)
from ..encoding.chunk import encode_chunk_final
from ..ffmpeg.probe import probe_bitrate
from ..metrics.runner import run_ffmpeg_metrics
from ..source.chunks import prepare_chunks
from ..source.features import extract_shot_features
from .budget import TitleBudgetAllocator
from .common import (
    aggregate_metrics_do,
    assemble_final_chunks,
    init_run_config,
    setup_run_dirs,
)
from .model import DEFAULT_CRF, RDCurveModel, tail_gap_field

log = logging.getLogger(__name__)


def _process_learned_chunk(
    chunk: ChunkInfo,
    feats: dict,
    crf_val: int,
    model: "RDCurveModel",
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
    effective_target: Optional[float] = None,
) -> ChunkOptimResult:
    """Encode one chunk at its predicted CRF and measure frame-exact quality."""
    pred_vmaf = model.predict_vmaf(feats, crf_val)

    predicted_optimal = QualityResult(
        label=f"crf{crf_val}",
        bitrate_kbps=model.predict_rate_kbps(feats, crf_val) or 0.0,
        crf=crf_val,
        vmaf=effective_target,
    )

    log.info(
        "[Chunk %04d] Encoding at predicted CRF %d  (predicted VMAF %.1f)",
        chunk.index, crf_val, pred_vmaf if pred_vmaf is not None else 0.0,
    )
    final_path = encode_chunk_final(chunk, predicted_optimal, cfg, do_cfg)

    vmaf_json = os.path.join(
        do_cfg.chunk_dir, f"chunk_{chunk.index:04d}_final_vmaf.json"
    )
    final_metrics: dict = {}
    if final_path and (cfg.enable_vmaf or cfg.enable_psnr or cfg.enable_ssim):
        chunk_cfg = copy.deepcopy(cfg)
        chunk_cfg.hdr_vmaf_normalise = cfg.hdr_vmaf_normalise
        chunk_cfg.hdr_vmaf_normalise_locked = True
        final_metrics = run_ffmpeg_metrics(
            chunk_cfg, final_path, vmaf_json,
            reference_override=cfg.reference,
            ref_frame_range=(chunk.start_frame, chunk.end_frame),
        )

    actual_vmaf = final_metrics.get("vmaf")
    actual_br = probe_bitrate(cfg, final_path) if final_path else 0.0

    if actual_vmaf is not None and pred_vmaf is not None:
        err = actual_vmaf - pred_vmaf
        log.info(
            "[Chunk %04d] Done  CRF=%d  pred_VMAF=%.2f  actual_VMAF=%.2f  "
            "error=%+.2f  BR=%.0f kbps",
            chunk.index, crf_val, pred_vmaf, actual_vmaf, err, actual_br,
        )
    else:
        log.info(
            "[Chunk %04d] Done  CRF=%d  actual_VMAF=%s  BR=%.0f kbps",
            chunk.index, crf_val,
            f"{actual_vmaf:.2f}" if actual_vmaf is not None else "N/A",
            actual_br,
        )

    return ChunkOptimResult(
        chunk=chunk,
        sweep_results=[],            # no sweep in predict mode
        optimal=predicted_optimal,
        final_encoded_path=final_path,
        vmaf=actual_vmaf,
        psnr=final_metrics.get("psnr"),
        bitrate_kbps=actual_br,
        features=feats,
        predicted_vmaf=pred_vmaf,
    )


def run_learned_controller(
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
    model: RDCurveModel,
    budget_kbps: Optional[float] = None,
) -> DynamicOptimizerResult:
    """
    Production-mode encoding pipeline driven by a trained RDCurveModel.

    Replaces the exhaustive per-chunk CRF sweep with two cheap passes:
      1. Shot boundary detection + chunk extraction  (same as oracle mode)
      2. FFmpeg signalstats feature extraction       (no encode — ~3–10× real-time)
      3a. TitleBudgetAllocator  (if budget_kbps is set — hierarchical, rate-constrained)
      3b. RDCurveModel.predict_crf()  (per-chunk VMAF-target prediction)
      4. One final encode per chunk at the predicted CRF
      5. VMAF measurement + metric aggregation + concat

    Speed vs oracle:  O(1) encode per chunk vs O(|crf_sweep|) encodes per chunk.
    For a typical 6-point CRF sweep this is a 6× wall-clock speedup on the encode
    phase, plus elimination of the sweep VMAF measurements.

    Quality vs oracle:  The model's prediction error adds ±1–2 CRF points of
    noise (for in-distribution content) — negligible in practice and improving
    with more training data.
    """
    setup_run_dirs(cfg, do_cfg)
    init_run_config(cfg)

    # ── 1. Shot detection + keyframe positions ────────────────────────────────
    log.info("=== Learned Controller: Shot Detection (%s) ===", do_cfg.detector)
    log.info("Reading source keyframe positions …")

    # ── 2. Build chunks (frame-exact, no extraction) ──────────────────────────
    chunks = prepare_chunks(cfg, do_cfg)
    log.info("=== Learned Controller: %d chunks ready ===", len(chunks))

    # ── 3. Cheap feature extraction (no encode) ───────────────────────────────
    log.info("Extracting shot features (signalstats) …")
    feats_by_index: dict = {}
    with ThreadPoolExecutor(max_workers=max(1, cfg.parallel_jobs)) as executor:
        feature_futures = {
            executor.submit(extract_shot_features, chunk, cfg): chunk
            for chunk in chunks
        }
        for future in as_completed(feature_futures):
            chunk = feature_futures[future]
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
    chunk_features: list[dict] = [feats_by_index[c.index] for c in chunks]
    for chunk, feats in zip(chunks, chunk_features):
        log.info(
            "  [Chunk %04d] SI=%.1f  TI=%.1f  luma=%.1f  dur=%.2fs",
            chunk.index,
            feats.get("si") or 0.0,
            feats.get("ti") or 0.0,
            feats.get("mean_luma") or 0.0,
            chunk.duration,
        )

    # ── 4. CRF assignment: budget allocator or per-chunk VMAF-target ──────────
    auto_quality = bool(getattr(do_cfg, "auto_quality", False))
    tail_percentile = float(getattr(do_cfg, "tail_percentile", 1.0))
    effective_targets: dict[int, Optional[float]] = {}
    if budget_kbps is not None:
        if auto_quality:
            raise ValueError(
                "--auto-quality cannot be combined with budget allocation "
                "(--bit-budget-kbps)"
            )
        log.info("=== Title Budget Allocator: target %.0f kbps ===", budget_kbps)
        allocator = TitleBudgetAllocator()
        crf_assignments = allocator.allocate(
            chunks, chunk_features, model, budget_kbps
        )
    else:
        fallback_crf = cfg.crfs[0] if cfg.crfs else DEFAULT_CRF
        crf_assignments = {}
        crf_range = (
            tuple(getattr(do_cfg, "crf_range", (12, 45)))
            if auto_quality else (12, 45)
        )
        tail_label = (
            "min" if abs(tail_percentile) < 1e-9 else "P%g" % tail_percentile
        )
        for chunk, feats in zip(chunks, chunk_features):
            target = do_cfg.vmaf_target
            effective_target = None
            if auto_quality:
                effective_target = model.predict_effective_target(
                    feats, do_cfg.tail_min_vmaf, tail_percentile
                )
                if effective_target is None:
                    raise ValueError(
                        "Model lacks tail-gap weights for %s; re-train the model "
                        "with training data containing per-frame percentile stats."
                        % tail_gap_field(tail_percentile)
                    )
                target = effective_target
            predicted = model.predict_crf(feats, target, crf_range=crf_range)
            crf_val = predicted if predicted is not None else fallback_crf
            crf_assignments[chunk.index] = crf_val
            effective_targets[chunk.index] = effective_target
            if auto_quality:
                gap = effective_target - float(do_cfg.tail_min_vmaf)
                log.info(
                    "  [Chunk %04d] Tail gap %.2f (%s floor %.1f) → effective "
                    "target %.2f → predicted CRF %d",
                    chunk.index, gap, tail_label, do_cfg.tail_min_vmaf,
                    effective_target, crf_val,
                )
            else:
                log.info(
                    "  [Chunk %04d] Predicted CRF %d  (target VMAF %.1f)",
                    chunk.index, crf_val, do_cfg.vmaf_target,
                )

    # ── 5. One encode per chunk at the predicted CRF ──────────────────────────
    chunk_results: list[ChunkOptimResult] = []
    with ThreadPoolExecutor(max_workers=max(1, cfg.parallel_jobs)) as executor:
        futures = {
            executor.submit(
                _process_learned_chunk,
                chunk,
                feats,
                crf_assignments.get(chunk.index, DEFAULT_CRF),
                model,
                cfg,
                do_cfg,
                effective_target=effective_targets.get(chunk.index),
            ): chunk
            for chunk, feats in zip(chunks, chunk_features)
        }
        for future in as_completed(futures):
            failed_chunk = futures[future]
            try:
                cr = future.result()
            except Exception as exc:
                log.exception(
                    "[Chunk %04d] Learned-controller encode failed: %s",
                    failed_chunk.index, exc,
                )
                cr = ChunkOptimResult(
                    chunk=failed_chunk,
                    final_encoded_path="",
                    bitrate_kbps=0.0,
                )
            chunk_results.append(cr)

    chunk_results.sort(key=lambda cr: cr.chunk.index)

    # Log aggregate prediction accuracy across all chunks
    pred_pairs = [
        (cr.predicted_vmaf, cr.vmaf)
        for cr in chunk_results
        if cr.predicted_vmaf is not None and cr.vmaf is not None
    ]
    if pred_pairs:
        import math as _math
        errs    = [a - p for p, a in pred_pairs]
        mae     = sum(abs(e) for e in errs) / len(errs)
        rmse    = _math.sqrt(sum(e * e for e in errs) / len(errs))
        pct_ok  = 100.0 * sum(1 for e in errs if abs(e) <= 2.0) / len(errs)
        log.info(
            "Prediction accuracy (n=%d)  MAE=%.2f  RMSE=%.2f  within±2VMAF=%.1f%%",
            len(errs), mae, rmse, pct_ok,
        )

    # ── 6. Aggregate metrics + concat ─────────────────────────────────────────
    agg = aggregate_metrics_do(chunk_results)
    log.info(
        "Aggregate  VMAF=%.2f  PSNR=%s  BR=%.0f kbps",
        agg["vmaf"] or 0.0,
        f"{agg['psnr']:.2f}" if agg["psnr"] else "N/A",
        agg["bitrate_kbps"],
    )

    final_path = assemble_final_chunks(cfg, do_cfg, chunk_results)

    return DynamicOptimizerResult(
        chunk_results=chunk_results,
        aggregate_vmaf=agg["vmaf"],
        aggregate_psnr=agg["psnr"],
        aggregate_bitrate_kbps=agg["bitrate_kbps"],
        final_video_path=final_path,
    )
