"""RD surface prediction across resolutions and CRF values."""

import logging

from .models import (
    CRF_SCAN_RANGE,
    CRF_SCAN_STEP,
    RESOLUTION_PROFILES,
    SurfacePoint,
)

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

log = logging.getLogger(__name__)


def rendition_dimensions(
    target_height: int,
    source_width: int,
    source_height: int,
) -> tuple:
    """
    Return (width, height) for a ladder rendition, preserving the source aspect
    ratio (width rounded to an even pixel count) so non-16:9 sources are never
    stretched.  16:9 sources still resolve to the standard profile dimensions.
    """
    if source_width > 0 and source_height > 0:
        width = int(round((source_width * target_height / source_height) / 2.0)) * 2
        width = max(2, width)
        if target_height <= source_height:
            width = min(width, source_width - (source_width % 2) or source_width)
        return width, target_height
    return RESOLUTION_PROFILES.get(target_height, (target_height * 16 // 9, target_height))


def scale_rd_for_resolution(
    vmaf_native: float,
    rate_native: float,
    scale: float,
    si_norm: float,
) -> tuple:
    """Apply the resolution-scaling heuristic shared by surface and rung prediction."""
    if scale < 1.0:
        vmaf_delta = -12.0 * (1.0 - scale ** 2) * (0.5 + si_norm)
        vmaf_scaled = max(0.0, min(100.0, vmaf_native + vmaf_delta))
        rate_scaled = rate_native * (scale ** 1.5)
    else:
        vmaf_scaled = vmaf_native
        rate_scaled = rate_native
    return vmaf_scaled, rate_scaled


def predict_surface(
    chunks:         list,       # list[ChunkInfo]
    features:       list,       # list[dict] parallel to chunks
    model:          "RDCurveModel",
    resolutions:    list,       # list of height ints
    crf_range:      tuple = CRF_SCAN_RANGE,
    crf_step:       int   = CRF_SCAN_STEP,
    source_height:  int   = 1080,
    source_width:   int   = 0,
) -> list:
    """
    Predict the full (resolution, CRF) → (VMAF, bitrate) surface for a title.

    Resolution scaling affects both quality and bitrate. The model was trained
    on a specific resolution (typically the source resolution). For other
    resolutions we apply a content-aware scaling heuristic:

      VMAF penalty  — quality drops at lower resolutions because upscaling for
                      display reintroduces blur. Empirically modelled as a
                      function of the resolution ratio and content SI:
                        Δvmaf ≈ -k_vmaf · (1 - scale_ratio²) · (1 + SI_norm)

      Bitrate credit — lower resolution requires fewer bits for equivalent
                       block prediction quality:
                        rate_scaled ≈ rate_native · scale_ratio^1.5

    These are heuristic approximations. The correct approach is to train
    resolution-specific RD models, which requires oracle data at each resolution.
    The scaling heuristic is accurate enough for ladder rung selection but should
    be validated against actual encodes for production use.

    Returns a list of SurfacePoint objects.
    """
    if not HAS_NUMPY:
        raise RuntimeError("numpy required for surface prediction. pip install numpy")

    crfs = list(range(crf_range[0], crf_range[1] + 1, crf_step))
    surface: list[SurfacePoint] = []

    total_duration = sum(c.duration for c in chunks)
    if total_duration == 0:
        return surface

    for res_h in resolutions:
        res_w, res_h_actual = rendition_dimensions(res_h, source_width, source_height)
        scale = res_h_actual / source_height if source_height > 0 else 1.0

        for crf in crfs:
            chunk_vmaf    = []
            chunk_rates   = []
            chunk_crf_map = {}
            valid_duration = 0.0

            for chunk, feats in zip(chunks, features):
                # ── Predict at source resolution ──────────────────────────────
                vmaf_native = model.predict_vmaf(feats, crf)
                rate_native = model.predict_rate_kbps(feats, crf)

                if vmaf_native is None or rate_native is None:
                    continue

                # ── Apply resolution scaling heuristics ───────────────────────
                si_norm = min(1.0, (feats.get("si") or 0) / 100.0)
                vmaf_scaled, rate_scaled = scale_rd_for_resolution(
                    vmaf_native, rate_native, scale, si_norm,
                )

                chunk_vmaf.append(vmaf_scaled * chunk.duration)
                chunk_rates.append(rate_scaled * chunk.duration)
                valid_duration += chunk.duration
                chunk_crf_map[chunk.index] = crf

            if not chunk_vmaf or valid_duration <= 0:
                continue

            mean_vmaf    = sum(chunk_vmaf)  / valid_duration
            mean_bitrate = sum(chunk_rates) / valid_duration

            surface.append(SurfacePoint(
                resolution_height = res_h_actual,
                resolution_width  = res_w,
                crf               = crf,
                vmaf              = mean_vmaf,
                bitrate_kbps      = mean_bitrate,
                per_chunk_crfs    = chunk_crf_map,
            ))

    return surface


def predict_rung_stats(
    chunks:            list,       # list[ChunkInfo]
    features:          list,       # list[dict] parallel to chunks
    model:             "RDCurveModel",
    per_chunk_crfs:    dict,       # {chunk_index: crf}
    resolution_height: int,
    source_height:     int,
) -> tuple:
    """
    Recompute predicted (VMAF, bitrate) for a rung from its actual per-shot
    CRF assignments, using the same resolution-scaling heuristic as the
    surface scan.  Returns (None, None) if no chunk could be predicted.
    """
    scale = resolution_height / source_height if source_height > 0 else 1.0
    vmaf_sum = 0.0
    rate_sum = 0.0
    valid_duration = 0.0
    for chunk, feats in zip(chunks, features):
        crf = per_chunk_crfs.get(chunk.index)
        if crf is None:
            continue
        vmaf_native = model.predict_vmaf(feats, crf)
        rate_native = model.predict_rate_kbps(feats, crf)
        if vmaf_native is None or rate_native is None:
            continue
        si_norm = min(1.0, (feats.get("si") or 0) / 100.0)
        vmaf_scaled, rate_scaled = scale_rd_for_resolution(
            vmaf_native, rate_native, scale, si_norm,
        )
        vmaf_sum += vmaf_scaled * chunk.duration
        rate_sum += rate_scaled * chunk.duration
        valid_duration += chunk.duration
    if valid_duration <= 0:
        return None, None
    return vmaf_sum / valid_duration, rate_sum / valid_duration
