"""Pareto frontier and ladder rung selection."""

import logging

log = logging.getLogger(__name__)


def convex_hull_rd(surface: list) -> list:
    """
    Find the Pareto-optimal (bitrate, VMAF) frontier from the RD surface.

    A point is on the frontier if no other point has both higher VMAF AND
    lower-or-equal bitrate.  For equal bitrates only the highest-VMAF point
    is kept, so dominated duplicates never survive.

    Returns surface points on the frontier, sorted by bitrate ascending.
    """
    if not surface:
        return []

    # Sort by bitrate ascending; for equal bitrate, higher VMAF first.
    pts = sorted(surface, key=lambda p: (p.bitrate_kbps, -p.vmaf))

    # Collapse points sharing the same bitrate to the single best-VMAF one.
    dedup = []
    for pt in pts:
        if dedup and abs(pt.bitrate_kbps - dedup[-1].bitrate_kbps) < 1e-9:
            if pt.vmaf > dedup[-1].vmaf:
                dedup[-1] = pt
        else:
            dedup.append(pt)

    frontier = []
    max_vmaf_seen = -1.0
    for pt in dedup:
        if pt.vmaf > max_vmaf_seen:
            frontier.append(pt)
            max_vmaf_seen = pt.vmaf

    return frontier


def select_rungs_from_hull(
    hull:         list,         # Pareto frontier points sorted by bitrate
    vmaf_targets: list,         # list of float VMAF targets
) -> list:
    """
    Select one frontier point per VMAF target — the lowest-bitrate point on
    the frontier that achieves each target quality level.

    Returns a list of SurfacePoint, one per target, deduplicated.
    """
    if not hull:
        return []

    selected = []
    seen_labels = set()

    for target in sorted(vmaf_targets):
        # Find the hull point whose VMAF is closest to this target
        # but at least the target (prefer to meet-or-exceed)
        candidates = [p for p in hull if p.vmaf >= target]
        if candidates:
            # Lowest bitrate point that meets the target
            best = min(candidates, key=lambda p: p.bitrate_kbps)
        else:
            # Target is unachievable — use the best available point
            best = max(hull, key=lambda p: p.vmaf)
            log.warning(
                "VMAF target %.1f not achievable (max predicted = %.1f). "
                "Using best available rung.", target, best.vmaf
            )

        label = f"{best.resolution_height}p_{int(best.bitrate_kbps)}kbps"
        if label not in seen_labels:
            seen_labels.add(label)
            selected.append((target, best))

    return selected


def per_shot_crfs_for_rung(
    chunks:       list,
    features:     list,
    model:        "RDCurveModel",
    vmaf_target:  float,
    resolution_height: int,
    source_height: int,
    crf_range:    tuple = (12, 45),
) -> dict:
    """
    For each chunk, find the CRF that meets vmaf_target at this resolution.

    This is the per-shot optimization within a rung — different shots get
    different CRF values to maintain consistent perceptual quality rather
    than constant bitrate. Easy shots get higher CRF (fewer bits), hard
    shots get lower CRF (more bits).

    Returns {chunk_index: crf}.
    """
    scale = resolution_height / source_height if source_height > 0 else 1.0

    assignments = {}
    for chunk, feats in zip(chunks, features):
        # Adjust this shot's target VMAF upward to compensate for the
        # resolution downscale penalty (per-shot SI, matching predict_surface),
        # so the display-quality target is met consistently across shots.
        if scale < 1.0:
            si_norm = min(1.0, (feats.get("si") or 0) / 100.0)
            vmaf_upward_adj = 12.0 * (1.0 - scale ** 2) * (0.5 + si_norm)
            adjusted_target = min(100.0, vmaf_target + vmaf_upward_adj)
        else:
            adjusted_target = vmaf_target
        crf = model.predict_crf(feats, adjusted_target, crf_range=crf_range)
        if crf is None:
            crf = crf_range[1]  # fallback: highest CRF in range
        assignments[chunk.index] = crf

    return assignments
