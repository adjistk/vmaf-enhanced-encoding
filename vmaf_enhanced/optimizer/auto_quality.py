"""Per-chunk automatic quality target selection and adaptive CRF search."""

import logging
import math
from dataclasses import dataclass
from typing import Callable, Optional

from ..models import QualityResult

log = logging.getLogger(__name__)

# Supported per-frame VMAF tail statistics stored in training data.
TAIL_PERCENTILE_CHOICES = (0.0, 1.0, 5.0)
TAIL_FIELD_BY_PERCENTILE = {
    0.0: "vmaf_min",
    1.0: "vmaf_p1",
    5.0: "vmaf_p5",
}

COARSE_PROBE_POINTS = 4
SEARCH_WIDTH = 2
MAX_SEARCH_ROUNDS = 8


@dataclass
class Criterion:
    """Automatic perceptual-transparency criterion for one chunk."""

    tail_percentile: float = 1.0
    tail_min_vmaf: float = 95.0
    plateau_slope: float = 0.05   # mean VMAF gain per 1 CRF below which we stop

    @property
    def tail_field(self) -> str:
        return TAIL_FIELD_BY_PERCENTILE.get(
            float(self.tail_percentile), "vmaf_p1"
        )


@dataclass
class AutoSelection:
    """Result of select_auto_point()."""

    point: dict
    met_floor: bool
    reason: str               # "tail_floor" or "plateau"
    effective_target: float   # mean VMAF of the chosen point
    tail_value: Optional[float]


def _percentile(sorted_vals: list, percentile: float) -> Optional[float]:
    """Linear-interpolated percentile (matches numpy's default method)."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return sorted_vals[0]
    rank = (n - 1) * (float(percentile) / 100.0)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def compute_frame_stats(frames) -> dict:
    """Compute per-frame VMAF tail statistics (min / P1 / P5)."""
    vals = []
    for v in frames or []:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            vals.append(f)
    if not vals:
        return {"vmaf_p1": None, "vmaf_p5": None, "vmaf_min": None}
    vals.sort()
    return {
        "vmaf_p1": round(_percentile(vals, 1.0), 4),
        "vmaf_p5": round(_percentile(vals, 5.0), 4),
        "vmaf_min": round(vals[0], 4),
    }


def quality_result_to_point(r: QualityResult) -> dict:
    """Convert a QualityResult into the canonical normalized point dict."""
    p1 = getattr(r, "vmaf_p1", None)
    p5 = getattr(r, "vmaf_p5", None)
    mn = getattr(r, "vmaf_min", None)
    frames = getattr(r, "vmaf_frames", None) or []
    if frames and (p1 is None or p5 is None or mn is None):
        stats = compute_frame_stats(frames)
        p1 = p1 if p1 is not None else stats["vmaf_p1"]
        p5 = p5 if p5 is not None else stats["vmaf_p5"]
        mn = mn if mn is not None else stats["vmaf_min"]
    return {
        "crf": int(r.crf) if r.crf is not None else None,
        "bitrate_kbps": float(r.bitrate_kbps or 0.0),
        "vmaf": float(r.vmaf) if r.vmaf is not None else None,
        "vmaf_p1": round(float(p1), 4) if p1 is not None else None,
        "vmaf_p5": round(float(p5), 4) if p5 is not None else None,
        "vmaf_min": round(float(mn), 4) if mn is not None else None,
    }


def point_to_quality_result(p: dict) -> QualityResult:
    """Convert a normalized/stored sweep point dict into a QualityResult."""
    crf = int(p["crf"])
    return QualityResult(
        label=f"crf{crf}",
        bitrate_kbps=float(p.get("bitrate_kbps") or 0.0),
        crf=crf,
        vmaf=float(p["vmaf"]) if p.get("vmaf") is not None else None,
        vmaf_p1=float(p["vmaf_p1"]) if p.get("vmaf_p1") is not None else None,
        vmaf_p5=float(p["vmaf_p5"]) if p.get("vmaf_p5") is not None else None,
        vmaf_min=float(p["vmaf_min"]) if p.get("vmaf_min") is not None else None,
    )


def _as_point(p) -> Optional[dict]:
    if isinstance(p, QualityResult):
        point = quality_result_to_point(p)
    elif isinstance(p, dict):
        point = {
            "crf": int(p["crf"]) if p.get("crf") is not None else None,
            "bitrate_kbps": (
                float(p["bitrate_kbps"])
                if p.get("bitrate_kbps") is not None else None
            ),
            "vmaf": float(p["vmaf"]) if p.get("vmaf") is not None else None,
            "vmaf_p1": float(p["vmaf_p1"]) if p.get("vmaf_p1") is not None else None,
            "vmaf_p5": float(p["vmaf_p5"]) if p.get("vmaf_p5") is not None else None,
            "vmaf_min": float(p["vmaf_min"]) if p.get("vmaf_min") is not None else None,
        }
    else:
        return None
    if point["crf"] is None or point["vmaf"] is None or point["bitrate_kbps"] is None:
        return None
    return point


def point_tail_value(point: dict, criterion: Criterion) -> Optional[float]:
    """Return the configured tail statistic for a point, or None if missing."""
    val = point.get(criterion.tail_field)
    return float(val) if val is not None else None


def select_auto_point(points: list, criterion: Criterion) -> Optional[AutoSelection]:
    """Select the lowest-bitrate probe satisfying the auto quality criterion.

    Primary rule: lowest-bitrate point whose configured frame-VMAF percentile
    (P1 by default) reaches criterion.tail_min_vmaf.

    Fallback when no measured point reaches the floor (content ceiling): walk
    the mean-VMAF(CRF) curve from the cheapest end and stop at the saturation
    knee, i.e. choose the cheapest point whose next-better measured neighbor
    improves mean VMAF by less than criterion.plateau_slope per CRF.
    """
    usable = []
    for raw in points or []:
        point = _as_point(raw)
        if point is None:
            continue
        if point_tail_value(point, criterion) is None:
            continue
        usable.append(point)
    if not usable:
        return None

    usable.sort(key=lambda p: (p["crf"], p["bitrate_kbps"]))

    passing = [
        p for p in usable
        if point_tail_value(p, criterion) >= criterion.tail_min_vmaf
    ]
    if passing:
        chosen = min(passing, key=lambda p: (p["bitrate_kbps"], p["crf"]))
        return AutoSelection(
            point=chosen,
            met_floor=True,
            reason="tail_floor",
            effective_target=float(chosen["vmaf"]),
            tail_value=point_tail_value(chosen, criterion),
        )

    # Floor unreachable: saturation knee on the mean VMAF(CRF) curve.
    if len(usable) == 1:
        chosen = usable[0]
    else:
        k = len(usable) - 1
        while k > 0:
            better = usable[k - 1]
            worse = usable[k]
            dc = float(worse["crf"]) - float(better["crf"])
            if dc <= 0:
                k -= 1
                continue
            gain = float(better["vmaf"]) - float(worse["vmaf"])
            slope = gain / dc
            if slope >= criterion.plateau_slope:
                k -= 1
            else:
                break
        chosen = usable[k]

    log.warning(
        "No measured point reaches %s >= %.2f (ceiling below floor); "
        "using plateau knee CRF %s (mean VMAF %.2f, %s %.2f).",
        criterion.tail_field, criterion.tail_min_vmaf,
        chosen["crf"], chosen["vmaf"],
        criterion.tail_field, point_tail_value(chosen, criterion),
    )
    return AutoSelection(
        point=chosen,
        met_floor=False,
        reason="plateau",
        effective_target=float(chosen["vmaf"]),
        tail_value=point_tail_value(chosen, criterion),
    )


def resolve_crf_candidates(explicit_crfs, crf_range) -> list:
    """Build the sorted candidate CRF list (explicit --crfs wins)."""
    if explicit_crfs:
        return sorted({int(c) for c in explicit_crfs if c is not None})
    lo, hi = int(crf_range[0]), int(crf_range[1])
    return list(range(lo, hi + 1))


def build_training_anchors(candidates: list, step: int = 6) -> list:
    """Pick sparse, evenly spaced training anchor CRFs from candidates.

    Used when auto-quality adaptive search is combined with training-data
    export: the anchors preserve wide RD-curve coverage for model fitting
    while adaptive refinement only adds probes near the selected CRF.
    """
    candidates = sorted({int(c) for c in (candidates or [])})
    if not candidates:
        return []
    step = int(step)
    if step <= 1 or len(candidates) <= 8:
        return candidates
    first = candidates[0]
    anchors = [c for c in candidates if (c - first) % step == 0]
    if candidates[-1] not in anchors:
        anchors.append(candidates[-1])
    return sorted(set(anchors))


def _pick_midpoints(candidates: list, lo: int, hi: int, width: int,
                    excluded: set) -> list:
    inside = [
        c for c in candidates
        if lo < c < hi and c not in excluded
    ]
    if len(inside) <= width:
        return inside
    m = len(inside)
    i1 = (m - 1) // 3
    i2 = (2 * (m - 1)) // 3
    if i1 == i2:
        i1, i2 = 0, m - 1
    return sorted({inside[i1], inside[i2]})


def search_adaptive_crf(
    candidates: list,
    probe: Callable[[list], list],
    criterion: Criterion,
    width: int = SEARCH_WIDTH,
    max_rounds: int = MAX_SEARCH_ROUNDS,
    anchors: Optional[list] = None,
):
    """Adaptively search CRF candidates via coarse probes + binary refinement.

    anchors: optional sparse CRF list probed first instead of the default
    4-point coarse grid (used for training-data export so exported sweep
    points keep wide RD-curve coverage for model fitting).

    Returns (sorted_results, chosen_quality_result_or_None, info).
    info = {probed_crfs, failed_crfs, rounds, selection}.
    """
    candidates = sorted({int(c) for c in (candidates or [])})
    evaluated: dict = {}
    failed: set = set()
    probed_crfs: list = []

    def _probe(crfs) -> list:
        todo = sorted({
            int(c) for c in (crfs or [])
            if int(c) not in evaluated and int(c) not in failed
        })
        if not todo:
            return []
        try:
            results = probe(todo) or []
        except Exception:
            log.exception("Adaptive CRF probe batch %s failed", todo)
            results = []
        by_crf = {}
        for r in results:
            crf = getattr(r, "crf", None)
            if crf is None:
                continue
            if getattr(r, "vmaf", None) is None:
                continue
            by_crf[int(crf)] = r
        new = []
        for c in todo:
            r = by_crf.get(c)
            if r is not None:
                evaluated[c] = r
                probed_crfs.append(c)
                new.append(r)
            else:
                failed.add(c)
        return new

    info = {
        "probed_crfs": probed_crfs,
        "failed_crfs": failed,
        "rounds": 0,
        "selection": None,
    }
    if not candidates:
        return [], None, info

    # ── Initial probes (explicit anchors, else coarse grid) ──────────────────
    candidate_set = set(candidates)
    anchor_list = sorted({
        int(c) for c in (anchors or []) if int(c) in candidate_set
    })
    if anchor_list:
        _probe(anchor_list)
    elif len(candidates) <= COARSE_PROBE_POINTS:
        _probe(candidates)
    else:
        n = len(candidates)
        idxs = sorted({0, n // 3, (2 * n) // 3, n - 1})
        _probe([candidates[i] for i in idxs])

    if not evaluated:
        remaining = [c for c in candidates if c not in failed]
        _probe(remaining)
    if not evaluated:
        return [], None, info

    def _current_points() -> list:
        return [quality_result_to_point(r) for r in evaluated.values()]

    def _bracket(selection: AutoSelection):
        chosen_crf = int(selection.point["crf"])
        if selection.met_floor:
            failing_above = []
            for crf, r in evaluated.items():
                if crf <= chosen_crf:
                    continue
                point = quality_result_to_point(r)
                tail = point_tail_value(point, criterion)
                if tail is not None and tail < criterion.tail_min_vmaf:
                    failing_above.append(crf)
            hi = min(failing_above) if failing_above else candidates[-1]
            if hi <= chosen_crf:
                return None
            if chosen_crf >= candidates[-1]:
                return None
            return chosen_crf, hi

        # Plateau fallback: refine between the chosen point and its nearest
        # better measured neighbor (lower CRF).
        lower = [c for c in evaluated if c < chosen_crf]
        if not lower:
            return None
        return max(lower), chosen_crf

    rounds = 0
    while rounds < max_rounds:
        selection = select_auto_point(_current_points(), criterion)
        if selection is None:
            break
        bracket = _bracket(selection)
        if bracket is None:
            break
        lo, hi = bracket
        batch = _pick_midpoints(candidates, lo, hi, width, set(evaluated) | failed)
        if not batch:
            break
        new = _probe(batch)
        rounds += 1
        if not new:
            # Batch failed entirely: probe all remaining candidates inside the
            # bracket once, then stop if that also yields nothing.
            rest = [
                c for c in candidates
                if lo < c < hi and c not in evaluated and c not in failed
            ]
            if rest:
                _probe(rest)
                rounds += 1
            else:
                break

    selection = select_auto_point(_current_points(), criterion)
    results = sorted(
        evaluated.values(),
        key=lambda r: (
            float(r.bitrate_kbps or 0.0),
            int(r.crf) if r.crf is not None else 0,
        ),
    )
    chosen_result = None
    if selection is not None:
        chosen_result = evaluated.get(int(selection.point["crf"]))
    info.update({
        "probed_crfs": sorted(probed_crfs),
        "failed_crfs": sorted(failed),
        "rounds": rounds,
        "selection": selection,
    })
    return results, chosen_result, info
