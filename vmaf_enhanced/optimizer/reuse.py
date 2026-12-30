"""Reuse stored training-data VMAF sweeps to encode directly at a new VMAF target."""

import copy
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..models import (
    DynamicOptimizerConfig,
    DynamicOptimizerResult,
    EvalConfig,
    ChunkOptimResult,
    QualityResult,
)
from ..encoding.chunk import encode_chunk_final
from ..ffmpeg.probe import probe_bitrate
from ..metrics.runner import run_ffmpeg_metrics
from ..source.chunks import build_chunks, get_keyframe_frames
from .auto_quality import (
    AutoSelection,
    Criterion,
    point_to_quality_result,
    select_auto_point,
    TAIL_FIELD_BY_PERCENTILE,
)
from .common import (
    aggregate_metrics_do,
    assemble_final_chunks,
    init_run_config,
    setup_run_dirs,
)

log = logging.getLogger(__name__)


def select_optimal_from_sweep(sweep: list, vmaf_target: float):
    """Pick the sweep point to encode at for a target VMAF from stored data.

    Mirrors oracle selection: lowest bitrate point whose measured VMAF meets
    the target. If no stored point reaches the target, falls back to the
    highest-VMAF (lowest-CRF) stored point.
    Returns (point_or_None, met_target_bool).
    """
    valid = [
        p for p in (sweep or [])
        if isinstance(p, dict) and p.get("crf") is not None and p.get("vmaf") is not None
    ]
    if not valid:
        return None, False
    meeting = [p for p in valid if float(p["vmaf"]) >= vmaf_target]
    if meeting:
        return min(meeting, key=lambda p: float(p.get("bitrate_kbps") or 0.0)), True
    return max(valid, key=lambda p: float(p["vmaf"])), False


def select_auto_from_sweep(sweep: list, criterion: Criterion):
    """Pick a stored sweep point using per-frame VMAF tail statistics.

    Returns (QualityResult, AutoSelection). Points lacking the configured
    tail statistic are excluded; if no usable point remains a ValueError
    instructs the user to backfill stats via --resweep.
    """
    tail_field = TAIL_FIELD_BY_PERCENTILE.get(
        float(criterion.tail_percentile), "vmaf_p1"
    )
    usable = []
    missing_crfs = []
    for p in sweep or []:
        if not isinstance(p, dict):
            continue
        if p.get("crf") is not None and p.get("vmaf") is not None:
            if p.get(tail_field) is None:
                missing_crfs.append(p.get("crf"))
                continue
        usable.append(p)
    if missing_crfs:
        log.warning(
            "Stored sweep points CRF %s lack %s per-frame stats; "
            "excluded from auto selection.",
            missing_crfs, tail_field,
        )
    selection = select_auto_point(usable, criterion)
    if selection is None:
        raise ValueError(
            f"Stored sweep has no usable per-frame VMAF stats ({tail_field}); "
            "run --add-training-data <task> --crfs <range> --resweep "
            "--training-data <path> to backfill."
        )
    optimal = point_to_quality_result(selection.point)
    return optimal, selection


def _validated_chunk_boundaries(task_entry: dict, color_meta: dict) -> list[int]:
    """Derive frame-exact chunk start frames from stored training chunk entries."""
    fps = float(color_meta.get("fps") or 0.0)
    total_frames = int(color_meta.get("total_frames") or 0)
    stored = sorted(
        task_entry.get("chunks") or [],
        key=lambda r: (r.get("features") or {}).get("chunk_index", 0),
    )
    if not stored:
        raise ValueError("task has no chunk entries in training data")

    start_frames: list[int] = []
    cursor = 0
    for expected_idx, entry in enumerate(stored):
        feats = entry.get("features") or {}
        idx = feats.get("chunk_index")
        if idx != expected_idx:
            raise ValueError(
                f"training chunk index gap: expected {expected_idx}, got {idx}"
            )
        frames = feats.get("frame_count")
        if not isinstance(frames, int) or frames <= 0:
            raise ValueError(f"chunk {expected_idx} has invalid frame_count: {frames!r}")
        if fps > 0 and feats.get("start_time") is not None:
            expected_t = cursor / fps
            if abs(float(feats["start_time"]) - expected_t) > 0.01:
                raise ValueError(
                    f"chunk {expected_idx} start_time {feats['start_time']} does not "
                    f"match frame offset {cursor} at {fps} fps ({expected_t:.4f}s)"
                )
        start_frames.append(cursor)
        cursor += frames

    if total_frames and cursor != total_frames:
        raise ValueError(
            f"training data chunks cover {cursor} frames but source has {total_frames}"
        )
    return start_frames


def _stored_keyframes(task_entry: dict, color_meta: dict) -> list[int] | None:
    """Return validated stored source keyframe frame indices, or None."""
    config = task_entry.get("config")
    if not isinstance(config, dict):
        return None
    raw = config.get("source_keyframes")
    if not isinstance(raw, list) or not raw:
        return None
    frames: list[int] = []
    for v in raw:
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            return None
        frames.append(v)
    total = int(color_meta.get("total_frames") or 0)
    # 最后一个关键帧时间戳换算帧号后可能向上取整到 total_frames（例如末帧落在
    # 180.033s × 30fps ≈ 5401），这是合法的；超过 total_frames 才视为无效数据。
    if total and max(frames) > total:
        return None
    return sorted(set(frames))


def build_chunks_from_training_entry(
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
    task_entry: dict,
) -> list:
    """Rebuild frame-exact chunks from stored training-data boundaries.

    Validates the stored geometry against the probed source (fps /
    total_frames) and resolves encoder preroll keyframes; shot detection is
    skipped entirely.  Requires cfg.color_meta to be populated and
    do_cfg.chunk_dir to be set.
    """
    color_meta = cfg.color_meta or {}
    stored = sorted(
        task_entry.get("chunks") or [],
        key=lambda r: (r.get("features") or {}).get("chunk_index", 0),
    )
    start_frames = _validated_chunk_boundaries(task_entry, color_meta)
    kf_frames = _stored_keyframes(task_entry, color_meta)
    if kf_frames is None:
        kf_frames = get_keyframe_frames(cfg)
    do_cfg.keyframe_frames = list(kf_frames)
    build_do = copy.copy(do_cfg)
    build_do.min_chunk_duration = 0.0   # boundaries come straight from training data
    chunks = build_chunks(cfg, build_do, start_frames[1:], kf_frames)
    if len(chunks) != len(stored):
        raise ValueError(
            f"built {len(chunks)} chunks but training data has {len(stored)}"
        )
    for chunk, entry in zip(chunks, stored):
        frames = (entry.get("features") or {}).get("frame_count")
        if chunk.frame_count != frames:
            raise ValueError(
                f"chunk {chunk.index} frame_count mismatch: built {chunk.frame_count}, "
                f"stored {frames}"
            )
    return chunks


def _process_reuse_chunk(
    chunk,
    optimal: QualityResult,
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
    features: dict | None = None,
) -> ChunkOptimResult:
    """Encode one chunk at the CRF chosen from stored training-data VMAF."""
    log.info(
        "[Chunk %04d] Encoding at reused CRF %d  (stored VMAF %.2f, stored BR %.0f kbps)",
        chunk.index, optimal.crf,
        optimal.vmaf if optimal.vmaf is not None else 0.0,
        optimal.bitrate_kbps,
    )
    final_path = encode_chunk_final(chunk, optimal, cfg, do_cfg)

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
    log.info(
        "[Chunk %04d] Done  CRF=%d  actual_VMAF=%s  BR=%.0f kbps",
        chunk.index, optimal.crf,
        f"{actual_vmaf:.2f}" if actual_vmaf is not None else "N/A",
        actual_br,
    )
    return ChunkOptimResult(
        chunk=chunk,
        sweep_results=[],
        optimal=optimal,
        final_encoded_path=final_path,
        vmaf=actual_vmaf,
        psnr=final_metrics.get("psnr"),
        bitrate_kbps=actual_br,
        features=features or {},
    )


def run_reuse_training_data_controller(
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
    task_entry: dict,
    vmaf_target: float,
) -> DynamicOptimizerResult:
    """Encode a source video reusing VMAF sweep points stored in training data.

    For every chunk in the task's stored training data, select the lowest-bitrate
    stored CRF whose measured VMAF meets vmaf_target, then perform one final
    encode per chunk (no sweep) and assemble the result.
    """
    setup_run_dirs(cfg, do_cfg)
    init_run_config(cfg)

    stored = sorted(
        task_entry.get("chunks") or [],
        key=lambda r: (r.get("features") or {}).get("chunk_index", 0),
    )
    log.info("=== Reuse Training Data: building %d chunks from stored data ===",
             len(stored))
    chunks = build_chunks_from_training_entry(cfg, do_cfg, task_entry)

    auto_quality = bool(getattr(do_cfg, "auto_quality", False))
    criterion = Criterion(
        tail_percentile=float(getattr(do_cfg, "tail_percentile", 1.0)),
        tail_min_vmaf=float(getattr(do_cfg, "tail_min_vmaf", 95.0)),
        plateau_slope=float(getattr(do_cfg, "plateau_slope", 0.05)),
    )

    plans: dict[int, QualityResult] = {}
    features_by_index: dict[int, dict] = {}
    for chunk, entry in zip(chunks, stored):
        if auto_quality:
            optimal, selection = select_auto_from_sweep(
                entry.get("sweep") or [], criterion
            )
            if not selection.met_floor:
                log.warning(
                    "[Chunk %04d] %s floor %.1f unreachable; using plateau CRF %s "
                    "(mean VMAF %.2f, %s %.2f).",
                    chunk.index, criterion.tail_field, criterion.tail_min_vmaf,
                    optimal.crf, optimal.vmaf,
                    criterion.tail_field, selection.tail_value,
                )
            plans[chunk.index] = optimal
            features_by_index[chunk.index] = entry.get("features") or {}
            log.info(
                "  [Chunk %04d] auto target → CRF %d  "
                "(effective_target %.2f, %s %.2f, %.0f kbps, reason=%s)",
                chunk.index, optimal.crf, optimal.vmaf,
                criterion.tail_field, selection.tail_value,
                optimal.bitrate_kbps, selection.reason,
            )
            continue

        point, met = select_optimal_from_sweep(entry.get("sweep") or [], vmaf_target)
        if point is None:
            raise ValueError(f"chunk {chunk.index} has no valid stored sweep points")
        if not met:
            log.warning(
                "[Chunk %04d] No stored sweep point reaches VMAF target %.1f; "
                "using best stored CRF %s (VMAF %.2f).",
                chunk.index, vmaf_target, point["crf"], float(point["vmaf"]),
            )
        optimal = QualityResult(
            label=f"crf{point['crf']}",
            bitrate_kbps=float(point.get("bitrate_kbps") or 0.0),
            crf=int(point["crf"]),
            vmaf=float(point["vmaf"]),
        )
        plans[chunk.index] = optimal
        features_by_index[chunk.index] = entry.get("features") or {}
        log.info(
            "  [Chunk %04d] target VMAF %.1f → CRF %d  (stored VMAF %.2f, %.0f kbps)",
            chunk.index, vmaf_target, optimal.crf, optimal.vmaf, optimal.bitrate_kbps,
        )

    chunk_results: list[ChunkOptimResult] = []
    with ThreadPoolExecutor(max_workers=max(1, cfg.parallel_jobs)) as executor:
        futures = {
            executor.submit(
                _process_reuse_chunk, chunk, plans[chunk.index], cfg, do_cfg,
                features_by_index.get(chunk.index),
            ): chunk
            for chunk in chunks
        }
        for future in as_completed(futures):
            failed_chunk = futures[future]
            try:
                cr = future.result()
            except Exception as exc:
                log.exception(
                    "[Chunk %04d] Reuse-training-data encode failed: %s",
                    failed_chunk.index, exc,
                )
                cr = ChunkOptimResult(
                    chunk=failed_chunk, final_encoded_path="", bitrate_kbps=0.0,
                )
            chunk_results.append(cr)

    chunk_results.sort(key=lambda cr: cr.chunk.index)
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
