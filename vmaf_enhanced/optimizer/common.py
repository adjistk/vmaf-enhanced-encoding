"""Shared runtime setup, aggregation, and assembly helpers for optimizers."""

import logging
import os
from typing import Optional

from ..models import DynamicOptimizerConfig, EvalConfig
from ..encoding.options import warn_codec_mismatch
from ..ffmpeg.probe import probe_color_metadata
from ..metrics.runner import auto_configure_metrics
from ..source.chunks import concat_chunks

log = logging.getLogger(__name__)


def aggregate_metrics_do(chunk_results: list) -> dict:
    """
    Compute frame-count-weighted aggregate VMAF, PSNR, and mean bitrate.
    Failed chunks (no final encoded output) are excluded from all averages.
    Architecture choice: VMAF is measured per-chunk (in _process_chunk) then
    aggregated here — no full-video reconstruction is needed before measuring quality.
    """
    valid = [cr for cr in chunk_results if cr.final_encoded_path]
    skipped = len(chunk_results) - len(valid)
    if skipped:
        log.warning(
            "Aggregate metrics: excluding %d failed chunk(s) of %d.",
            skipped, len(chunk_results),
        )
    total_frames = sum(cr.chunk.frame_count for cr in valid)
    if total_frames == 0:
        return {"vmaf": None, "psnr": None, "bitrate_kbps": 0.0}

    def weighted_mean(attr: str) -> Optional[float]:
        pairs = [
            (getattr(cr, attr), cr.chunk.frame_count)
            for cr in valid
            if getattr(cr, attr) is not None
        ]
        if not pairs:
            return None
        total_w = sum(w for _, w in pairs)
        return sum(v * w for v, w in pairs) / total_w if total_w else None

    return {
        "vmaf":         weighted_mean("vmaf"),
        "psnr":         weighted_mean("psnr"),
        "bitrate_kbps": weighted_mean("bitrate_kbps") or 0.0,
    }


def assemble_final_chunks(
    cfg: EvalConfig,
    do_cfg: DynamicOptimizerConfig,
    chunk_results: list,
) -> str:
    """Concat all chunk outputs, but only if every chunk encoded successfully."""
    if do_cfg.no_concat:
        return ""
    if not chunk_results:
        log.warning("No chunk results to concatenate.")
        return ""
    failed = [
        cr.chunk.index
        for cr in chunk_results
        if not cr.final_encoded_path or not os.path.exists(cr.final_encoded_path)
    ]
    if failed:
        shown = ", ".join(f"{i:04d}" for i in failed[:20])
        suffix = " …" if len(failed) > 20 else ""
        log.error(
            "Final concat aborted: %d/%d chunk(s) failed to encode (%s%s).",
            len(failed), len(chunk_results), shown, suffix,
        )
        return ""
    return concat_chunks(cfg, do_cfg, chunk_results)


def setup_run_dirs(cfg: EvalConfig, do_cfg: DynamicOptimizerConfig) -> None:
    """Create output and chunk working directories, setting do_cfg.chunk_dir."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    do_cfg.chunk_dir = os.path.join(cfg.output_dir, "chunks")
    os.makedirs(do_cfg.chunk_dir, exist_ok=True)


def init_run_config(cfg: EvalConfig) -> None:
    """Probe color metadata, auto-configure metrics, and warn on codec mismatch."""
    if not cfg.color_meta:
        cfg.color_meta = probe_color_metadata(cfg)
    auto_configure_metrics(cfg)
    warn_codec_mismatch(cfg)
