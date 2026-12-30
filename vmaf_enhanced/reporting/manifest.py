"""Run manifest generation with provenance and tool versions."""

import json
import logging
import os
import subprocess

from ..models import EvalConfig
from ..ffmpeg.probe import probe_tool_versions
from ..metrics.vmaf import HDR_TRANSFERS, cuda_vmaf_runtime_failed, use_vmaf_cuda

log = logging.getLogger(__name__)


def get_git_hash() -> str:
    """Return the current git commit hash, or empty string if not in a repo."""
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def build_run_manifest(
    cfg: EvalConfig,
    args_namespace,
    mode: str,
    do_cfg=None,
    chunk_results=None,
    warnings: list = None,
) -> dict:
    """
    Build the run manifest dictionary (does not write to disk).

    Records everything needed to reproduce or audit this run:
      - Exact command line arguments
      - Source file technical metadata (from probe_color_metadata)
      - Tool versions (FFmpeg, libvmaf)
      - Pipeline mode and key parameters
      - HDR normalisation decision and why
      - Per-chunk summary (dynamic optimizer mode only)
      - Any quality warnings (VMAF suspiciously low, etc.)
      - Timestamp and git hash
    """
    import datetime
    import sys

    # ── Source metadata ───────────────────────────────────────────────────────
    meta = cfg.color_meta or {}
    source_info = {
        "path":              os.path.abspath(cfg.reference),
        "filename":          os.path.basename(cfg.reference),
        "resolution":        f"{meta.get('width', 0)}x{meta.get('height', 0)}",
        "fps":               meta.get("fps"),
        "total_frames":      meta.get("total_frames"),
        "codec":             meta.get("source_codec"),
        "pix_fmt":           meta.get("pix_fmt"),
        "bit_depth":         meta.get("bit_depth"),
        "color_primaries":   meta.get("color_primaries"),
        "color_trc":         meta.get("color_trc"),
        "colorspace":        meta.get("colorspace"),
        "has_hdr_meta":      meta.get("has_hdr_meta", False),
        "mastering_display": meta.get("mastering_display"),
        "content_light_level": meta.get("content_light_level"),
    }

    # ── HDR normalisation decision ────────────────────────────────────────────
    trc = meta.get("color_trc") or ""
    hdr_decision = {
        "hdr_vmaf_normalise":  cfg.hdr_vmaf_normalise,
        "explicitly_set":      cfg.hdr_vmaf_normalise_locked,
        "auto_triggered":      (trc in HDR_TRANSFERS and not cfg.hdr_vmaf_normalise_locked),
        "source_trc":          trc,
        "note": (
            "HDR normalisation ON: PQ→linear→BT.709 applied before VMAF scoring. "
            "Scores are internally consistent but not directly comparable to SDR VMAF."
            if cfg.hdr_vmaf_normalise else
            "HDR normalisation OFF. If source is HDR (PQ/HLG), VMAF scores will be "
            "physically meaningless — use --hdr-vmaf-normalise or re-run."
        ),
    }

    # ── Encode configuration ──────────────────────────────────────────────────
    cuda_runtime_failed = cuda_vmaf_runtime_failed(cfg.ffmpeg_path)
    encode_cfg = {
        "codec":             cfg.codec,
        "preset":            cfg.preset,
        "hw_accel":          cfg.hw_accel,
        "decode_accel":      cfg.decode_accel,
        "hw_encoder_jobs":   cfg.hw_encoder_jobs,
        "hw_encoder_sessions": cfg.hw_encoder_sessions,
        "parallel_jobs":     cfg.parallel_jobs,
        "threads":           cfg.threads,
        "vmaf_model":        cfg.vmaf_model or "FFmpeg built-in default",
        "vmaf_accel":        "cuda" if use_vmaf_cuda(cfg) else "cpu",
        "vmaf_cuda_jobs":    cfg.vmaf_cuda_jobs,
        "vmaf_cuda_runtime_failed": cuda_runtime_failed,
        "keyframe_interval": cfg.keyframe_interval,
        "force_pix_fmt":     cfg.force_pix_fmt or "auto",
        "preserve_hdr":      cfg.preserve_hdr,
        "metrics": {
            "vmaf":  cfg.enable_vmaf,
            "psnr":  cfg.enable_psnr,
            "ssim":  cfg.enable_ssim,
            "avqt":  cfg.enable_avqt,
        },
    }

    if cfg.crfs:
        encode_cfg["sweep_mode"]   = "crf"
        encode_cfg["sweep_values"] = cfg.crfs
    else:
        encode_cfg["sweep_mode"]     = "bitrate"
        encode_cfg["sweep_values_kbps"] = cfg.bitrates_kbps

    # ── Dynamic optimizer parameters ─────────────────────────────────────────
    do_params = None
    if do_cfg is not None:
        do_params = {
            "scene_threshold":        do_cfg.scene_threshold,
            "min_chunk_duration_s":   do_cfg.min_chunk_duration,
            "vmaf_target":            do_cfg.vmaf_target,
            "optimize_mode":          do_cfg.optimize_mode,
            "detector":               do_cfg.detector,
            "encoder_context_s":      do_cfg.encoder_context_duration,
            "auto_quality":           bool(getattr(do_cfg, "auto_quality", False)),
            "tail_percentile":        float(getattr(do_cfg, "tail_percentile", 1.0)),
            "tail_min_vmaf":          float(getattr(do_cfg, "tail_min_vmaf", 95.0)),
            "plateau_slope":          float(getattr(do_cfg, "plateau_slope", 0.05)),
            "crf_range":              list(getattr(do_cfg, "crf_range", (10, 46))),
            "crf_search":             getattr(do_cfg, "crf_search", "none"),
            "training_anchor_step":   int(getattr(do_cfg, "training_anchor_step", 6)),
        }

    # ── Per-chunk summary ─────────────────────────────────────────────────────
    chunk_summary = None
    quality_warnings = list(warnings or [])

    if chunk_results:
        chunk_summary = []
        for cr in sorted(chunk_results, key=lambda x: x.chunk.index):
            entry = {
                "index":        cr.chunk.index,
                "start_s":      round(cr.chunk.start_time, 4),
                "end_s":        round(cr.chunk.end_time, 4),
                "duration_s":   round(cr.chunk.duration, 4),
                "frames":       cr.chunk.frame_count,
                "optimal_crf":  cr.optimal.crf if cr.optimal else None,
                "effective_target_vmaf": (
                    round(cr.optimal.vmaf, 4)
                    if cr.optimal and cr.optimal.vmaf is not None else None
                ),
                "vmaf_p1":      (
                    round(cr.optimal.vmaf_p1, 4)
                    if cr.optimal and getattr(cr.optimal, "vmaf_p1", None) is not None
                    else None
                ),
                "bitrate_kbps": round(cr.bitrate_kbps, 1),
                "vmaf":         round(cr.vmaf, 4) if cr.vmaf is not None else None,
                "psnr":         round(cr.psnr, 4) if cr.psnr is not None else None,
            }
            chunk_summary.append(entry)

            # Flag suspiciously low VMAF
            if cr.vmaf is not None and cr.vmaf < 40.0:
                quality_warnings.append(
                    f"Chunk {cr.chunk.index} VMAF={cr.vmaf:.2f} is critically low "
                    f"(< 40). Likely cause: HDR source without --hdr-vmaf-normalise, "
                    f"or frame count mismatch between encode and reference."
                )

            # Flag extreme bitrates (likely encoding or concat artefact)
            if cr.bitrate_kbps > 50_000:
                quality_warnings.append(
                    f"Chunk {cr.chunk.index} bitrate={cr.bitrate_kbps:.0f} kbps is "
                    f"unusually high (> 50 Mbps). Check for encoding configuration issues."
                )

    # ── Assemble manifest ─────────────────────────────────────────────────────
    manifest = {
        "pipeline_version":  "1.0",
        "git_hash":          get_git_hash(),
        "timestamp":         datetime.datetime.now().isoformat(),
        "mode":              mode,
        "command_line":      " ".join(sys.argv),
        "source":            source_info,
        "source_keyframes":  (
            list(do_cfg.keyframe_frames)
            if do_cfg is not None and getattr(do_cfg, "keyframe_frames", None)
            else None
        ),
        "hdr_vmaf":          hdr_decision,
        "encode_config":     encode_cfg,
        "dynamic_optimizer": do_params,
        "tool_versions":     probe_tool_versions(cfg),
        "chunk_summary":     chunk_summary,
        "quality_warnings":  quality_warnings,
        "output_dir":        os.path.abspath(cfg.output_dir),
    }

    return manifest


def save_run_manifest(cfg: EvalConfig, manifest: dict) -> str:
    """Write a pre-built manifest dictionary to cfg.output_dir/run_manifest.json."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    manifest_path = os.path.join(cfg.output_dir, "run_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    log.info("Run manifest → %s", manifest_path)

    quality_warnings = manifest.get("quality_warnings") or []
    if quality_warnings:
        log.warning("=== QUALITY WARNINGS ===")
        for w in quality_warnings:
            log.warning("  ⚠  %s", w)
    return manifest_path


def write_run_manifest(
    cfg: EvalConfig,
    args_namespace,
    mode: str,
    do_cfg=None,
    chunk_results=None,
    warnings: list = None,
) -> str:
    """Build and write run_manifest.json alongside the results CSV."""
    manifest = build_run_manifest(
        cfg, args_namespace, mode, do_cfg=do_cfg,
        chunk_results=chunk_results, warnings=warnings,
    )
    return save_run_manifest(cfg, manifest)
