"""CSV exporters for aggregate, per-chunk, and prediction-accuracy results."""

import csv
import logging
import math

from ..models import QualityResult

log = logging.getLogger(__name__)


def export_csv(results: list[QualityResult], path: str):
    """Write summary results to CSV."""
    fieldnames = [
        "label", "bitrate_kbps", "target_bitrate_kbps", "crf",
        "vmaf", "psnr", "ssim", "avqt", "file_size_bytes",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "label": r.label,
                "bitrate_kbps": round(r.bitrate_kbps, 2),
                "target_bitrate_kbps": r.target_bitrate_kbps,
                "crf": r.crf,
                "vmaf": round(r.vmaf, 4) if r.vmaf is not None else "",
                "psnr": round(r.psnr, 4) if r.psnr is not None else "",
                "ssim": round(r.ssim, 6) if r.ssim is not None else "",
                "avqt": round(r.avqt, 4) if r.avqt is not None else "",
                "file_size_bytes": r.file_size_bytes,
            })
    log.info("CSV saved → %s", path)


def export_chunk_csv(chunk_results: list, path: str):
    """Write per-chunk optimal-encode summary to CSV."""
    fieldnames = [
        "chunk_index", "start_time", "end_time", "duration_s", "frame_count",
        "optimal_label", "optimal_crf", "optimal_target_bitrate_kbps",
        "effective_target_vmaf", "vmaf_p1", "vmaf_p5",
        "actual_bitrate_kbps", "vmaf", "psnr", "final_encoded_path",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for cr in sorted(chunk_results, key=lambda x: x.chunk.index):
            opt = cr.optimal
            writer.writerow({
                "chunk_index":                 cr.chunk.index,
                "start_time":                  round(cr.chunk.start_time, 4),
                "end_time":                    round(cr.chunk.end_time, 4),
                "duration_s":                  round(cr.chunk.duration, 4),
                "frame_count":                 cr.chunk.frame_count,
                "optimal_label":               opt.label if opt else "",
                "optimal_crf":                 opt.crf if opt else "",
                "optimal_target_bitrate_kbps": opt.target_bitrate_kbps if opt else "",
                "effective_target_vmaf":       (
                    round(opt.vmaf, 4) if opt and opt.vmaf is not None else ""
                ),
                "vmaf_p1":                     (
                    round(opt.vmaf_p1, 4)
                    if opt and getattr(opt, "vmaf_p1", None) is not None else ""
                ),
                "vmaf_p5":                     (
                    round(opt.vmaf_p5, 4)
                    if opt and getattr(opt, "vmaf_p5", None) is not None else ""
                ),
                "actual_bitrate_kbps":         round(cr.bitrate_kbps, 2),
                "vmaf":                        round(cr.vmaf, 4) if cr.vmaf is not None else "",
                "psnr":                        round(cr.psnr, 4) if cr.psnr is not None else "",
                "final_encoded_path":          cr.final_encoded_path,
            })
    log.info("Per-chunk CSV → %s", path)


def export_prediction_accuracy_csv(chunk_results: list, path: str) -> None:
    """
    Write a per-chunk model accuracy report for a learned-controller run.

    Columns
    -------
    chunk_index       — 0-based chunk number
    start_time        — chunk start (seconds)
    duration_s        — chunk duration (seconds)
    predicted_crf     — CRF the model recommended
    predicted_vmaf    — VMAF the model expected at that CRF
    actual_vmaf       — VMAF measured after encoding
    vmaf_error        — actual_vmaf − predicted_vmaf  (+ve = model was too conservative)
    abs_vmaf_error    — |vmaf_error|
    actual_bitrate_kbps

    The final row is an aggregate summary (mean / RMSE / max).
    """
    import math

    fieldnames = [
        "chunk_index", "start_time", "duration_s",
        "predicted_crf", "predicted_vmaf", "actual_vmaf",
        "vmaf_error", "abs_vmaf_error", "actual_bitrate_kbps",
    ]

    rows = []
    for cr in sorted(chunk_results, key=lambda x: x.chunk.index):
        p_vmaf = cr.predicted_vmaf
        a_vmaf = cr.vmaf
        err    = (a_vmaf - p_vmaf) if (a_vmaf is not None and p_vmaf is not None) else None
        rows.append({
            "chunk_index":          cr.chunk.index,
            "start_time":           round(cr.chunk.start_time, 4),
            "duration_s":           round(cr.chunk.duration, 4),
            "predicted_crf":        cr.optimal.crf if cr.optimal else "",
            "predicted_vmaf":       round(p_vmaf, 4) if p_vmaf is not None else "",
            "actual_vmaf":          round(a_vmaf, 4) if a_vmaf is not None else "",
            "vmaf_error":           round(err, 4)    if err   is not None else "",
            "abs_vmaf_error":       round(abs(err), 4) if err is not None else "",
            "actual_bitrate_kbps":  round(cr.bitrate_kbps, 2),
        })

    # Compute aggregate stats from rows that have both predicted and actual VMAF
    errors = [r["vmaf_error"] for r in rows if isinstance(r["vmaf_error"], float)]
    if errors:
        mae    = sum(abs(e) for e in errors) / len(errors)
        rmse   = math.sqrt(sum(e * e for e in errors) / len(errors))
        mean_e = sum(errors) / len(errors)
        max_ae = max(abs(e) for e in errors)
        pct_ok = 100.0 * sum(1 for e in errors if abs(e) <= 2.0) / len(errors)
    else:
        mae = rmse = mean_e = max_ae = pct_ok = 0.0

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        # Append summary footer as a plain comment row
        writer.writerow({
            "chunk_index":    "SUMMARY",
            "start_time":     "",
            "duration_s":     f"n={len(errors)}",
            "predicted_crf":  "",
            "predicted_vmaf": f"MAE={mae:.3f}",
            "actual_vmaf":    f"RMSE={rmse:.3f}",
            "vmaf_error":     f"mean={mean_e:.3f}",
            "abs_vmaf_error": f"max={max_ae:.3f}",
            "actual_bitrate_kbps": f"within±2={pct_ok:.1f}%",
        })

    log.info(
        "Prediction accuracy → %s  MAE=%.2f  RMSE=%.2f  within±2VMAF=%.1f%%",
        path, mae, rmse, pct_ok,
    )
