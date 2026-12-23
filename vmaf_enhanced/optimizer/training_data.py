"""Oracle training-data export for the learned controller."""

import json
import logging
import os

log = logging.getLogger(__name__)


def export_training_data(chunk_results: list, path: str) -> None:
    """
    Export per-chunk oracle data to a JSON Lines file for model training.

    Each line is a self-contained JSON object:
      features         — content-complexity features from extract_shot_features()
      sweep            — list of {crf, bitrate_kbps, vmaf} RD-curve sample points
      optimal_crf      — CRF the oracle selected (int or null)
      optimal_vmaf     — measured VMAF of the final encode (float or null)
      optimal_bitrate_kbps — measured bitrate of the final encode

    Accumulate records from multiple titles across many encode sessions.
    Even ~50–200 diverse shots from 2–3 representative titles are enough to
    train a useful first-pass RDCurveModel for similar content.

    Training workflow:
      1. Run --dynamic-optimizer --export-training-data records.jsonl  (repeat for N titles)
      2. Run --train-model model.json --training-data records.jsonl
      3. Run --model-path model.json --bit-budget-kbps 2000            (O(1) encode/chunk)
    """
    n_written = 0
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "a") as f:
        for cr in sorted(chunk_results, key=lambda x: x.chunk.index):
            if not cr.features:
                continue   # chunk had no source path — cannot train on it

            sweep_curve = []
            for r in cr.sweep_results:
                if r.crf is not None and r.vmaf is not None:
                    sweep_curve.append({
                        "crf":          r.crf,
                        "bitrate_kbps": round(r.bitrate_kbps, 2),
                        "vmaf":         round(r.vmaf, 4),
                    })
            if len(sweep_curve) < 2:
                continue   # need ≥2 RD points to fit a curve

            record = {
                "features":             cr.features,
                "sweep":                sorted(sweep_curve, key=lambda x: x["crf"]),
                "optimal_crf":          cr.optimal.crf if cr.optimal else None,
                "optimal_vmaf":         round(cr.vmaf, 4) if cr.vmaf is not None else None,
                "optimal_bitrate_kbps": round(cr.bitrate_kbps, 2),
            }
            f.write(json.dumps(record) + "\n")
            n_written += 1

    log.info("Training data → %s  (%d records written)", path, n_written)
