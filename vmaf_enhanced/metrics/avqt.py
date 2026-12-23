"""Apple AVQT execution and CSV parsing."""

import csv
import logging
import os
import shutil
import subprocess

from ..models import EvalConfig

log = logging.getLogger(__name__)


def run_avqt(cfg: EvalConfig, distorted_path: str, csv_out: str) -> dict:
    """
    Run Apple AVQT tool.
    Expects: avqt --reference <ref> --distorted <dist> --output <csv>
    Returns dict with mean score and frame list.
    """
    if not shutil.which(cfg.avqt_path) and not os.path.isfile(cfg.avqt_path):
        log.warning("AVQT binary not found at '%s'. Skipping.", cfg.avqt_path)
        return {}

    cmd = [
        cfg.avqt_path,
        "--reference", cfg.reference,
        "--distorted", distorted_path,
        "--output", csv_out,
    ]

    log.info("Running AVQT …")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.error("AVQT failed:\n%s", result.stderr[-2000:])
        return {}

    return parse_avqt_csv(csv_out)


def parse_avqt_csv(csv_path: str) -> dict:
    """Parse AVQT CSV output → dict with mean score and frame list."""
    if not os.path.exists(csv_path):
        return {}

    frames = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # AVQT column name may vary; try common names
            for col in ("avqt", "AVQT", "score", "Score"):
                if col in row:
                    try:
                        frames.append(float(row[col]))
                    except ValueError:
                        pass
                    break

    if not frames:
        log.warning("Could not parse AVQT scores from %s", csv_path)
        return {}

    return {
        "avqt_frames": frames,
        "avqt": sum(frames) / len(frames),
    }
