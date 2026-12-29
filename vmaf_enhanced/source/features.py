"""Cheap per-shot content complexity feature extraction."""

import logging
import os
import shutil
import subprocess

from ..models import ChunkInfo, EvalConfig
from ..ffmpeg.resources import thread_total

log = logging.getLogger(__name__)

# Feature passes are secondary to encode/VMAF work: run them at the lowest
# scheduling priority where the platform provides `nice`.  Restricted to POSIX:
# on Windows, Git's MSYS nice.EXE mangles quoted filter args (filter chain
# parse failure, rc=127), silently producing null features.
_NICE = shutil.which("nice") if os.name == "posix" else None

# Analysis domain for SI/TI features.  Sampling first means scale/Sobel/
# signalstats only run on 5 fps frames; the width cap keeps 4K sources cheap
# without upscaling smaller inputs.  Feature values are relative to this
# domain, so training data produced before this change must be re-exported.
FEATURE_SAMPLE_FPS = 5.0
FEATURE_MAX_WIDTH = 640
_FEATURE_PRE_FILTERS = (
    f"fps={FEATURE_SAMPLE_FPS:g},"
    f"scale=w='min({FEATURE_MAX_WIDTH},iw)':h=-2"
)


def extract_shot_features(chunk: ChunkInfo, cfg: EvalConfig) -> dict:
    """
    Extract cheap perceptual-complexity features for one logical chunk.
    Two lightweight FFmpeg filter passes on a decimated, downscaled analysis
    stream (5 fps, max width 640 px) — no encode required.

    Pass 1 — signalstats:
        YAVG → mean_luma  (0–255 Y-channel mean)
        YDIF → ti         (mean absolute inter-frame Y diff — temporal complexity proxy)
        YMIN/YMAX → luma_range  (dynamic range proxy)

    Pass 2 — format=gray, sobel, signalstats:
        YAVG of Sobel-filtered frames → si  (mean Sobel edge energy — spatial complexity proxy)

    SI / TI are the ITU-R BT.1683 content-complexity metrics widely used in adaptive
    encoding research. Higher SI = more spatial detail; higher TI = more motion.
    Values are computed in the 5 fps / ≤640 px analysis domain, so records
    exported before that change are not numerically comparable.

    Always decodes the exact logical chunk window from chunk.source_path, so
    oracle training features and learned-controller / ladder inference features
    share the same window definition.

    Returns a flat dict suitable for JSON serialisation and use as an ML feature vector.
    All values are None if the source file is unavailable (safe to train/infer around).
    """
    features: dict = {
        "chunk_index": chunk.index,
        "start_time":  round(chunk.start_time, 4),
        "end_time":    round(chunk.end_time,   4),
        "duration":    round(chunk.duration,   4),
        "frame_count": chunk.frame_count,
        "si":          None,   # Spatial Information — mean Sobel energy (0–255 scale)
        "ti":          None,   # Temporal Information — mean inter-frame Y diff (0–255 scale)
        "mean_luma":   None,   # Mean Y-channel value (0–255)
        "luma_range":  None,   # Mean(YMAX) - Mean(YMIN) — dynamic range proxy
    }

    if not chunk.source_path or not os.path.exists(chunk.source_path):
        log.warning("[Chunk %04d] Feature extraction skipped — source path missing", chunk.index)
        return features

    def _parse_metadata(stdout: str) -> dict:
        """
        Parse signalstats metadata from FFmpeg metadata=mode=print:file=- stdout.

        FFmpeg 7+ writes signalstats via the metadata side-data mechanism rather
        than directly to stderr. Output format is one key=value per line:
            lavfi.signalstats.YAVG=128.45
            lavfi.signalstats.YDIF=3.21
            ...
        """
        result: dict = {"yavg": [], "ydif": [], "ymin": [], "ymax": []}
        key_map = {
            "lavfi.signalstats.YAVG": "yavg",
            "lavfi.signalstats.YDIF": "ydif",
            "lavfi.signalstats.YMIN": "ymin",
            "lavfi.signalstats.YMAX": "ymax",
        }
        for line in stdout.splitlines():
            line = line.strip()
            for prefix, bucket in key_map.items():
                if line.startswith(prefix + "="):
                    try:
                        result[bucket].append(float(line.split("=", 1)[1]))
                    except ValueError:
                        pass
        return result

    def _mean(lst):
        return sum(lst) / len(lst) if lst else None

    total_threads = thread_total(cfg)
    if total_threads:
        dec_threads = max(1, total_threads // 4)
        filt_threads = max(1, total_threads - dec_threads)
    else:
        dec_threads = filt_threads = None

    def _feature_cmd(vf: str) -> list:
        cmd = ([_NICE, "-n", "19"] if _NICE else []) + [cfg.ffmpeg_path]
        if filt_threads:
            cmd += ["-filter_threads", str(filt_threads)]
        cmd += ["-ss", str(chunk.start_time), "-t", str(chunk.duration)]
        if dec_threads:
            cmd += ["-threads", str(dec_threads)]
        cmd += ["-i", chunk.source_path, "-vf", vf, "-f", "null", "-"]
        return cmd

    # ── Pass 1: base signalstats — TI + mean luma + dynamic range ─────────────
    # metadata=mode=print:file=- writes per-frame stats to stdout (FFmpeg 7+).
    # source_path is always the original full reference; -ss/-t restricts to
    # this chunk's exact logical time window so training and inference match.
    r1 = subprocess.run(
        _feature_cmd(f"{_FEATURE_PRE_FILTERS},signalstats,metadata=mode=print:file=-"),
        capture_output=True, text=True,
    )
    p1 = _parse_metadata(r1.stdout)
    if p1["yavg"]:
        features["mean_luma"]  = round(_mean(p1["yavg"]), 2)
    if p1["ydif"]:
        features["ti"]         = round(_mean(p1["ydif"]), 2)
    if p1["ymin"] and p1["ymax"]:
        features["luma_range"] = round(_mean(p1["ymax"]) - _mean(p1["ymin"]), 2)

    # ── Pass 2: Sobel-filtered signalstats — SI (mean edge energy) ─────────────
    # Converts to gray first so signalstats YAVG reflects Sobel magnitude on the
    # luma plane only (consistent with the ITU-R BT.1683 SI definition which
    # computes std-dev of the Sobel-filtered luma frame; mean is a practical proxy).
    r2 = subprocess.run(
        _feature_cmd(
            f"{_FEATURE_PRE_FILTERS},format=gray,sobel,signalstats,"
            "metadata=mode=print:file=-"
        ),
        capture_output=True, text=True,
    )
    p2 = _parse_metadata(r2.stdout)
    if p2["yavg"]:
        features["si"] = round(_mean(p2["yavg"]), 2)

    log.debug(
        "[Chunk %04d] Features  SI=%.1f  TI=%.1f  luma=%.1f  range=%.1f",
        chunk.index,
        features["si"] or 0.0, features["ti"] or 0.0,
        features["mean_luma"] or 0.0, features["luma_range"] or 0.0,
    )
    return features
