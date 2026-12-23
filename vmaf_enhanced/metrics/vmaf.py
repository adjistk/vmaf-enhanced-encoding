"""VMAF model selection, CUDA probing, and VMAF log parsing."""

import json
import logging
import os
import re
import subprocess
import threading

from ..models import EvalConfig
from ..ffmpeg.filters import filter_path
from ..utils.fs import safe_remove
from ..utils.logging import log_once

log = logging.getLogger(__name__)


# Variables and locks shared by every VMAF/CUDA probe in this process.
_VMAF_CUDA_FILTER_CACHE: dict = {}
_VMAF_CUDA_PROBE_CACHE: dict = {}
_CUDA_VMAF_RUNTIME_FAILED: set = set()
_VMAF_CACHE_LOCK = threading.Lock()
# Serialises one-time FFmpeg CUDA capability probes without blocking the
# global cache lock while a subprocess is running.
_VMAF_CUDA_PROBE_LOCK = threading.Lock()

# Errors that indicate the VMAF model file itself could not be loaded (missing,
# incompatible libvmaf version, unsupported feature extractor) — these are not
# CUDA runtime failures and must not disable libvmaf_cuda for the run.
_VMAF_MODEL_ERROR_MARKERS = (
    "could not read model",
    "could not parse model config",
    "could not load libvmaf model",
    "problem during vmaf_use_features_from_model",
    "could not initialize feature extractor",
    "failed to load model",
    "invalid model",
)

# (ffmpeg_path, model_path) pairs that failed to load; future calls skip the
# explicit model and let FFmpeg use its built-in default.
_VMAF_MODEL_FAILED: set = set()

# Transfer functions that indicate HDR content (PQ and HLG, plus SMPTE ST 428)
HDR_TRANSFERS = {"smpte2084", "arib-std-b67", "smpte428"}

# Ordered search paths for VMAF model directories; glob patterns accepted.
# Homebrew installs are version-pinned; the wildcard matches any libvmaf version.
_VMAF_MODEL_DIRS = [
    "/opt/homebrew/Cellar/libvmaf/*/share/libvmaf/model",  # Homebrew (Apple Silicon / Intel)
    "/usr/local/Cellar/libvmaf/*/share/libvmaf/model",      # Homebrew (older Intel path)
    "/usr/share/libvmaf/model",                              # Linux system install
    "/usr/local/share/libvmaf/model",                        # Linux local install
]


def mark_vmaf_cuda_failed(ffmpeg_path: str, reason: str = "", stderr: str = "") -> None:
    """Disable libvmaf_cuda for the rest of this process after a runtime failure."""
    with _VMAF_CACHE_LOCK:
        if ffmpeg_path in _CUDA_VMAF_RUNTIME_FAILED:
            return
        _CUDA_VMAF_RUNTIME_FAILED.add(ffmpeg_path)
    log.warning(
        "libvmaf_cuda runtime failure%s; disabling CUDA VMAF for the rest of this run.",
        f" ({reason})" if reason else "",
    )
    if stderr:
        log.warning("FFmpeg stderr (tail):\n%s", stderr.strip()[-800:])


def is_vmaf_model_error(stderr: str) -> bool:
    """Return True if FFmpeg stderr indicates a VMAF model load failure."""
    s = (stderr or "").lower()
    return any(m in s for m in _VMAF_MODEL_ERROR_MARKERS)


def mark_vmaf_model_failed(ffmpeg_path: str, model_path: str, reason: str = "") -> None:
    """Skip the given explicit VMAF model for the rest of this process."""
    key = (ffmpeg_path, model_path)
    with _VMAF_CACHE_LOCK:
        if key in _VMAF_MODEL_FAILED:
            return
        _VMAF_MODEL_FAILED.add(key)
    log.warning(
        "VMAF model '%s' failed to load%s; retrying without an explicit model "
        "for the rest of this run.",
        model_path, f" ({reason})" if reason else "",
    )


def vmaf_model_for(cfg: "EvalConfig") -> str:
    """Return cfg.vmaf_model unless it already failed to load in this process."""
    model = getattr(cfg, "vmaf_model", "") or ""
    if not model:
        return ""
    with _VMAF_CACHE_LOCK:
        if (cfg.ffmpeg_path, model) in _VMAF_MODEL_FAILED:
            return ""
    return model


def ffmpeg_has_libvmaf_cuda(ffmpeg_path: str) -> bool:
    """Return True if the FFmpeg binary exposes the libvmaf_cuda filter."""
    with _VMAF_CACHE_LOCK:
        if ffmpeg_path in _VMAF_CUDA_FILTER_CACHE:
            return _VMAF_CUDA_FILTER_CACHE[ffmpeg_path]
    with _VMAF_CUDA_PROBE_LOCK:
        with _VMAF_CACHE_LOCK:
            if ffmpeg_path in _VMAF_CUDA_FILTER_CACHE:
                return _VMAF_CUDA_FILTER_CACHE[ffmpeg_path]
        has = False
        try:
            r = subprocess.run(
                [ffmpeg_path, "-hide_banner", "-filters"],
                capture_output=True, text=True, timeout=15,
            )
            for line in r.stdout.splitlines():
                if re.search(r"\blibvmaf_cuda\b", line):
                    has = True
                    break
        except Exception:
            has = False
        with _VMAF_CACHE_LOCK:
            _VMAF_CUDA_FILTER_CACHE[ffmpeg_path] = has
        return has


def _cuda_vmaf_probe(ffmpeg_path: str) -> dict:
    """Probe libvmaf_cuda usability and native psnr/float_ssim support once.

    Returns {"usable": bool, "native_metrics": bool}.
      - The filter being compiled in does not prove a usable NVIDIA device /
        driver exists; a tiny synthetic libvmaf_cuda run catches that up front
        so parallel workers do not each fail their first CUDA measurement.
      - Some libvmaf_cuda builds support psnr / float_ssim feature extractors
        directly on the GPU; when they do, PSNR/SSIM need no CPU split branch.
    """
    with _VMAF_CACHE_LOCK:
        cached = _VMAF_CUDA_PROBE_CACHE.get(ffmpeg_path)
        if cached is not None:
            return cached
    with _VMAF_CUDA_PROBE_LOCK:
        with _VMAF_CACHE_LOCK:
            cached = _VMAF_CUDA_PROBE_CACHE.get(ffmpeg_path)
            if cached is not None:
                return cached

        def _run(with_features: bool) -> tuple:
            import tempfile
            fd, tmp_log = tempfile.mkstemp(prefix="_vmaf_cuda_probe_", suffix=".json")
            os.close(fd)
            try:
                feat = ":feature=name=psnr|name=float_ssim" if with_features else ""
                # Non-identical inputs (noise on the reference branch):
                # identical frames can crash libvmaf_cuda on some builds.
                cmd = [
                    ffmpeg_path, "-hide_banner", "-loglevel", "error", "-y",
                    "-init_hw_device", "cuda=cu:0", "-filter_hw_device", "cu",
                    "-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=0.2",
                    "-f", "lavfi",
                    "-i", "testsrc2=s=320x240:r=25:d=0.2,noise=alls=4:allf=t",
                    "-filter_complex",
                    "[0:v]format=yuv420p,hwupload_cuda[d];"
                    "[1:v]format=yuv420p,hwupload_cuda[r];"
                    f"[d][r]libvmaf_cuda=log_fmt=json:"
                    f"log_path={filter_path(tmp_log)}{feat}[o]",
                    "-map", "[o]", "-f", "null", "-",
                ]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
                if r.returncode != 0:
                    return False, False
                if not with_features:
                    return True, False
                try:
                    with open(tmp_log) as f:
                        data = json.load(f)
                    frames = data.get("frames") or []
                    metrics = set((frames[0].get("metrics") or {}).keys()) if frames else set()
                    metrics |= set((data.get("pooled_metrics") or {}).keys())
                    native = "psnr_y" in metrics and "float_ssim" in metrics
                except Exception:
                    native = False
                return True, native
            finally:
                safe_remove(tmp_log)

        usable = False
        native = False
        try:
            usable, native = _run(True)
            if not usable:
                # Feature probe failed — retry without features so a build
                # that lacks GPU psnr/float_ssim still keeps CUDA VMAF.
                usable, _ = _run(False)
                native = False
        except Exception:
            usable, native = False, False
        result = {"usable": usable, "native_metrics": bool(native)}
        with _VMAF_CACHE_LOCK:
            _VMAF_CUDA_PROBE_CACHE[ffmpeg_path] = result
        return result


def cuda_vmaf_device_usable(ffmpeg_path: str) -> bool:
    """Return True if libvmaf_cuda + hwupload_cuda can actually run here."""
    return bool(_cuda_vmaf_probe(ffmpeg_path).get("usable"))


def cuda_vmaf_native_metrics(ffmpeg_path: str) -> bool:
    """Return True if libvmaf_cuda can compute psnr/float_ssim natively."""
    return bool(_cuda_vmaf_probe(ffmpeg_path).get("native_metrics"))


def use_vmaf_cuda(cfg: "EvalConfig") -> bool:
    """Resolve cfg.vmaf_accel to a concrete backend decision."""
    accel = (getattr(cfg, "vmaf_accel", "auto") or "auto").lower()
    if accel == "cpu":
        return False
    # HDR PQ→BT.709 normalisation relies on zscale (CPU-only) and cannot run
    # on CUDA frames.  Force the whole metric stage onto CPU libvmaf so we do
    # not pay for CPU normalisation + hwupload while still being CPU-bound.
    if getattr(cfg, "hdr_vmaf_normalise", False):
        if log_once(("hdr_cpu", cfg.ffmpeg_path, accel)):
            log.info(
                "VMAF accel: CPU (HDR normalisation uses CPU-only zscale; "
                "libvmaf_cuda disabled%s).",
                " despite --vmaf-accel cuda" if accel == "cuda" else "",
            )
        return False
    # Auto mode only enables CUDA on HD-and-above sources: at lower
    # resolutions CPU threads/processes already saturate quickly and the GPU
    # gain is small.  Explicit --vmaf-accel cuda bypasses this threshold.
    if accel == "auto":
        height = int((getattr(cfg, "color_meta", None) or {}).get("height") or 0)
        if 0 < height < 1080:
            if log_once(("auto_below_1080p", cfg.ffmpeg_path, height)):
                log.info(
                    "VMAF accel: CPU (auto: %dp source is below the 1080p CUDA "
                    "threshold; use --vmaf-accel cuda to force).", height,
                )
            return False
    with _VMAF_CACHE_LOCK:
        runtime_failed = cfg.ffmpeg_path in _CUDA_VMAF_RUNTIME_FAILED
    if runtime_failed:
        if log_once(("runtime_failed", cfg.ffmpeg_path)):
            log.info("VMAF accel: CPU (libvmaf_cuda disabled after runtime failure).")
        return False
    if not ffmpeg_has_libvmaf_cuda(cfg.ffmpeg_path):
        if log_once(("unavailable", cfg.ffmpeg_path, accel)):
            if accel == "cuda":
                log.warning(
                    "--vmaf-accel cuda requested but '%s' has no libvmaf_cuda "
                    "filter; falling back to CPU libvmaf.", cfg.ffmpeg_path,
                )
        return False
    if not cuda_vmaf_device_usable(cfg.ffmpeg_path):
        if log_once(("device_unusable", cfg.ffmpeg_path, accel)):
            if accel == "cuda":
                log.warning(
                    "--vmaf-accel cuda requested but CUDA device / hwupload_cuda "
                    "is not usable via '%s'; falling back to CPU libvmaf.",
                    cfg.ffmpeg_path,
                )
            else:
                log.info(
                    "VMAF accel: CPU (libvmaf_cuda present but CUDA device is "
                    "not usable on this machine)."
                )
        return False
    if log_once(("cuda", cfg.ffmpeg_path)):
        log.info("VMAF accel: CUDA (libvmaf_cuda) via %s", cfg.ffmpeg_path)
    return True


def parse_vmaf_log(json_path: str) -> dict:
    """Parse libvmaf JSON log → dict with mean scores and frame lists."""
    with open(json_path) as f:
        data = json.load(f)

    frames = data.get("frames", [])
    out = {
        "vmaf_frames": [],
        "psnr_frames": [],
        "ssim_frames": [],
        "vmaf": None,
        "psnr": None,
        "ssim": None,
    }

    for fr in frames:
        metrics = fr.get("metrics", {})
        v = metrics.get("vmaf")
        if v is not None:
            out["vmaf_frames"].append(float(v))
        p = metrics.get("psnr_y") or metrics.get("psnr")
        if p is not None:
            out["psnr_frames"].append(float(p))
        s = metrics.get("float_ssim") or metrics.get("ssim")
        if s is not None:
            out["ssim_frames"].append(float(s))

    def safe_mean(lst):
        return sum(lst) / len(lst) if lst else None

    out["vmaf"] = safe_mean(out["vmaf_frames"])
    out["psnr"] = safe_mean(out["psnr_frames"])
    out["ssim"] = safe_mean(out["ssim_frames"])

    # Also check pooled metrics at top level
    pooled = data.get("pooled_metrics", {})
    if out["vmaf"] is None:
        vmaf_pooled = pooled.get("vmaf", {})
        out["vmaf"] = vmaf_pooled.get("mean")
    if out["psnr"] is None:
        psnr_pooled = pooled.get("psnr_y", pooled.get("psnr", {}))
        out["psnr"] = psnr_pooled.get("mean")
    if out["ssim"] is None:
        ssim_pooled = pooled.get("float_ssim", pooled.get("ssim", {}))
        out["ssim"] = ssim_pooled.get("mean")

    return out


def find_vmaf_model(color_meta: dict) -> str:
    """
    Auto-select the best available VMAF model file based on source resolution.

    Selection logic:
      - 4K source (height >= 2160) → prefer vmaf_4k_v0.6.1.json
        (model calibrated for 4K viewing distance)
      - HD or below → prefer vmaf_v0.6.1.json
        (integer arithmetic: faster and widely available)
      - Fall back to the float-precision variants when the integer model
        is not installed
      - Returns "" if nothing is found (FFmpeg uses its built-in default model)
    """
    import glob as _glob

    is_4k = (color_meta or {}).get("height", 0) >= 2160

    # Candidate filenames in preference order
    candidates = (
    ["vmaf_4k_v0.6.1.json", "vmaf_float_4k_v0.6.1.json",
     "vmaf_v0.6.1.json", "vmaf_float_v0.6.1.json"]
    if is_4k else
    ["vmaf_v0.6.1.json", "vmaf_float_v0.6.1.json"]
    )

    for dir_pattern in _VMAF_MODEL_DIRS:
        for model_dir in sorted(_glob.glob(dir_pattern), reverse=True):  # newest version first
            for candidate in candidates:
                path = os.path.join(model_dir, candidate)
                if os.path.isfile(path):
                    return path
    return ""


def validate_vmaf_model(ffmpeg_path: str, model_path: str) -> bool:
    import tempfile
    fd, tmp_log = tempfile.mkstemp(prefix="_vmaf_validate_", suffix=".json")
    os.close(fd)
    cmd = [
        ffmpeg_path, "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=black:s=64x64:r=1:d=0.1",
        "-f", "lavfi", "-i", "color=c=black:s=64x64:r=1:d=0.1",
        "-filter_complex",
        f"[0:v][1:v]libvmaf=log_fmt=json:log_path={filter_path(tmp_log)}:model=path={filter_path(model_path)}",
        "-f", "null", "-",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if r.returncode != 0:
            log.warning("VMAF model probe failed for %s", model_path)
            if r.stderr:
                log.warning("FFmpeg stderr: %s", r.stderr.strip())
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        log.warning("VMAF model probe timed out for %s", model_path)
        return False
    finally:
        safe_remove(tmp_log)


def cuda_vmaf_runtime_failed(ffmpeg_path: str) -> bool:
    """Return True if libvmaf_cuda failed at runtime for this FFmpeg binary."""
    with _VMAF_CACHE_LOCK:
        return ffmpeg_path in _CUDA_VMAF_RUNTIME_FAILED
