"""FFmpeg quality metric execution and VMAF auto-configuration."""

import logging
import os
import subprocess
from typing import Optional

from ..models import EvalConfig
from ..ffmpeg.filters import build_normalise_chain, filter_path
from ..ffmpeg.process import run_ffmpeg_guarded
from ..ffmpeg.resources import thread_total, with_input_threads
from ..utils.fs import safe_remove
from .filters import build_cpu_metric_filter_parts, build_window_filter
from .parsers import merge_stats_metrics
from .vmaf import (
    HDR_TRANSFERS,
    cuda_vmaf_native_metrics,
    find_vmaf_model,
    is_vmaf_model_error,
    mark_vmaf_cuda_failed,
    mark_vmaf_model_failed,
    parse_vmaf_log,
    use_vmaf_cuda,
    validate_vmaf_model,
    vmaf_model_for,
)

log = logging.getLogger(__name__)


def run_ffmpeg_metrics(
    cfg: EvalConfig,
    distorted_path: str,
    json_out: str,
    reference_override: str = "",
    ref_scale: Optional[tuple] = None,
    ref_frame_range: Optional[tuple] = None,
    thread_budget: Optional[int] = None,
    align_frame_index: bool = False,
    logical_offset_frames: int = 0,
    logical_frame_count: Optional[int] = None,
) -> dict:
    """
    Run VMAF (+ optionally PSNR/SSIM) via ffmpeg's libvmaf filter.
    Returns dict with mean scores and per-frame lists.

    reference_override : use this file instead of cfg.reference as the quality
                         reference (used when encoding a chunk clip or ladder
                         rendition).
    ref_scale          : optional (width, height) tuple. Scales the reference
                         branch to match a downscaled distorted rendition so
                         libvmaf receives identically sized inputs.
    ref_frame_range    : optional (start_frame, end_frame) half-open frame
                         range. When set, the reference is decoded directly
                         from reference_override (the original source) and
                         aligned frame-exactly to distorted frame 0..N-1:
                           - accurate input seek lands on start_frame cheaply
                           - trim=end_frame=N bounds the reference to N frames
                           - both branches get timestamps synthesized from
                             their frame index so container PTS rounding
                             (e.g. mkv 1 ms timebase) cannot drift framesync
                         Required for comparing frame-exact chunk final encodes
                         against the original source, whose stream-copy sweep
                         reference starts at an earlier keyframe.

    HDR normalisation (cfg.hdr_vmaf_normalise=True):
      Standard VMAF was trained on 8-bit SDR BT.709 content. Feeding it raw
      PQ/BT.2020 frames produces physically meaningless VIF/DLM feature values
      because the signal distribution is completely outside the training domain.

      With normalisation enabled, both streams are passed through a two-step
      zscale chain before VMAF scoring:
        Step 1 — PQ electro-optical → scene-linear light (float)
                 npl=203 sets the reference white anchor: the SDR reference
                 white (100 cd/m²) maps to approximately 0.5 in linear scale,
                 giving headroom for HDR highlights above reference white.
        Step 2 — linear → BT.709 gamma (8-bit yuv420p)
                 This re-encodes the linear signal into the display-referred
                 SDR domain that VMAF's SVM features were trained on.

      The resulting scores are comparable to SDR VMAF scores and monotonically
      track encode quality, making them valid for CRF sweep optimisation.
      They are NOT directly comparable to SDR VMAF scores from non-HDR content
      (the tone-mapping step compresses the HDR range non-linearly), but they
      are internally consistent — which is what the optimizer needs.

    thread_budget      : optional per-process thread budget. Used when several
                         lane measurements run as parallel processes, so each
                         process takes its share of the cores instead of
                         applying the whole per-worker budget.  The budget is
                         split decode-first: ~half per input decoder, the
                         remainder to the filter graph.
    align_frame_index  : when True (and ref_frame_range is not set), synthesise
                         frame-index timestamps on both branches so framesync
                         pairs distorted frame i with reference frame i.  Needed
                         for file-to-file measurement where container start
                         offsets differ (e.g. a stream-copy chunk reference
                         starting at a non-zero first PTS vs an encoded MP4
                         starting at 0) — plain PTS-based framesync would
                         otherwise mispair frames and tank VMAF/PSNR.
    logical_offset_frames, logical_frame_count :
                         trim BOTH the distorted clip and the reference clip to
                         the same logical window [offset, offset + count) before
                         scoring.  Used by the per-chunk sweep, whose stream-copy
                         reference and encoded outputs contain keyframe pre-roll
                         from the previous shot plus trailing frames outside the
                         logical chunk.  Pre-roll may stay in the encoding output,
                         but only the chunk's own frames are measured.
    """
    ref_path = reference_override or cfg.reference
    psnr_stats = f"{json_out}.psnr.stats"
    ssim_stats = f"{json_out}.ssim.stats"
    safe_remove(json_out)      # stale log must not be mistaken for this run's output
    safe_remove(psnr_stats)
    safe_remove(ssim_stats)

    # Two-step PQ → linear → BT.709 normalisation (used only for HDR sources).
    normalise = build_normalise_chain()

    scale_ref = ""
    if ref_scale and ref_scale[0] and ref_scale[1]:
        scale_ref = f"scale={ref_scale[0]}:{ref_scale[1]}"

    # ── Optional frame-exact reference alignment ─────────────────────────────
    # When ref_frame_range is supplied, decode the reference directly from the
    # original source starting at start_frame, with frame-index-synthesized
    # timestamps on both branches so framesync pairs frame i of the distorted
    # output with frame start_frame+i of the source.
    ref_input_args = ["-i", ref_path]
    ref_pre_filter = ""
    dist_pre_filter = ""
    if logical_frame_count is not None:
        count = int(logical_frame_count)
        if count <= 0:
            log.error("Invalid logical_frame_count=%r (empty window)", logical_frame_count)
            return {}
        window_filter = build_window_filter(
            logical_offset_frames, count, cfg.color_meta,
        )
        ref_pre_filter = window_filter
        dist_pre_filter = window_filter
    elif ref_frame_range is not None:
        start_frame, end_frame = ref_frame_range
        frame_count = end_frame - start_frame
        if frame_count <= 0:
            log.error("Invalid ref_frame_range=%r (empty range)", ref_frame_range)
            return {}
        meta = cfg.color_meta or {}
        fps_num = int(meta.get("fps_num") or 0)
        fps_den = int(meta.get("fps_den") or 1)
        if fps_num > 0:
            if start_frame > 0:
                # Accurate input seek: target the midpoint between the previous
                # frame and start_frame so the first decoded frame is start_frame.
                seek_time = (start_frame - 0.5) * fps_den / fps_num
                ref_input_args = ["-ss", f"{seek_time:.6f}", "-i", ref_path]
            ts_norm = f"settb=expr=1/{fps_num},setpts=N*{fps_den}"
            ref_pre_filter = f"trim=end_frame={frame_count},{ts_norm}"
            dist_pre_filter = f"trim=end_frame={frame_count},{ts_norm}"
        else:
            ref_pre_filter = f"trim=start_frame={start_frame}:end_frame={end_frame}"
            dist_pre_filter = f"trim=end_frame={frame_count}"
    elif align_frame_index:
        meta = cfg.color_meta or {}
        fps_num = int(meta.get("fps_num") or 0)
        fps_den = int(meta.get("fps_den") or 1)
        if fps_num > 0:
            ts_norm = f"settb=expr=1/{fps_num},setpts=N*{fps_den}"
            ref_pre_filter = ts_norm
            dist_pre_filter = ts_norm

    def _vmaf_filter(
        filter_name: str,
        include_model: bool,
        include_features: bool = True,
    ) -> str:
        opts = "log_fmt=json:log_path={log}".format(log=filter_path(json_out))
        model_path = vmaf_model_for(cfg) if include_model else ""
        if model_path:
            opts += f":model=path={filter_path(model_path)}"
        metric_features = []
        if include_features:
            if cfg.enable_psnr:
                metric_features.append("name=psnr")
            if cfg.enable_ssim:
                metric_features.append("name=float_ssim")
        if metric_features:
            opts += ":feature=" + "|".join(metric_features)
        return f"{filter_name}={opts}"

    def _build_fc(vmaf_filter: str, cuda: bool, separate_metrics: bool = False) -> tuple:
        parts = []
        maps = []
        ref_steps = [s for s in (ref_pre_filter, scale_ref) if s]
        if ref_steps:
            parts.append(f"[1:v]{','.join(ref_steps)}[ref_in]")
            ref_label = "[ref_in]"
        else:
            ref_label = "[1:v]"
        if dist_pre_filter:
            parts.append(f"[0:v]{dist_pre_filter}[dist_in]")
            dist_label = "[dist_in]"
        else:
            dist_label = "[0:v]"

        if cfg.hdr_vmaf_normalise:
            parts.append(f"{dist_label}{normalise}[dist_n]")
            parts.append(f"{ref_label}{normalise}[ref_n]")
            parts.append(f"[dist_n][ref_n]{vmaf_filter}")
        else:
            bit_depth = (cfg.color_meta or {}).get("bit_depth", 8)
            if separate_metrics:
                # CUDA VMAF + independent CPU PSNR/SSIM branches.
                prep = "format=yuv420p,"
                parts.append(f"{dist_label}{prep}split=2[dist_v][dist_m]")
                parts.append(f"{ref_label}{prep}split=2[ref_v][ref_m]")
                parts.append("[dist_v]hwupload_cuda[dist_c]")
                parts.append("[ref_v]hwupload_cuda[ref_c]")
                parts.append(f"[dist_c][ref_c]{vmaf_filter}[vmaf_out]")
                maps.append("[vmaf_out]")
                metric_parts, metric_maps = build_cpu_metric_filter_parts(
                    "[dist_m]", "[ref_m]",
                    need_psnr=cfg.enable_psnr,
                    need_ssim=cfg.enable_ssim,
                    psnr_stats=psnr_stats,
                    ssim_stats=ssim_stats,
                )
                parts.extend(metric_parts)
                maps.extend(metric_maps)
            elif cuda:
                # CUDA VMAF requires 8-bit yuv420p; always normalise the frames
                # instead of relying on the source bit_depth heuristic.
                parts.append(f"{dist_label}format=yuv420p,hwupload_cuda[dist_c]")
                parts.append(f"{ref_label}format=yuv420p,hwupload_cuda[ref_c]")
                parts.append(f"[dist_c][ref_c]{vmaf_filter}")
            elif bit_depth > 8:
                parts.append(f"{dist_label}format=yuv420p[dist_8]")
                parts.append(f"{ref_label}format=yuv420p[ref_8]")
                parts.append(f"[dist_8][ref_8]{vmaf_filter}")
            else:
                parts.append(f"{dist_label}{ref_label}{vmaf_filter}")
        return ";".join(parts), maps

    use_cuda = bool(cfg.enable_vmaf) and use_vmaf_cuda(cfg)
    filter_name = "libvmaf_cuda" if use_cuda else "libvmaf"
    separate_metrics = (
        use_cuda
        and (cfg.enable_psnr or cfg.enable_ssim)
        and not cuda_vmaf_native_metrics(cfg.ffmpeg_path)
    )
    filter_complex, maps = "", []
    if cfg.enable_vmaf:
        filter_complex, maps = _build_fc(
            _vmaf_filter(filter_name, True, include_features=not separate_metrics),
            use_cuda,
            separate_metrics=separate_metrics,
        )
        if cfg.hdr_vmaf_normalise:
            log.info("Running FFmpeg VMAF metrics (HDR PQ→linear→BT.709 normalisation) …")
        else:
            log.info("Running FFmpeg VMAF metrics%s …", " [CUDA]" if use_cuda else "")

    if thread_budget is not None:
        budget = max(1, int(thread_budget))
        # Decode-priority split: the two input decoders dominate wall time for
        # final-chunk measurement (trim/format/hwupload are light), so most of
        # the budget goes to decode threads.  budget == 1 stays 1/1/1, keeping
        # the CPU-VMAF lane pool (one process per core) unchanged.
        dec_threads = max(1, (budget + 1) // 2)
        filt_threads = max(1, budget - 2 * dec_threads)
    else:
        total_threads = thread_total(cfg)
        if total_threads:
            dec_threads = max(1, total_threads // 4)
            filt_threads = max(1, total_threads - 2 * dec_threads)
        else:
            dec_threads = filt_threads = None

    def _run_vmaf_cmd(fc: str, out_maps=(), cuda: bool = False) -> subprocess.CompletedProcess:
        cmd = [cfg.ffmpeg_path, "-y"]
        if cuda:
            # Share one CUDA device context across all hwupload_cuda instances
            # in the filtergraph instead of creating one per filter.
            cmd += ["-init_hw_device", "cuda=cu:0", "-filter_hw_device", "cu"]
        if filt_threads:
            cmd += ["-filter_complex_threads", str(filt_threads)]
        cmd += with_input_threads(["-i", distorted_path], dec_threads)
        cmd += with_input_threads(ref_input_args, dec_threads)
        cmd += ["-filter_complex", fc]
        for m in out_maps:
            cmd += ["-map", m]
        cmd += ["-f", "null", "-"]
        return run_ffmpeg_guarded(cmd, cfg, hw_gate=False, cuda_gate=cuda)

    # ── VMAF-disabled path: PSNR/SSIM only via CPU filters ────────────────────
    if not cfg.enable_vmaf:
        if not (cfg.enable_psnr or cfg.enable_ssim):
            return {}
        parts = []
        ref_steps = [s for s in (ref_pre_filter, scale_ref) if s]
        if ref_steps:
            parts.append(f"[1:v]{','.join(ref_steps)}[ref_in]")
            ref_label = "[ref_in]"
        else:
            ref_label = "[1:v]"
        if dist_pre_filter:
            parts.append(f"[0:v]{dist_pre_filter}[dist_in]")
            dist_label = "[dist_in]"
        else:
            dist_label = "[0:v]"
        if cfg.hdr_vmaf_normalise:
            parts.append(f"{dist_label}{normalise}[dist_n]")
            parts.append(f"{ref_label}{normalise}[ref_n]")
            dist_label, ref_label = "[dist_n]", "[ref_n]"
        else:
            bit_depth = (cfg.color_meta or {}).get("bit_depth", 8)
            if bit_depth > 8:
                parts.append(f"{dist_label}format=yuv420p[dist_8]")
                parts.append(f"{ref_label}format=yuv420p[ref_8]")
                dist_label, ref_label = "[dist_8]", "[ref_8]"
        metric_parts, maps = build_cpu_metric_filter_parts(
            dist_label, ref_label,
            need_psnr=cfg.enable_psnr,
            need_ssim=cfg.enable_ssim,
            psnr_stats=psnr_stats,
            ssim_stats=ssim_stats,
        )
        parts.extend(metric_parts)
        log.info("Running FFmpeg PSNR/SSIM metrics (VMAF disabled) …")
        result = _run_vmaf_cmd(";".join(parts), maps, cuda=False)
        if result.returncode != 0:
            safe_remove(psnr_stats)
            safe_remove(ssim_stats)
            log.error("FFmpeg PSNR/SSIM failed:\n%s", result.stderr)
            return {}
        out = {
            "vmaf_frames": [], "psnr_frames": [], "ssim_frames": [],
            "vmaf": None, "psnr": None, "ssim": None,
        }
        out = merge_stats_metrics(
            out,
            psnr_stats if cfg.enable_psnr else "",
            ssim_stats if cfg.enable_ssim else "",
        )
        safe_remove(psnr_stats)
        safe_remove(ssim_stats)
        return out

    result = _run_vmaf_cmd(filter_complex, maps, cuda=use_cuda)

    # CUDA path failed (driver/filter issue) → retry with CPU libvmaf.
    # A model load error is handled by the model-fallback block below instead;
    # it must not disable libvmaf_cuda for the rest of the run.
    model_error = bool(cfg.vmaf_model) and is_vmaf_model_error(result.stderr)
    if result.returncode != 0 and use_cuda and not model_error:
        log.warning(
            "libvmaf_cuda run failed (returncode=%d); retrying with CPU libvmaf.",
            result.returncode,
        )
        log.debug("FFmpeg stderr:\n%s", result.stderr[-2000:])
        mark_vmaf_cuda_failed(
            cfg.ffmpeg_path, f"returncode={result.returncode}", stderr=result.stderr,
        )
        use_cuda = False
        separate_metrics = False
        filter_name = "libvmaf"
        safe_remove(psnr_stats)
        safe_remove(ssim_stats)
        filter_complex, maps = _build_fc(
            _vmaf_filter(filter_name, True, include_features=True),
            False,
            separate_metrics=False,
        )
        result = _run_vmaf_cmd(filter_complex, maps)

    # If the run failed AND we used an explicit model path, retry without it.
    # This catches model load errors (missing file, libvmaf version mismatch —
    # the feature-extractor registry differs between major versions, or a
    # model the CUDA backend cannot run).  The bad model is remembered so
    # later calls skip it up front.
    if result.returncode != 0 and cfg.vmaf_model and is_vmaf_model_error(result.stderr):
        log.warning(
            "VMAF model '%s' failed to load%s. "
            "Retrying without explicit model — FFmpeg will use its built-in default.",
            cfg.vmaf_model, " with libvmaf_cuda" if use_cuda else "",
        )
        log.warning(
            "To suppress this: either leave --vmaf-model empty (auto-selects built-in), "
            "or verify FFmpeg and libvmaf are the same major version "
            "('ffmpeg -version | grep libvmaf' vs 'brew list libvmaf')."
        )
        mark_vmaf_model_failed(
            cfg.ffmpeg_path, cfg.vmaf_model, f"returncode={result.returncode}",
        )
        # Rebuild filter without model_path in libvmaf opts
        safe_remove(psnr_stats)
        safe_remove(ssim_stats)
        lv_fallback = _vmaf_filter(
            filter_name, include_model=False,
            include_features=not separate_metrics,
        )
        fc_fallback, maps = _build_fc(
            lv_fallback, use_cuda, separate_metrics=separate_metrics,
        )
        result = _run_vmaf_cmd(fc_fallback, maps, cuda=use_cuda)
        if result.returncode != 0 and use_cuda and not is_vmaf_model_error(result.stderr):
            mark_vmaf_cuda_failed(
                cfg.ffmpeg_path, f"returncode={result.returncode}",
                stderr=result.stderr,
            )

    if result.returncode != 0:
        safe_remove(psnr_stats)
        safe_remove(ssim_stats)
        log.error("FFmpeg VMAF failed:\n%s", result.stderr)
        return {}

    if not os.path.exists(json_out):
        safe_remove(psnr_stats)
        safe_remove(ssim_stats)
        log.error("VMAF log not created at %s", json_out)
        return {}

    out = parse_vmaf_log(json_out)
    if separate_metrics:
        out = merge_stats_metrics(
            out,
            psnr_stats if cfg.enable_psnr else "",
            ssim_stats if cfg.enable_ssim else "",
        )
    safe_remove(psnr_stats)
    safe_remove(ssim_stats)
    return out


def auto_configure_metrics(cfg: EvalConfig) -> None:
    """
    Mutate cfg to auto-select VMAF model and enable HDR normalisation.

    Called after probe_color_metadata() has populated cfg.color_meta.
    Only fills in values the user has not explicitly set:
      - cfg.vmaf_model: set to best matching model file (if "" and file found
                        AND model passes a compatibility probe against FFmpeg's
                        linked libvmaf version)
      - cfg.hdr_vmaf_normalise: set to True for PQ/HLG sources (if not already True)

    Logs the decisions made so the user can override with explicit flags.
    """
    meta = cfg.color_meta or {}

    # ── VMAF model ────────────────────────────────────────────────────────────
    if not cfg.vmaf_model and not cfg.vmaf_model_auto_done:
        cfg.vmaf_model_auto_done = True
        model_path = find_vmaf_model(meta)
        if model_path:
            res_tag = "4K" if meta.get("height", 0) >= 2160 else "HD"
            if validate_vmaf_model(cfg.ffmpeg_path, model_path):
                cfg.vmaf_model = model_path
                log.info("Auto VMAF model (%s): %s", res_tag, model_path)
            else:
                log.warning(
                    "Auto VMAF model (%s) found at %s but is incompatible with "
                    "FFmpeg's linked libvmaf — using FFmpeg's built-in default instead.",
                    res_tag, model_path,
                )
                log.warning(
                    "Version mismatch likely.  Diagnose: "
                    "'ffmpeg -version | grep libvmaf' vs 'ls %s'",
                    os.path.dirname(model_path),
                )
        else:
            log.info("Auto VMAF model: no model file found, using FFmpeg built-in default")

    # ── HDR normalisation ─────────────────────────────────────────────────────
    if not cfg.hdr_vmaf_normalise_locked and not cfg.hdr_vmaf_normalise:
        trc = meta.get("color_trc") or ""
        if trc in HDR_TRANSFERS:
            cfg.hdr_vmaf_normalise = True
            log.info(
                "Auto HDR VMAF normalise: enabled (source trc=%s). "
                "Disable with --no-hdr-vmaf-normalise.", trc
            )
