"""Multi-lane parallel encoding with optional in-loop VMAF."""

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

from ..models import EvalConfig
from ..ffmpeg.binaries import ffmpeg_version_tuple
from ..ffmpeg.filters import build_normalise_chain, filter_path
from ..ffmpeg.process import run_ffmpeg_guarded
from ..ffmpeg.probe import probe_bitrate, probe_window_bitrate
from ..ffmpeg.resources import (
    is_hw_encoder,
    split_lane_batches,
    thread_plan,
    vmaf_lane_plan,
)
from ..metrics.filters import build_cpu_metric_filter_parts, build_window_filter
from ..metrics.parsers import merge_stats_metrics
from ..metrics.runner import run_ffmpeg_metrics
from ..metrics.vmaf import (
    cuda_vmaf_native_metrics,
    is_vmaf_model_error,
    mark_vmaf_cuda_failed,
    mark_vmaf_model_failed,
    parse_vmaf_log,
    use_vmaf_cuda,
    vmaf_model_for,
)
from ..utils.fs import safe_remove
from .options import (
    build_color_flags,
    container_tag_flags,
    hwaccel_flags,
    preset_flags,
    quality_flags,
    resolve_encoder,
    resolve_pix_fmt,
)

log = logging.getLogger(__name__)

# Process-wide pool for CPU VMAF lane measurements.  Shared across chunk
# workers: lane tasks are queued globally instead of each chunk running its own
# fixed-size pool, so a chunk with a partial last batch cannot leave cores idle
# while another chunk is still measuring.
_LANE_POOL: Optional[ThreadPoolExecutor] = None
_LANE_POOL_LOCK = threading.Lock()


def _get_lane_pool(max_workers: int) -> ThreadPoolExecutor:
    global _LANE_POOL
    with _LANE_POOL_LOCK:
        if _LANE_POOL is None:
            _LANE_POOL = ThreadPoolExecutor(
                max_workers=max(1, int(max_workers)),
                thread_name_prefix="vmaf-lane",
            )
        return _LANE_POOL


def _lane_bitrate_kbps(
    cfg: "EvalConfig",
    path: str,
    logical_offset_frames: int,
    logical_frame_count: Optional[int],
) -> float:
    if logical_frame_count is not None:
        return probe_window_bitrate(
            cfg, path,
            max(0, int(logical_offset_frames or 0)),
            int(logical_frame_count),
        )
    return probe_bitrate(cfg, path)


@dataclass
class LaneSpec:
    """
    Specification for a single encoding lane in a multi-lane encode.

    Each lane encodes the same source at a different CRF or bitrate,
    optionally at a different resolution.
    """
    crf:            Optional[int]   = None   # CRF value (mutually exclusive with bitrate_kbps)
    bitrate_kbps:   Optional[float] = None   # target bitrate (mutually exclusive with crf)
    output_path:    str             = ""     # output file path
    vmaf_log_path:  str             = ""     # path for VMAF JSON log (in-loop mode only)
    width:          Optional[int]   = None   # output width  (None = source width)
    height:         Optional[int]   = None   # output height (None = source height)

    @property
    def label(self) -> str:
        res = f"_{self.width}x{self.height}" if self.width and self.height else ""
        if self.crf is not None:
            return f"crf{self.crf}{res}"
        if self.bitrate_kbps is not None:
            return f"{int(self.bitrate_kbps)}kbps{res}"
        return "unknown"


def encode_multilane(
    cfg:    "EvalConfig",
    lanes:  list,           # list[LaneSpec]
    source_override: str = "",   # override cfg.reference (for chunk sweeps)
) -> dict:
    """Encode lanes, splitting into sequential batches for hardware encoders."""
    if not lanes:
        return {}
    encoder = resolve_encoder(cfg.codec, cfg.hw_accel)
    batches = split_lane_batches(cfg, encoder, lanes)
    if len(batches) == 1:
        return _encode_multilane_batch(cfg, lanes, source_override=source_override)
    log.info(
        "Hardware multi-lane encode: %d lanes exceed per-batch limit %d; "
        "splitting into %d batches …",
        len(lanes), len(batches[0]), len(batches),
    )
    outcomes = {}
    for index, batch in enumerate(batches, 1):
        log.info(
            "Hardware multi-lane batch %d/%d: %d lanes [%s]",
            index, len(batches), len(batch),
            ", ".join(l.label for l in batch),
        )
        outcomes.update(
            _encode_multilane_batch(cfg, batch, source_override=source_override)
        )
    return outcomes


def _encode_multilane_batch(
    cfg:    "EvalConfig",
    lanes:  list,           # list[LaneSpec]
    source_override: str = "",   # override cfg.reference (for chunk sweeps)
) -> dict:
    """
    Encode multiple CRF or bitrate variants in a single FFmpeg pass.

    Decodes the source once and fans out to N parallel encoder instances —
    the architecture Meta upstreamed into FFmpeg 8.0.  Encoders run in
    parallel threads sharing the decoded frame buffer rather than serially.

    Parameters
    ----------
    cfg    : EvalConfig with codec, preset, hw_accel, color_meta etc.
    lanes  : list of LaneSpec — one per output rendition.
    source_override : if set, use this path as -i instead of cfg.reference.
                      Used by the chunk sweep to point at the chunk clip.

    Returns
    -------
    dict mapping lane output_path → True/False (success/failure per lane).
    """
    if not lanes:
        return {}

    source = source_override or cfg.reference
    hw     = cfg.hw_accel
    encoder = resolve_encoder(cfg.codec, hw)
    n = len(lanes)
    dec_threads, filt_threads, lane_threads = thread_plan(
        cfg, n, hw_encoder=is_hw_encoder(encoder)
    )

    # ── Build filter_complex ─────────────────────────────────────────────────
    # [0:v] → split=N → [v0][v1]...[vN-1]
    # Each branch: optional scale → encoder flags applied as output options
    filter_parts = []
    split_labels = "".join(f"[v{i}]" for i in range(n))
    filter_parts.append(f"[0:v]split={n}{split_labels}")

    # Scale branches — only added when lane requests a different resolution
    for i, lane in enumerate(lanes):
        src_label = f"[v{i}]"
        if lane.width and lane.height:
            out_label = f"[vscaled{i}]"
            filter_parts.append(
                f"{src_label}scale={lane.width}:{lane.height}{out_label}"
            )
        # If no scale, the [v{i}] label feeds the encoder directly via -map

    filter_complex = ";".join(filter_parts) if len(filter_parts) > 1 else filter_parts[0]

    # ── Assemble FFmpeg command ───────────────────────────────────────────────
    cmd = [cfg.ffmpeg_path, "-y"]
    if filt_threads:
        cmd += ["-filter_complex_threads", str(filt_threads)]
    cmd += hwaccel_flags(hw, (cfg.color_meta or {}).get("source_codec", ""), cfg.decode_accel)
    if dec_threads and hw == "none":
        cmd += ["-threads", str(dec_threads)]
    cmd += ["-i", source]
    cmd += ["-filter_complex", filter_complex]

    fps_num = (cfg.color_meta or {}).get("fps_num", 0)

    for i, lane in enumerate(lanes):
        # Map the correct output from the filter graph
        if lane.width and lane.height:
            cmd += ["-map", f"[vscaled{i}]"]
        else:
            cmd += ["-map", f"[v{i}]"]

        cmd += ["-an"]                              # no audio
        cmd += ["-c:v", encoder]
        cmd += container_tag_flags(cfg.codec, encoder)
        cmd += quality_flags(cfg.codec, hw, lane.crf, lane.bitrate_kbps)
        cmd += preset_flags(cfg.codec, hw, cfg.preset)
        cmd += resolve_pix_fmt(cfg.color_meta, encoder, cfg.force_pix_fmt)
        cmd += build_color_flags(cfg.color_meta, encoder, cfg.preserve_hdr)

        if cfg.keyframe_interval > 0:
            cmd += ["-g", str(cfg.keyframe_interval)]
            if hw not in ("nvenc", "videotoolbox", "qsv", "amf"):
                cmd += ["-keyint_min", str(cfg.keyframe_interval)]

        if cfg.threads > 0:
            cmd += ["-threads", str(cfg.threads)]
        elif lane_threads and not is_hw_encoder(encoder):
            cmd += ["-threads", str(lane_threads)]

        if fps_num > 0 and lane.output_path.lower().endswith(".mp4"):
            cmd += ["-video_track_timescale", str(fps_num)]

        cmd.append(lane.output_path)

    log.info(
        "Multi-lane encode: %d lanes [%s] → %s …",
        n,
        ", ".join(l.label for l in lanes),
        os.path.dirname(lanes[0].output_path),
    )
    result = run_ffmpeg_guarded(cmd, cfg, hw_gate=True, hw_sessions=n)

    outcomes = {}
    if result.returncode != 0:
        log.error("Multi-lane FFmpeg encode failed:\n%s", result.stderr[-3000:])
        for lane in lanes:
            outcomes[lane.output_path] = False
        return outcomes

    # Verify each output file was created
    for lane in lanes:
        ok = os.path.exists(lane.output_path) and os.path.getsize(lane.output_path) > 0
        outcomes[lane.output_path] = ok
        if ok:
            log.info("  %-12s → %s", lane.label, lane.output_path)
        else:
            log.error("  %-12s → MISSING output %s", lane.label, lane.output_path)

    return outcomes


def encode_multilane_with_vmaf(
    cfg:    "EvalConfig",
    lanes:  list,           # list[LaneSpec] — each must have vmaf_log_path set
    source_override: str = "",
    logical_offset_frames: int = 0,
    logical_frame_count: Optional[int] = None,
) -> dict:
    """
    Encode multiple CRF/bitrate variants and measure VMAF per lane.

    Two measurement architectures are used:

    * CUDA VMAF (libvmaf_cuda) — Meta-style in-loop measurement using FFmpeg
      CLI loopback decoders (-dec): each encoded lane output is decoded back
      into a second filtergraph and compared against the pre-encode reference
      frames, producing VMAF scores per lane without a separate measurement
      pass.  Requires FFmpeg 7.1+ (loopback decoders + filtergraph chaining).

    * CPU VMAF — encode all lanes in one pass with encode_multilane() (the
      hardware-encode gate is released as soon as the encode finishes), then
      measure each lane in its own FFmpeg process in parallel.  CPU libvmaf
      is single-threaded per filter instance, so parallel processes scale with
      cores whereas N libvmaf filters inside one filtergraph serialise on a
      single filter thread.

    Pipeline topology (in-loop CUDA, 2-lane example, SDR):
    ┌─ Input ──────────────────────────────────────────────────────────────┐
    │ [0:v] → split=4 → [v0][ref0][v1][ref1]                               │
    │ Encode graph: [v0] → output_0.mp4, [v1] → output_1.mp4               │
    │ Loopback:     -dec 0:0 → [dec:0], -dec 1:0 → [dec:1]                 │
    │ VMAF graph:   [dec:0][ref0] → libvmaf → vmaf_0.json                  │
    │               [dec:1][ref1] → libvmaf → vmaf_1.json                  │
    └──────────────────────────────────────────────────────────────────────┘

    For HDR sources the normalise chain is applied to both [distN] and [refN]
    before libvmaf, matching the existing run_ffmpeg_metrics() HDR behaviour.
    HDR normalisation uses CPU-only zscale and therefore takes the CPU path.

    Parameters
    ----------
    cfg   : EvalConfig — hdr_vmaf_normalise, vmaf_model, enable_psnr/ssim etc.
    lanes : list[LaneSpec] — each must have output_path AND vmaf_log_path set.
    source_override : path override for chunk sweep use.
    logical_offset_frames, logical_frame_count :
        Optional logical chunk window within the sweep clip.  Encoding still
        receives the full clip (pre-roll is useful for encoder warm-up), but
        both the reference and decoded branches are trimmed to this window
        before VMAF/PSNR/SSIM scoring, and bitrate is summed from encoded
        packets inside this window only.

    Returns
    -------
    dict mapping lane output_path → dict with keys:
        'encode_ok'  : bool
        'vmaf'       : float or None
        'psnr'       : float or None
        'ssim'       : float or None
        'psnr_frames': list
        'bitrate_kbps': float
    """
    if not lanes:
        return {}

    encoder = resolve_encoder(cfg.codec, cfg.hw_accel)
    batches = split_lane_batches(cfg, encoder, lanes)
    if len(batches) > 1:
        log.info(
            "Hardware multi-lane sweep: %d lanes exceed per-batch limit %d; "
            "splitting into %d batches …",
            len(lanes), len(batches[0]), len(batches),
        )
        outcomes = {}
        for index, batch in enumerate(batches, 1):
            log.info(
                "Hardware multi-lane batch %d/%d: %d lanes [%s]",
                index, len(batches), len(batch),
                ", ".join(l.label for l in batch),
            )
            outcomes.update(encode_multilane_with_vmaf(
                cfg, batch,
                source_override=source_override,
                logical_offset_frames=logical_offset_frames,
                logical_frame_count=logical_frame_count,
            ))
        return outcomes

    def _measure_lanes_parallel() -> dict:
        """Encode multi-lane, then measure lanes in parallel FFmpeg processes.

        The hardware-encode gate is only held by encode_multilane(); CPU VMAF
        measurement runs outside the gate so it can overlap other chunks'
        encodes and use one process (core) per lane.
        """
        encode_multilane(cfg, lanes, source_override=source_override)
        wants_metrics = cfg.enable_vmaf or cfg.enable_psnr or cfg.enable_ssim
        pool_workers, thread_budget = vmaf_lane_plan(cfg, len(lanes))

        def _measure(lane) -> tuple:
            ok = (
                os.path.exists(lane.output_path)
                and os.path.getsize(lane.output_path) > 0
            )
            vmaf_data = {}
            if ok and lane.vmaf_log_path and wants_metrics:
                vmaf_data = run_ffmpeg_metrics(
                    cfg, lane.output_path, lane.vmaf_log_path,
                    reference_override=source_override or cfg.reference,
                    ref_scale=(lane.width, lane.height) if lane.width and lane.height else None,
                    thread_budget=thread_budget,
                    align_frame_index=logical_frame_count is None,
                    logical_offset_frames=logical_offset_frames,
                    logical_frame_count=logical_frame_count,
                )
            br = (
                _lane_bitrate_kbps(
                    cfg, lane.output_path, logical_offset_frames, logical_frame_count,
                )
                if ok else 0.0
            )
            return lane.output_path, {
                "encode_ok":    ok,
                "vmaf":         vmaf_data.get("vmaf"),
                "psnr":         vmaf_data.get("psnr"),
                "ssim":         vmaf_data.get("ssim"),
                "psnr_frames":  vmaf_data.get("psnr_frames", []),
                "bitrate_kbps": br,
            }

        results = {}
        if pool_workers <= 1 or len(lanes) <= 1:
            for lane in lanes:
                path, outcome = _measure(lane)
                results[path] = outcome
            return results
        pool = _get_lane_pool(pool_workers)
        futures = [pool.submit(_measure, lane) for lane in lanes]
        for future in futures:
            path, outcome = future.result()
            results[path] = outcome
        return results

    source  = source_override or cfg.reference
    hw      = cfg.hw_accel
    n       = len(lanes)
    hdr     = cfg.hdr_vmaf_normalise
    normalise = build_normalise_chain()
    window_filter = (
        build_window_filter(logical_offset_frames, int(logical_frame_count), cfg.color_meta)
        if logical_frame_count is not None else ""
    )

    # CPU VMAF (or metrics disabled): encode once, measure lanes in parallel.
    # In-loop measurement only pays off on CUDA where one shared GPU context
    # serves all lanes; with CPU libvmaf the in-loop graph serialises every
    # lane on a single filter thread.
    use_cuda = cfg.enable_vmaf and use_vmaf_cuda(cfg)
    if not use_cuda:
        if not cfg.enable_vmaf:
            log.info("VMAF disabled — encoding lanes, then measuring remaining metrics in parallel.")
        else:
            log.info(
                "CPU VMAF — encoding %d lanes, then measuring each lane in parallel processes …",
                n,
            )
        return _measure_lanes_parallel()

    # ── Capability check — loopback decoders + filtergraph chaining (7.1+) ────
    major, minor = ffmpeg_version_tuple(cfg.ffmpeg_path)
    if (major, minor) < (7, 1):
        log.warning(
            "In-loop CUDA VMAF unavailable (FFmpeg %d.%d is older than 7.1 — "
            "no loopback decoders / filtergraph chaining). Falling back to "
            "multi-lane encode + parallel CPU VMAF.",
            major, minor,
        )
        return _measure_lanes_parallel()

    dec_threads, filt_threads, lane_threads = thread_plan(
        cfg, n, hw_encoder=is_hw_encoder(encoder)
    )
    vmaf_name = "libvmaf_cuda" if use_cuda else "libvmaf"
    # Older libvmaf_cuda builds lack psnr / float_ssim feature extractors:
    # keep VMAF on GPU and compute PSNR/SSIM on CPU copies in that case.
    separate_metrics = (
        use_cuda
        and (cfg.enable_psnr or cfg.enable_ssim)
        and not cuda_vmaf_native_metrics(cfg.ffmpeg_path)
    )

    # ── Build libvmaf filter string (shared options, lane-specific log path) ──
    def _vmaf_filter(log_path: str, include_features: bool = True) -> str:
        opts = f"log_fmt=json:log_path={filter_path(log_path)}"
        model_path = vmaf_model_for(cfg)
        if model_path:
            opts += f":model=path={filter_path(model_path)}"
        features = []
        if include_features:
            if cfg.enable_psnr:
                features.append("name=psnr")
            if cfg.enable_ssim:
                features.append("name=float_ssim")
        if features:
            opts += ":feature=" + "|".join(features)
        return f"{vmaf_name}={opts}"

    bit_depth = (cfg.color_meta or {}).get("bit_depth", 8)

    # ── Encoding filter graph ─────────────────────────────────────────────────
    #
    # split=2N produces N encoder inputs plus N reference branches that the
    # VMAF graph compares against the loopback-decoded outputs:
    #
    #   [0:v] → split=2N → [v0][ref0]...[vN-1][refN-1]
    #
    filter_parts = []
    split_labels = "".join(f"[v{i}][ref{i}]" for i in range(n))
    filter_parts.append(f"[0:v]split={2*n}{split_labels}")

    enc_inputs = []
    ref_inputs = []
    for i, lane in enumerate(lanes):
        # Encoding branches keep the full sweep clip (including pre-roll);
        # only the measurement reference is trimmed to the logical window.
        ref_label = f"[ref{i}]"
        if window_filter:
            filter_parts.append(f"{ref_label}{window_filter}[refw{i}]")
            ref_label = f"[refw{i}]"
        if lane.width and lane.height:
            filter_parts.append(f"[v{i}]scale={lane.width}:{lane.height}[vs{i}]")
            filter_parts.append(f"{ref_label}scale={lane.width}:{lane.height}[refs{i}]")
            enc_inputs.append(f"[vs{i}]")
            ref_inputs.append(f"[refs{i}]")
        else:
            enc_inputs.append(f"[v{i}]")
            ref_inputs.append(ref_label)

    encoding_graph = ";".join(filter_parts)

    # ── VMAF filter graph ─────────────────────────────────────────────────────
    #
    # Output file i's stream 0 is encoded by lane i, then decoded back into
    # the filtergraph by loopback decoder i (-dec i:0 → [dec:i]).
    #
    vmaf_parts = []
    metric_maps = []
    stats_by_path = {}
    for i, lane in enumerate(lanes):
        dec_in  = f"[dec:{i}]"
        if window_filter:
            vmaf_parts.append(f"{dec_in}{window_filter}[decw{i}]")
            dec_in = f"[decw{i}]"
        ref_in  = ref_inputs[i]
        vmaf_out = f"[vmaf{i}]"
        psnr_stats = f"{lane.vmaf_log_path}.psnr.stats"
        ssim_stats = f"{lane.vmaf_log_path}.ssim.stats"
        safe_remove(psnr_stats)
        safe_remove(ssim_stats)
        stats_by_path[lane.output_path] = (psnr_stats, ssim_stats)

        if hdr:
            vmaf_opt = _vmaf_filter(lane.vmaf_log_path)
            vmaf_parts.append(f"{dec_in}{normalise}[dist_n{i}]")
            vmaf_parts.append(f"{ref_in}{normalise}[ref_n{i}]")
            vmaf_parts.append(f"[dist_n{i}][ref_n{i}]{vmaf_opt}{vmaf_out}")
        elif separate_metrics:
            # CUDA VMAF requires 8-bit yuv420p; always normalise the frames
            # (source bit_depth / forced pix_fmt do not guarantee the format
            # actually arriving at the filter).
            vmaf_parts.append(f"{dec_in}format=yuv420p,split=2[dec_v{i}][dist_m{i}]")
            vmaf_parts.append(f"{ref_in}format=yuv420p,split=2[ref_v{i}][ref_m{i}]")
            vmaf_parts.append(f"[dec_v{i}]hwupload_cuda[dist_c{i}]")
            vmaf_parts.append(f"[ref_v{i}]hwupload_cuda[ref_c{i}]")
            vmaf_opt = _vmaf_filter(lane.vmaf_log_path, include_features=False)
            vmaf_parts.append(f"[dist_c{i}][ref_c{i}]{vmaf_opt}{vmaf_out}")
            metric_parts, metric_maps_i = build_cpu_metric_filter_parts(
                f"[dist_m{i}]", f"[ref_m{i}]",
                need_psnr=cfg.enable_psnr,
                need_ssim=cfg.enable_ssim,
                psnr_stats=psnr_stats,
                ssim_stats=ssim_stats,
                suffix=str(i),
            )
            vmaf_parts.extend(metric_parts)
            metric_maps.extend(metric_maps_i)
        elif use_cuda:
            vmaf_opt = _vmaf_filter(lane.vmaf_log_path)
            vmaf_parts.append(f"{dec_in}format=yuv420p,hwupload_cuda[dist_c{i}]")
            vmaf_parts.append(f"{ref_in}format=yuv420p,hwupload_cuda[ref_c{i}]")
            vmaf_parts.append(f"[dist_c{i}][ref_c{i}]{vmaf_opt}{vmaf_out}")
        elif bit_depth > 8:
            vmaf_opt = _vmaf_filter(lane.vmaf_log_path)
            vmaf_parts.append(f"{dec_in}format=yuv420p[dist_8{i}]")
            vmaf_parts.append(f"{ref_in}format=yuv420p[ref_8{i}]")
            vmaf_parts.append(f"[dist_8{i}][ref_8{i}]{vmaf_opt}{vmaf_out}")
        else:
            vmaf_opt = _vmaf_filter(lane.vmaf_log_path)
            vmaf_parts.append(f"{dec_in}{ref_in}{vmaf_opt}{vmaf_out}")

    vmaf_graph = ";".join(vmaf_parts)

    # ── Assemble FFmpeg command ───────────────────────────────────────────────
    fps_num = (cfg.color_meta or {}).get("fps_num", 0)
    cmd = [cfg.ffmpeg_path, "-y"]
    if use_cuda:
        # One shared CUDA device context for all lane hwupload_cuda filters.
        cmd += ["-init_hw_device", "cuda=cu:0", "-filter_hw_device", "cu"]
    if filt_threads:
        cmd += ["-filter_complex_threads", str(filt_threads)]
    hw_flags = hwaccel_flags(hw, (cfg.color_meta or {}).get("source_codec", ""), cfg.decode_accel)
    cmd += hw_flags
    if use_cuda and hw == "nvenc" and hw_flags:
        # Decode on the same CUDA device context as the filtergraph instead of
        # letting -hwaccel create a second context/device instance.
        cmd += ["-hwaccel_device", "cu"]
    if dec_threads and hw == "none":
        cmd += ["-threads", str(dec_threads)]
    cmd += ["-i", source]
    cmd += ["-filter_complex", encoding_graph]

    # Outputs 0..N-1 are the encoded lane files themselves.
    for i, lane in enumerate(lanes):
        cmd += ["-map", enc_inputs[i]]
        cmd += ["-an"]
        cmd += ["-c:v", encoder]
        cmd += container_tag_flags(cfg.codec, encoder)
        cmd += quality_flags(cfg.codec, hw, lane.crf, lane.bitrate_kbps)
        cmd += preset_flags(cfg.codec, hw, cfg.preset)
        cmd += resolve_pix_fmt(cfg.color_meta, encoder, cfg.force_pix_fmt)
        cmd += build_color_flags(cfg.color_meta, encoder, cfg.preserve_hdr)

        if cfg.keyframe_interval > 0:
            cmd += ["-g", str(cfg.keyframe_interval)]
            if hw not in ("nvenc", "videotoolbox", "qsv", "amf"):
                cmd += ["-keyint_min", str(cfg.keyframe_interval)]

        if cfg.threads > 0:
            cmd += ["-threads", str(cfg.threads)]
        elif lane_threads and not is_hw_encoder(encoder):
            cmd += ["-threads", str(lane_threads)]

        if fps_num > 0 and lane.output_path.lower().endswith(".mp4"):
            cmd += ["-video_track_timescale", str(fps_num)]

        cmd.append(lane.output_path)

    # Decode each encoded output back into the filtergraph (stream 0 = video).
    for i in range(n):
        cmd += ["-dec", f"{i}:0"]

    # Final null output drives the VMAF/PSNR/SSIM measurements.
    cmd += ["-filter_complex", vmaf_graph]
    for i in range(n):
        cmd += ["-map", f"[vmaf{i}]"]
    for m in metric_maps:
        cmd += ["-map", m]
    cmd += ["-an", "-f", "null", "-"]

    log_prefix = "(HDR PQ→linear→BT.709 normalisation) " if hdr else ""
    log.info(
        "Multi-lane encode + in-loop VMAF %s: %d lanes [%s] …",
        log_prefix, n, ", ".join(l.label for l in lanes),
    )

    result = run_ffmpeg_guarded(cmd, cfg, hw_gate=True, cuda_gate=use_cuda, hw_sessions=n)

    # ── Parse results ─────────────────────────────────────────────────────────
    outcomes = {}

    if result.returncode != 0:
        log.warning(
            "In-loop CUDA VMAF encode failed (returncode=%d). "
            "Retrying with encode_multilane() + parallel CPU VMAF.",
            result.returncode,
        )
        log.debug("FFmpeg stderr:\n%s", result.stderr[-3000:])
        if cfg.vmaf_model and is_vmaf_model_error(result.stderr):
            # Model load failure is not a CUDA runtime failure; skip the bad
            # model for the rest of the run and keep CUDA enabled.
            mark_vmaf_model_failed(
                cfg.ffmpeg_path, cfg.vmaf_model, f"returncode={result.returncode}",
            )
        elif use_cuda:
            mark_vmaf_cuda_failed(
                cfg.ffmpeg_path, f"returncode={result.returncode}",
                stderr=result.stderr,
            )
        for psnr_stats, ssim_stats in stats_by_path.values():
            safe_remove(psnr_stats)
            safe_remove(ssim_stats)
        # Graceful fallback to two-pass approach
        return _measure_lanes_parallel()

    for lane in lanes:
        encode_ok = (
            os.path.exists(lane.output_path)
            and os.path.getsize(lane.output_path) > 0
        )
        vmaf_data = {}
        if encode_ok and lane.vmaf_log_path and os.path.exists(lane.vmaf_log_path):
            try:
                vmaf_data = parse_vmaf_log(lane.vmaf_log_path)
            except Exception as e:
                log.warning("Could not parse VMAF log %s: %s", lane.vmaf_log_path, e)
        if separate_metrics:
            psnr_stats, ssim_stats = stats_by_path.get(lane.output_path, ("", ""))
            vmaf_data = merge_stats_metrics(
                vmaf_data,
                psnr_stats if cfg.enable_psnr else "",
                ssim_stats if cfg.enable_ssim else "",
            )
        for stats_path in stats_by_path.get(lane.output_path, ("", "")):
            if stats_path:
                safe_remove(stats_path)

        br = (
            _lane_bitrate_kbps(
                cfg, lane.output_path, logical_offset_frames, logical_frame_count,
            )
            if encode_ok else 0.0
        )

        vmaf_score = vmaf_data.get("vmaf")
        log.info(
            "  %-12s  encode_ok=%-5s  VMAF=%-6s  %.0f kbps",
            lane.label,
            str(encode_ok),
            f"{vmaf_score:.2f}" if vmaf_score is not None else "—",
            br,
        )

        outcomes[lane.output_path] = {
            "encode_ok":    encode_ok,
            "vmaf":         vmaf_score,
            "psnr":         vmaf_data.get("psnr"),
            "ssim":         vmaf_data.get("ssim"),
            "psnr_frames":  vmaf_data.get("psnr_frames", []),
            "bitrate_kbps": br,
        }

    return outcomes
