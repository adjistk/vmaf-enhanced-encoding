"""CPU metric filter-graph builders."""

from ..ffmpeg.filters import filter_path


def build_window_filter(offset_frames: int, frame_count: int, color_meta=None) -> str:
    """Build a filter chain trimming both inputs to one logical frame window.

    Keeps frames ``[offset_frames, offset_frames + frame_count)`` and rewrites
    timestamps as frame indices so framesync pairs the same source/encoded
    frames even when the input container uses a different timebase.
    """
    if frame_count is None or frame_count <= 0:
        return ""
    offset = max(0, int(offset_frames or 0))
    meta = color_meta or {}
    fps_num = int(meta.get("fps_num") or 0)
    fps_den = int(meta.get("fps_den") or 1)
    if fps_num > 0:
        ts_norm = f"settb=expr=1/{fps_num},setpts=N*{fps_den}"
    else:
        ts_norm = "setpts=PTS-STARTPTS"
    return f"trim=start_frame={offset}:end_frame={offset + frame_count},{ts_norm}"


def build_cpu_metric_filter_parts(
    dist_label: str,
    ref_label: str,
    need_psnr: bool,
    need_ssim: bool,
    psnr_stats: str = "",
    ssim_stats: str = "",
    suffix: str = "",
) -> tuple:
    """Build CPU psnr/ssim filter branches from CPU frame labels.

    Used when VMAF runs on CUDA: libvmaf_cuda does not reliably support the
    psnr / float_ssim feature extractors, so VMAF stays on the GPU while
    PSNR/SSIM are computed by FFmpeg's standalone filters on CPU copies of
    the same frames.  Returns (filter_parts, output_maps).
    """
    parts = []
    maps = []
    if not (need_psnr or need_ssim):
        return parts, maps

    if need_psnr and need_ssim:
        parts.append(f"{dist_label}split=2[dist_p{suffix}][dist_s{suffix}]")
        parts.append(f"{ref_label}split=2[ref_p{suffix}][ref_s{suffix}]")
        d_p, r_p = f"[dist_p{suffix}]", f"[ref_p{suffix}]"
        d_s, r_s = f"[dist_s{suffix}]", f"[ref_s{suffix}]"
    elif need_psnr:
        d_p, r_p = dist_label, ref_label
        d_s = r_s = ""
    else:
        d_s, r_s = dist_label, ref_label
        d_p = r_p = ""

    if need_psnr:
        parts.append(
            f"{d_p}{r_p}psnr=stats_file={filter_path(psnr_stats)}[psnr_out{suffix}]"
        )
        maps.append(f"[psnr_out{suffix}]")
    if need_ssim:
        parts.append(
            f"{d_s}{r_s}ssim=stats_file={filter_path(ssim_stats)}[ssim_out{suffix}]"
        )
        maps.append(f"[ssim_out{suffix}]")
    return parts, maps
