"""CPU thread budgeting and hardware-encoder detection."""

import os
from typing import Optional

from ..models import EvalConfig


def is_hw_encoder(encoder: str) -> bool:
    """Return True if the resolved FFmpeg encoder name is a hardware encoder."""
    return (encoder or "").endswith(("_nvenc", "_qsv", "_amf", "_videotoolbox"))


# Maximum encoder lanes per FFmpeg process for hardware encoders.  NVENC has a
# driver-level concurrent session ceiling (~11 measured on consumer GPUs) and
# wider in-loop CUDA VMAF sweeps have been observed failing; 8 lanes per batch
# stays safely below the ceiling while keeping decode sharing effective.
MAX_HW_LANES_PER_BATCH = 8


def max_hw_lanes_per_batch(cfg: "EvalConfig", encoder: str) -> int:
    """Return the lane limit for one hardware-encoder FFmpeg process.

    Software encoders return 0 (no batching).  NVENC also respects a lower
    configured --hw-encoder-sessions value so a user-imposed session cap is
    not exceeded by a single multi-lane process.
    """
    if not is_hw_encoder(encoder):
        return 0
    if (getattr(cfg, "hw_accel", "") or "") == "nvenc":
        configured = int(
            getattr(cfg, "hw_encoder_sessions", MAX_HW_LANES_PER_BATCH)
            or MAX_HW_LANES_PER_BATCH
        )
        return max(1, min(configured, MAX_HW_LANES_PER_BATCH))
    return MAX_HW_LANES_PER_BATCH


def split_lane_batches(cfg: "EvalConfig", encoder: str, lanes: list) -> list:
    """Split lanes into sequential batches sized for hardware encoder limits."""
    limit = max_hw_lanes_per_batch(cfg, encoder)
    if limit <= 0 or len(lanes) <= limit:
        return [list(lanes)]
    return [list(lanes[i:i + limit]) for i in range(0, len(lanes), limit)]


def default_hw_encoder_jobs(hw_accel: str) -> int:
    """Default concurrent hardware-encoder processes for a backend.

    All backends start serialized.  On Apple M1 Pro, raising VideoToolbox
    concurrency to 2 let a final encode overlap the next sweep, but concurrent
    7-lane sweeps and final encodes contended for the media engine (encode time
    ~1.7-2x slower) without improving bounded-run completed-chunk throughput.
    Users on longer clips can still opt in with --hw-encoder-jobs 2.
    """
    return 1


def thread_total(cfg: "EvalConfig") -> Optional[int]:
    """Total per-process CPU thread budget when cfg.threads is not explicit."""
    if int(getattr(cfg, "threads", 0) or 0) > 0:
        return None
    cpus = os.cpu_count() or 1
    workers = max(1, int(getattr(cfg, "parallel_jobs", 1) or 1))
    return max(1, cpus // workers)


def thread_plan(cfg: "EvalConfig", lanes: int = 1, hw_encoder: bool = False) -> tuple:
    """Split one process's thread budget across decode, filters and encoder lanes.

    Returns (decoder_threads, filter_threads, lane_threads).  When cfg.threads
    is explicit, decoder/filter auto-budget is disabled (None, None, threads)
    to preserve the previous user-controlled behaviour.

    Hardware encoder lanes need no encoder threads, so the remaining budget
    goes to the filtergraph instead of collapsing filter threads to 1 when
    ``parallel_jobs`` shrinks the per-worker total.
    """
    total = thread_total(cfg)
    if total is None:
        return None, None, int(cfg.threads)
    decode = max(1, total // 4)
    if hw_encoder:
        filt = max(1, total - decode)
        lane = 1
    else:
        filt = max(1, total // 4)
        enc_pool = max(1, total - decode - filt)
        lane = max(1, enc_pool // max(1, int(lanes or 1)))
    return decode, filt, lane


def vmaf_lane_plan(cfg: "EvalConfig", lanes: int = 1) -> tuple:
    """Plan CPU-VMAF lane measurement across the process-wide lane pool.

    CPU libvmaf is single-threaded per filter instance, so throughput comes
    from running each lane in its own FFmpeg process instead of N libvmaf
    filters in one filtergraph.  The lane pool is shared by all chunk workers
    and sized to the CPU count, so concurrency is bounded by cores rather than
    per-chunk fixed batches (no 4+3 straggler batch when a chunk has 7 lanes).
    Each measurement process gets a 1-thread budget to avoid oversubscribing
    decoder/filter threads across the pool.

    Returns (pool_workers, per_process_thread_budget).
    """
    cpus = os.cpu_count() or 1
    return max(1, cpus), 1


def with_input_threads(args: list, threads: Optional[int]) -> list:
    """Insert decoder -threads before the first -i in an input argument list."""
    if not threads:
        return list(args)
    out = list(args)
    try:
        idx = out.index("-i")
    except ValueError:
        return out
    out[idx:idx] = ["-threads", str(threads)]
    return out
