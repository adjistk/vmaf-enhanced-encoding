"""CPU thread budgeting and hardware-encoder detection."""

import os
from typing import Optional

from ..models import EvalConfig


def is_hw_encoder(encoder: str) -> bool:
    """Return True if the resolved FFmpeg encoder name is a hardware encoder."""
    return (encoder or "").endswith(("_nvenc", "_qsv", "_amf", "_videotoolbox"))


def thread_total(cfg: "EvalConfig") -> Optional[int]:
    """Total per-process CPU thread budget when cfg.threads is not explicit."""
    if int(getattr(cfg, "threads", 0) or 0) > 0:
        return None
    cpus = os.cpu_count() or 1
    workers = max(1, int(getattr(cfg, "parallel_jobs", 1) or 1))
    return max(1, cpus // workers)


def thread_plan(cfg: "EvalConfig", lanes: int = 1) -> tuple:
    """Split one process's thread budget across decode, filters and encoder lanes.

    Returns (decoder_threads, filter_threads, lane_threads).  When cfg.threads
    is explicit, decoder/filter auto-budget is disabled (None, None, threads)
    to preserve the previous user-controlled behaviour.
    """
    total = thread_total(cfg)
    if total is None:
        return None, None, int(cfg.threads)
    decode = max(1, total // 4)
    filt = max(1, total // 4)
    enc_pool = max(1, total - decode - filt)
    lane = max(1, enc_pool // max(1, int(lanes or 1)))
    return decode, filt, lane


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
