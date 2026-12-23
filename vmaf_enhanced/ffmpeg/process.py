"""Process-wide FFmpeg concurrency gates and guarded subprocess execution."""

import contextlib
import logging
import subprocess
import threading

from ..models import EvalConfig

log = logging.getLogger(__name__)

# Process-wide gates: keyed per backend so every caller shares one limit.
_CONCURRENCY_GATES: dict = {}
_CONCURRENCY_GATES_LOCK = threading.Lock()


def cuda_vmaf_gate(limit: int):
    """Return the process-wide semaphore capping concurrent CUDA VMAF runs.

    The key is per backend, not per limit: the configuration is process-wide,
    and keying by limit would create independent semaphores (each with its own
    allowance) if two configs carried different values.
    """
    key = ("cuda_vmaf",)
    with _CONCURRENCY_GATES_LOCK:
        gate = _CONCURRENCY_GATES.get(key)
        if gate is None:
            gate = threading.BoundedSemaphore(max(1, int(limit or 1)))
            _CONCURRENCY_GATES[key] = gate
        return gate


def hw_encoder_gate(hw: str, limit: int):
    """Return the process-wide semaphore capping concurrent hardware-encode processes.

    Keyed per backend for the same reason as cuda_vmaf_gate().
    """
    key = ("hw_encoder", hw)
    with _CONCURRENCY_GATES_LOCK:
        gate = _CONCURRENCY_GATES.get(key)
        if gate is None:
            gate = threading.BoundedSemaphore(max(1, int(limit or 1)))
            _CONCURRENCY_GATES[key] = gate
        return gate


class SessionGate:
    """Weighted gate counting concurrent hardware-encoder sessions.

    NVENC caps concurrent encode sessions system-wide (11 measured on the dev
    RTX 4070 SUPER), while a single FFmpeg process can hold several of them:
    a multi-lane CRF sweep opens one session per lane.  Counting processes
    would block a 1-session final encode behind a 7-lane sweep even though
    7 + 1 <= 11 sessions fit.  Requests larger than the capacity wait for the
    gate to drain and then run alone, so wide sweeps that worked before are
    not rejected.
    """

    def __init__(self, capacity: int):
        self._capacity = max(1, int(capacity))
        self._used = 0
        self._cond = threading.Condition()

    @contextlib.contextmanager
    def acquire(self, sessions: int = 1):
        n = max(1, int(sessions or 1))
        with self._cond:
            if n <= self._capacity:
                while self._used + n > self._capacity:
                    self._cond.wait()
            else:
                while self._used > 0:
                    self._cond.wait()
            self._used += n
        try:
            yield
        finally:
            with self._cond:
                self._used -= n
                self._cond.notify_all()


def hw_encoder_session_gate(hw: str, capacity: int) -> SessionGate:
    """Return the process-wide session gate for *hw* (keyed per backend)."""
    key = ("hw_encoder_sessions", hw)
    with _CONCURRENCY_GATES_LOCK:
        gate = _CONCURRENCY_GATES.get(key)
        if gate is None:
            gate = SessionGate(max(1, int(capacity or 1)))
            _CONCURRENCY_GATES[key] = gate
        return gate


@contextlib.contextmanager
def hw_encoder_guard(cfg: "EvalConfig", sessions: int = 1):
    hw = getattr(cfg, "hw_accel", "none") or "none"
    if hw == "none":
        yield
        return
    if hw == "nvenc":
        capacity = max(1, int(getattr(cfg, "hw_encoder_sessions", 8) or 8))
        with hw_encoder_session_gate(hw, capacity).acquire(sessions):
            yield
        return
    limit = max(1, int(getattr(cfg, "hw_encoder_jobs", 1) or 1))
    with hw_encoder_gate(hw, limit):
        yield


def run_ffmpeg_guarded(
    cmd: list,
    cfg: "EvalConfig",
    *,
    hw_gate: bool = True,
    cuda_gate: bool = False,
    hw_sessions: int = 1,
) -> subprocess.CompletedProcess:
    """Run an FFmpeg command while honoring hardware-encoder / CUDA gates."""
    with contextlib.ExitStack() as stack:
        if hw_gate:
            stack.enter_context(hw_encoder_guard(cfg, sessions=hw_sessions))
        if cuda_gate:
            limit = max(1, int(getattr(cfg, "vmaf_cuda_jobs", 1) or 1))
            stack.enter_context(cuda_vmaf_gate(limit))
        return subprocess.run(cmd, capture_output=True, text=True)
