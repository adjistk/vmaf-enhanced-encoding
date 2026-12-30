"""Core data models shared across the pipeline."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class QualityResult:
    """Holds quality metrics for a single encoded variant."""
    label: str                     # e.g. "500kbps" or "crf18"
    bitrate_kbps: float            # measured bitrate
    target_bitrate_kbps: Optional[float] = None  # requested bitrate (if ABR)
    crf: Optional[int] = None      # CRF value (if CRF mode)

    # Per-metric scores (mean over all frames)
    vmaf: Optional[float] = None
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    avqt: Optional[float] = None

    # Per-frame VMAF tail statistics (from vmaf_frames)
    vmaf_p1: Optional[float] = None
    vmaf_p5: Optional[float] = None
    vmaf_min: Optional[float] = None

    # Per-frame data for temporal plots
    vmaf_frames: list = field(default_factory=list)
    psnr_frames: list = field(default_factory=list)
    avqt_frames: list = field(default_factory=list)

    # File size
    file_size_bytes: int = 0
    output_path: str = ""


@dataclass
class EvalConfig:
    """Pipeline configuration."""
    reference: str                 # path to reference (original) video
    output_dir: str = "./eval_output"
    codec: str = "libx264"         # libx264, libx265, libvpx-vp9, libaom-av1
    preset: str = "medium"
    bitrates_kbps: list = field(default_factory=lambda: [
        200, 500, 1000, 2000, 4000, 8000
    ])
    crfs: list = field(default_factory=lambda: [])  # if set, use CRF sweep instead
    enable_vmaf: bool = True
    enable_psnr: bool = True
    enable_ssim: bool = False
    enable_avqt: bool = False       # requires Apple AVQT tool installed
    avqt_path: str = "avqt"        # path to avqt binary
    ffmpeg_path: str = "ffmpeg"
    ffprobe_path: str = "ffprobe"
    vmaf_model: str = ""           # "" = default model; or full path to .json model
    vmaf_accel: str = "auto"       # "auto", "cuda", "cpu" — VMAF feature extraction backend
    vmaf_cuda_jobs: int = 4        # max concurrent libvmaf_cuda processes (--jobs gate)
    hw_encoder_jobs: int = 1       # max concurrent hardware-encoder FFmpeg processes (non-NVENC)
    hw_encoder_sessions: int = 8   # NVENC concurrent encode sessions (one per lane / encode process)
    threads: int = 0               # 0 = auto (per-worker / per-lane budget)
    keep_encoded: bool = False     # keep encoded files after eval
    copy_audio: bool = True        # mux source audio track into final assembled video
    hw_accel: str = "none"         # "none", "videotoolbox", "nvenc", "qsv", "amf"
    decode_accel: str = "auto"     # "auto" (follow hw_accel) or "cpu" (force software decode)
    parallel_jobs: int = 2         # parallel encode+evaluate workers
    vmaf_model_auto_done: bool = False  # internal: auto VMAF model probe already attempted
    keyframe_interval: int = 0     # 0 = encoder default; >0 forces -g N (e.g. 48 for 2s@24fps)
    force_pix_fmt: str = ""        # "" = auto (match source bit depth); or e.g. "yuv420p" / "yuv420p10le"
    preserve_hdr: bool = True      # carry through color primaries, transfer, mastering display, MaxCLL/MaxFALL
    hdr_vmaf_normalise: bool = False       # linearise PQ→BT.709 before VMAF scoring (HDR source accuracy)
    hdr_vmaf_normalise_locked: bool = False  # True when user explicitly set --hdr/--no-hdr-vmaf-normalise
    color_meta: dict = field(default_factory=dict)  # populated at runtime by probe_color_metadata()


@dataclass
class ChunkInfo:
    """
    One shot-boundary-delimited segment of the source video.

    Frame indices are the authoritative coordinates.  Timestamps are derived
    properties so that a single fps value is the sole conversion authority —
    no rounding drift accumulates across chunks.

    context_start_frame is keyframe-aligned and may be < start_frame to give
    the encoder a look-ahead preroll window without changing the logical chunk
    boundaries.  The final encoded output always contains exactly frame_count
    frames (start_frame … end_frame-1 inclusive).

    source_path is kept for the quality-sweep reference clip (stream-copy,
    approximate) and is NOT used for the final encode — that always reads from
    the original source file via cfg.reference.
    """
    index: int
    start_frame: int          # first frame owned by this chunk (inclusive)
    end_frame: int            # first frame of the NEXT chunk (exclusive)
    fps: float                # source frame rate — sole authority for time↔frame

    context_start_frame: int = 0   # keyframe-aligned decode start for encoder preroll;
                                   # equals start_frame when context is disabled
    sweep_ref_start_frame: Optional[int] = None  # source frame index of sweep clip frame 0
    source_path: str = ""     # sweep-only stream-copy reference (approximate boundary)

    # ── Derived properties (all computed from frame indices + fps) ────────────

    @property
    def start_time(self) -> float:
        return self.start_frame / self.fps if self.fps else 0.0

    @property
    def end_time(self) -> float:
        return self.end_frame / self.fps if self.fps else 0.0

    @property
    def duration(self) -> float:
        return (self.end_frame - self.start_frame) / self.fps if self.fps else 0.0

    @property
    def frame_count(self) -> int:
        """Exact logical frame count — derived from integer arithmetic, never drifts."""
        return self.end_frame - self.start_frame

    @property
    def preroll_frames(self) -> int:
        """Context frames before the logical chunk start (encoder look-ahead preroll)."""
        return max(0, self.start_frame - self.context_start_frame)

    @property
    def context_start_time(self) -> float:
        """Decode-start timestamp aligned to the context keyframe."""
        return self.context_start_frame / self.fps if self.fps else 0.0


@dataclass
class ChunkOptimResult:
    """Encoding sweep + optimal selection for a single chunk."""
    chunk: ChunkInfo
    sweep_results: list = field(default_factory=list)   # list[QualityResult]
    optimal: Optional[QualityResult] = None
    final_encoded_path: str = ""
    vmaf: Optional[float] = None
    psnr: Optional[float] = None
    bitrate_kbps: float = 0.0
    features: dict = field(default_factory=dict)        # content-complexity features from extract_shot_features()
    predicted_vmaf: Optional[float] = None              # model VMAF prediction (learned-controller mode only)


@dataclass
class DynamicOptimizerConfig:
    """Settings for the Netflix-style per-shot dynamic optimizer."""
    scene_threshold: float = 27.0      # 0–100; maps to FFmpeg scene expr (/100) or PySceneDetect directly
    min_chunk_duration: float = 2.0    # merge chunks shorter than this (seconds)
    vmaf_target: float = 93.0          # VMAF floor for optimal-encode selection
    auto_quality: bool = False         # per-chunk frame-percentile criterion + adaptive search
    tail_percentile: float = 1.0       # frame-VMAF percentile: 0=min, 1=P1, 5=P5
    tail_min_vmaf: float = 95.0        # floor for the selected percentile
    plateau_slope: float = 0.05        # mean-VMAF gain per CRF saturation threshold
    crf_search: str = "none"           # "adaptive" / "full" (resolved at runtime)
    crf_range: tuple = (10, 44)        # inclusive CRF candidate range for auto search
    training_anchor_step: int = 6      # anchor CRF spacing for auto-quality + training export
    optimize_mode: str = "crf"         # "crf" or "bitrate"
    detector: str = "ffmpeg"           # "ffmpeg" or "pyscenedetect"
    no_concat: bool = False            # skip final FFmpeg concat step
    encoder_context_duration: float = 2.0  # seconds of pre-roll context for encoder look-ahead (0 = disabled)
    export_training_data: bool = False  # extract per-chunk features only when training data is requested
    training_sweep_only: bool = False  # sweep + features only; skip final encode, final metrics, concat
    chunk_dir: str = ""                # populated at runtime (output_dir/chunks)
    keyframe_frames: list = field(default_factory=list)  # populated at runtime: source keyframe frame indices


@dataclass
class DynamicOptimizerResult:
    """Top-level result of a full dynamic optimizer run."""
    chunk_results: list = field(default_factory=list)   # list[ChunkOptimResult]
    aggregate_vmaf: Optional[float] = None
    aggregate_psnr: Optional[float] = None
    aggregate_bitrate_kbps: float = 0.0
    final_video_path: str = ""
