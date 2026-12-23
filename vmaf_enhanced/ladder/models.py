"""Ladder data models and default configuration."""

from dataclasses import dataclass, field


# Standard resolution profiles — width × height pairs.
# Heights are the canonical label (720p, 1080p etc.).
RESOLUTION_PROFILES = {
    240:  (426,  240),
    360:  (640,  360),
    480:  (854,  480),
    540:  (960,  540),
    720:  (1280, 720),
    1080: (1920, 1080),
    1440: (2560, 1440),
    2160: (3840, 2160),
}


def _rendition_dimensions(
    target_height: int,
    source_width: int,
    source_height: int,
) -> tuple:
    """
    Return (width, height) for a ladder rendition, preserving the source aspect
    ratio (width rounded to an even pixel count) so non-16:9 sources are never
    stretched.  16:9 sources still resolve to the standard profile dimensions.
    """
    if source_width > 0 and source_height > 0:
        width = int(round((source_width * target_height / source_height) / 2.0)) * 2
        width = max(2, width)
        if target_height <= source_height:
            width = min(width, source_width - (source_width % 2) or source_width)
        return width, target_height
    return RESOLUTION_PROFILES.get(target_height, (target_height * 16 // 9, target_height))

# Default VMAF targets that define the ladder rungs.
# These correspond roughly to: low / medium / good / excellent / premium.
DEFAULT_VMAF_TARGETS = [65.0, 75.0, 85.0, 92.0, 95.0]

# Default resolutions to include in the ladder surface scan.
DEFAULT_RESOLUTIONS = [360, 540, 720, 1080]

# CRF range for the surface prediction scan.
CRF_SCAN_RANGE = (16, 34)   # integer CRF values evaluated during surface scan
CRF_SCAN_STEP  = 1


@dataclass
class LadderRung:
    """
    A single rendition in the content-adaptive bitrate ladder.

    Each rung targets a specific VMAF quality level at a specific resolution.
    The per_chunk_crfs dict records the per-shot CRF assignments — different
    shots within the same rung use different CRF values to maintain consistent
    perceptual quality rather than constant bitrate.
    """
    resolution_height: int          # e.g. 720
    resolution_width:  int          # e.g. 1280
    vmaf_target:       float        # quality target this rung was designed for
    predicted_vmaf:    float        # mean predicted VMAF across the title
    predicted_bitrate_kbps: float   # mean predicted bitrate (harmonic mean weighted by duration)
    per_chunk_crfs:    dict = field(default_factory=dict)  # {chunk_index: crf}

    @property
    def label(self) -> str:
        return f"{self.resolution_height}p_{int(self.predicted_bitrate_kbps)}kbps"

    @property
    def resolution_str(self) -> str:
        return f"{self.resolution_width}x{self.resolution_height}"


@dataclass
class LadderResult:
    """Output of LadderGenerator.generate()."""
    source_path:   str
    rungs:         list   # list[LadderRung], sorted by bitrate ascending
    source_width:  int    = 0
    source_height: int    = 0
    source_fps:    float  = 0.0
    source_codec:  str    = ""
    encoding_codec: str   = "libx264"
    video_range:   str    = "SDR"   # SDR, PQ, or HLG
    duration_s:    float  = 0.0
    chunk_count:   int    = 0
    generation_time_s: float = 0.0
    # Runtime context reused by --encode (not serialised to ladder.json)
    chunks:        list   = field(default_factory=list, repr=False)
    color_meta:    dict   = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict:
        return {
            "source":          self.source_path,
            "source_codec":    self.source_codec,
            "encoding_codec":  self.encoding_codec,
            "video_range":     self.video_range,
            "resolution":      f"{self.source_width}x{self.source_height}",
            "fps":             self.source_fps,
            "duration_s":      round(self.duration_s, 3),
            "chunk_count":     self.chunk_count,
            "generation_time_s": round(self.generation_time_s, 2),
            "rungs": [
                {
                    "label":               r.label,
                    "resolution":          r.resolution_str,
                    "vmaf_target":         r.vmaf_target,
                    "predicted_vmaf":      round(r.predicted_vmaf, 2),
                    "predicted_bitrate_kbps": round(r.predicted_bitrate_kbps, 1),
                    "per_chunk_crfs":      r.per_chunk_crfs,
                }
                for r in self.rungs
            ],
        }


@dataclass
class SurfacePoint:
    """One operating point on the RD surface: (resolution, CRF) → (VMAF, bitrate)."""
    resolution_height: int
    resolution_width:  int
    crf:               int
    vmaf:              float   # mean predicted VMAF across all chunks
    bitrate_kbps:      float   # mean predicted bitrate across all chunks
    per_chunk_crfs:    dict = field(default_factory=dict)  # {chunk_index: crf}
