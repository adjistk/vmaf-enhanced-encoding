"""Learnable rate-distortion curve model for per-shot CRF prediction."""

import json
import logging
import math
from typing import Optional

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

from .training_data import consolidate_training_records

log = logging.getLogger(__name__)

# Standard FFmpeg default CRF (used as a last-resort fallback in learned controller)
DEFAULT_CRF = 23

class RDCurveModel:
    """
    Lightweight Rate-Distortion curve model for per-shot CRF prediction.

    Architecture (two-level):

      Level 1 — per-chunk curve fitting (from oracle sweep data):
        VMAF(CRF)  ≈ a + b·CRF       (linear in CRF; b < 0 — quality drops as CRF rises)
        log(rate)  ≈ c + d·CRF       (log-linear; d < 0 — rate drops exponentially with CRF)

      Level 2 — cross-chunk generalisation (requires numpy):
        Each of {a, b, c, d} is regressed against the feature vector
        [si, ti, mean_luma, luma_range, duration] using ordinary least squares.
        At inference time, a cheap FFmpeg feature pass replaces the encode sweep entirely.

    Accuracy improves with dataset size. Useful predictions emerge from as few as
    50 diverse shots; 500+ shots give broadcast-grade CRF estimates.

    Without numpy the model can still be loaded and used to return per-chunk
    curve parameters if they were saved from a training run that had numpy.
    """

    FEATURE_KEYS = ["si", "ti", "mean_luma", "luma_range", "duration"]

    def __init__(self):
        # Regression weights for each RD curve parameter: {param: [w_f0, w_f1, …, bias]}
        self._weights: dict[str, list] = {}
        self._training_count: int = 0

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, training_records: list[dict]) -> None:
        """
        Fit curve models from records loaded from a training JSONL file.
        Each record must have 'features' and 'sweep' keys (as written by
        export_training_data). The optional 'task' field identifies the source
        task; records for the same task + chunk are merged (union of sweep
        points) before fitting so supplemental/add-training-data runs never
        duplicate a chunk. Requires numpy.

        VMAF(CRF) model (quadratic):
            VMAF(CRF)  ≈ a + b·CRF + e·CRF²

        A quadratic fit captures the sigmoidal curvature of real VMAF-CRF
        curves (saturation near 100 at low CRF, floor at high CRF) much
        better than a linear fit, particularly near the high-quality operating
        point (target VMAF 90+) where linear models under-predict quality and
        recommend CRFs that are lower than necessary.

        Chunks with only 2 sweep points fall back to a linear fit (e=0); the
        regression still learns a valid predictor, it just has less curvature
        information for those records.

        Rate model (log-linear, unchanged):
            log(rate(CRF)) ≈ c + d·CRF
        """
        if not HAS_NUMPY:
            raise RuntimeError(
                "numpy is required for RDCurveModel.fit().  pip install numpy"
            )

        # 同一 task + chunk 的补充扫描记录先合并 sweep 点，避免重复加权
        training_records = consolidate_training_records(training_records)

        per_chunk: list[dict] = []
        for rec in training_records:
            feats = rec.get("features", {})
            sweep = rec.get("sweep", [])

            crfs = np.array([s["crf"]         for s in sweep], dtype=float)
            vmaf = np.array([s["vmaf"]         for s in sweep], dtype=float)
            rate = np.array([s["bitrate_kbps"] for s in sweep], dtype=float)

            if len(crfs) < 2:
                continue   # need ≥2 points to fit any curve

            # VMAF(CRF) ≈ a + b·CRF + e·CRF²
            # Degree: quadratic when ≥3 sweep points, linear for exactly 2
            # (polyfit with deg=2 returns [e, b, a]; deg=1 returns [b, a])
            vmaf_deg    = min(2, len(crfs) - 1)
            vmaf_coeffs = np.polyfit(crfs, vmaf, vmaf_deg)
            if vmaf_deg == 2:
                e_v = float(vmaf_coeffs[0])
                b_v = float(vmaf_coeffs[1])
                a_v = float(vmaf_coeffs[2])
            else:
                e_v = 0.0
                b_v = float(vmaf_coeffs[0])
                a_v = float(vmaf_coeffs[1])

            # log(rate(CRF)) = c + d·CRF  — guard against non-positive rates
            valid = rate > 0
            if valid.sum() < 2:
                continue
            rate_coeffs = np.polyfit(crfs[valid], np.log(rate[valid]), 1)  # [d, c]
            d_r, c_r = float(rate_coeffs[0]), float(rate_coeffs[1])

            fv = self._feature_vector(feats)
            if fv is None:
                continue   # a required feature was None — skip record

            per_chunk.append({"fv": fv, "a": a_v, "b": b_v, "e": e_v, "c": c_r, "d": d_r})

        if not per_chunk:
            raise ValueError(
                "No valid training records (each chunk needs ≥2 CRF sweep points "
                "and all feature keys present)."
            )

        # Build design matrix X: rows = chunks, cols = [features…, bias=1]
        # "e" is the new quadratic VMAF term; "c"/"d" remain the rate params
        X = np.array([p["fv"] for p in per_chunk])   # shape (N, n_features+1)
        for param in ("a", "b", "e", "c", "d"):
            y = np.array([p[param] for p in per_chunk])
            w, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            self._weights[param] = w.tolist()

        quad_count = sum(1 for p in per_chunk if abs(p["e"]) > 1e-8)
        self._training_count = len(per_chunk)
        log.info(
            "RDCurveModel fitted: %d chunks  quadratic=%d  features=%s",
            self._training_count, quad_count, self.FEATURE_KEYS,
        )

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_curve_params(self, features: dict) -> Optional[dict]:
        """
        Predict (a, b, e, c, d) RD curve parameters for a chunk described by features.

        VMAF params:  a (intercept), b (linear CRF coefficient), e (quadratic CRF coefficient)
        Rate params:  c (log-rate intercept), d (log-rate CRF coefficient)

        Returns None if the model has not been fitted or a required feature is missing.
        Version-1 models (no 'e' weights) return a dict without 'e'; callers use
        p.get('e', 0.0) so they degrade gracefully to linear VMAF prediction.
        """
        if not self._weights:
            return None
        fv = self._feature_vector(features)
        if fv is None:
            return None
        if not HAS_NUMPY:
            return None
        fv_np = np.array(fv)
        return {p: float(np.dot(np.array(w), fv_np)) for p, w in self._weights.items()}

    def predict_vmaf(self, features: dict, crf: float) -> Optional[float]:
        """Predict VMAF score for given content features at a given CRF.

        Uses the quadratic model: VMAF = a + b·CRF + e·CRF².
        Falls back to linear (e=0) for version-1 models that have no 'e' weights.
        """
        p = self.predict_curve_params(features)
        if p is None:
            return None
        e = p.get("e", 0.0)
        vmaf = p["a"] + p["b"] * crf + e * crf * crf
        return max(0.0, min(100.0, vmaf))

    def predict_rate_kbps(self, features: dict, crf: float) -> Optional[float]:
        """Predict bitrate (kbps) for given content features at a given CRF."""
        import math
        p = self.predict_curve_params(features)
        if p is None:
            return None
        try:
            return math.exp(p["c"] + p["d"] * crf)
        except OverflowError:
            return None

    def predict_crf(
        self,
        features: dict,
        vmaf_target: float,
        crf_range: tuple = (12, 45),
    ) -> Optional[int]:
        """
        Predict the lowest CRF that achieves vmaf_target.

        Inverts the quadratic VMAF(CRF) model:
            e·CRF² + b·CRF + (a − vmaf_target) = 0

        For version-1 models (e≈0) this reduces to the linear formula.
        When two real roots exist both candidates are evaluated; the one whose
        predicted VMAF is closest to the target is returned (handles the rare
        case where two CRF values on the curve produce similar quality scores).
        Result is clamped to crf_range and rounded to the nearest integer.
        """
        import math as _math
        p = self.predict_curve_params(features)
        if p is None:
            return None

        a, b, e = p["a"], p["b"], p.get("e", 0.0)
        lo, hi  = crf_range
        if not (_math.isfinite(a) and _math.isfinite(b) and _math.isfinite(e)):
            return None

        if abs(e) < 1e-8:
            # Linear model (version-1 weights or degenerate quadratic)
            if abs(b) < 1e-6:
                return None   # flat curve — cannot invert
            raw = (vmaf_target - a) / b
            return int(round(max(lo, min(hi, raw))))

        # Quadratic: e·CRF² + b·CRF + (a - vmaf_target) = 0
        disc = b * b - 4.0 * e * (a - vmaf_target)
        if not _math.isfinite(disc) or disc < 0:
            # No real root — curve never crosses vmaf_target in the reals.
            # Clamp to the end of the range that maximises predicted quality.
            return lo if self.predict_vmaf(features, lo) >= vmaf_target else hi

        sqrt_disc = _math.sqrt(disc)
        root1 = (-b + sqrt_disc) / (2.0 * e)
        root2 = (-b - sqrt_disc) / (2.0 * e)
        roots = [r for r in (root1, root2) if _math.isfinite(r)]
        if not roots:
            return None

        # Pick the root closest to the target VMAF after clamping to [lo, hi]
        def _score(r: float) -> float:
            c = max(lo, min(hi, r))
            return abs(a + b * c + e * c * c - vmaf_target)

        raw = min(roots, key=_score)
        return int(round(max(lo, min(hi, raw))))

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Serialise model weights to a JSON file (format version 2)."""
        data = {
            "version":        2,   # v2 adds 'e' quadratic VMAF weight; v1 had a,b,c,d only
            "feature_keys":   self.FEATURE_KEYS,
            "weights":        self._weights,
            "training_count": self._training_count,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        log.info("RDCurveModel saved → %s  (trained on %d chunks)", path, self._training_count)

    @classmethod
    def load(cls, path: str) -> "RDCurveModel":
        """Deserialise model from a JSON file produced by save().

        Backward-compatible: version-1 files (no 'e' weight key) load without
        error.  predict_vmaf / predict_crf use p.get('e', 0.0) so they
        automatically fall back to linear VMAF prediction for v1 models.
        """
        with open(path) as f:
            data = json.load(f)
        file_keys = data.get("feature_keys")
        if file_keys is not None and list(file_keys) != list(cls.FEATURE_KEYS):
            raise ValueError(
                f"Model feature_keys {list(file_keys)} do not match current "
                f"FEATURE_KEYS {list(cls.FEATURE_KEYS)}; re-train the model with current code."
            )
        m = cls()
        m._weights        = data["weights"]
        m._training_count = data.get("training_count", 0)
        file_ver          = data.get("version", 1)
        log.info(
            "RDCurveModel loaded: %s  version=%d  trained on %d chunks",
            path, file_ver, m._training_count,
        )
        if file_ver < 2:
            log.warning(
                "Model file is version %d (pre-quadratic). Predictions will use "
                "linear VMAF(CRF) only. Re-train with current code for quadratic accuracy.",
                file_ver,
            )
        return m

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _feature_vector(self, features: dict) -> Optional[list]:
        """
        Build [si, ti, mean_luma, luma_range, duration, 1.0] from a features dict.
        The trailing 1.0 is the bias term so the lstsq solution absorbs the intercept.
        Returns None if any required key is missing or None.
        """
        vals = []
        for key in self.FEATURE_KEYS:
            v = features.get(key)
            if v is None:
                return None   # incomplete feature vector — skip
            vals.append(float(v))
        vals.append(1.0)   # bias term
        return vals
