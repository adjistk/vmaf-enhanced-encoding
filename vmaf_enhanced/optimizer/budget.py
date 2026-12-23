"""Title-level bitrate budget allocation across chunks."""

import logging

log = logging.getLogger(__name__)


class TitleBudgetAllocator:
    """
    Distribute a title-level bit budget across shots via Lagrange multiplier search.

    Solves the convex rate-distortion optimisation problem:
        max  Σ_i  duration_i · VMAF_i(CRF_i)
        s.t. Σ_i  rate_i(CRF_i) · duration_i  ≤  total_budget_kilobits

    Via the Lagrangian decomposition (classic Everett / slope optimisation):
        For a fixed multiplier λ (price-per-kilobit):
          Each shot independently picks the CRF that maximises
            VMAF_i(CRF) − λ · rate_i(CRF)
          (duration is constant within a shot, so it factors out of the
          per-shot argmax while remaining in the budget constraint)
        Binary search on λ finds the value that makes the budget constraint tight.

    The λ=0 solution ignores rate and maximises VMAF everywhere.
    Large λ forces aggressive rate reduction across all shots.
    The binary search finds the λ* that balances quality vs budget.

    Requires a fitted RDCurveModel whose predict_vmaf() and predict_rate_kbps()
    methods return sensible values for all chunks.
    """

    def allocate(
        self,
        chunks: list,                        # list[ChunkInfo]
        chunk_features: list[dict],          # parallel list of feature dicts
        model: "RDCurveModel",
        budget_kbps: float,                  # target mean bitrate across the title
        crf_range: tuple = (12, 45),
        lambda_search_iters: int = 64,
    ) -> dict[int, int]:
        """
        Returns {chunk_index: crf} for each chunk.

        budget_kbps is the target *mean* bitrate across the entire title.
        Total bit budget = budget_kbps × total_duration  (in kilobits).
        """
        import math

        total_duration = sum(c.duration for c in chunks)
        total_budget_kb = budget_kbps * total_duration   # kbps × s = kilobits

        crf_grid = list(range(crf_range[0], crf_range[1] + 1))

        # Precompute predictions once per (chunk, CRF) — the binary search below
        # would otherwise re-run model inference on every iteration.
        per_chunk_preds: list[dict] = []
        for feats in chunk_features:
            pred_map = {}
            for crf in crf_grid:
                vmaf = model.predict_vmaf(feats, crf)
                rate = model.predict_rate_kbps(feats, crf)
                if vmaf is None or rate is None:
                    continue
                pred_map[crf] = (vmaf, rate)
            per_chunk_preds.append(pred_map)

        def best_crf_for_lambda(idx: int, lam: float) -> int:
            """CRF that maximises duration-weighted VMAF − λ·total_bits for this shot."""
            pred_map = per_chunk_preds[idx]
            if not pred_map:
                return crf_grid[-1]
            best_crf, best_score = crf_grid[-1], float("-inf")
            for crf, (vmaf, rate) in pred_map.items():
                score = vmaf - lam * rate
                if score > best_score:
                    best_score, best_crf = score, crf
            return best_crf

        def total_bits_for_lambda(lam: float) -> float:
            total = 0.0
            for idx, chunk in enumerate(chunks):
                crf = best_crf_for_lambda(idx, lam)
                pair = per_chunk_preds[idx].get(crf)
                if pair and pair[1]:
                    total += pair[1] * chunk.duration
            return total

        # ── Binary search on λ ────────────────────────────────────────────────
        # λ=0  → ignore rate → every shot picks lowest CRF → maximum bits
        # λ→∞  → rate penalty dominates → every shot picks highest CRF → minimum bits
        # Find the λ bracket where budget falls in [lam_lo, lam_hi]
        lam_lo, lam_hi = 0.0, 1.0
        # Expand upper bound until predicted rate at lam_hi ≤ budget
        for _ in range(24):
            if total_bits_for_lambda(lam_hi) <= total_budget_kb:
                break
            lam_hi *= 4.0

        for _ in range(lambda_search_iters):
            lam_mid = (lam_lo + lam_hi) / 2.0
            if total_bits_for_lambda(lam_mid) > total_budget_kb:
                lam_lo = lam_mid   # too many bits → increase penalty
            else:
                lam_hi = lam_mid   # within budget → can afford lower penalty

        lam_star = (lam_lo + lam_hi) / 2.0

        # ── Compute final per-chunk CRF assignments at λ* ─────────────────────
        assignments: dict[int, int] = {}
        pred_bits = 0.0
        for idx, chunk in enumerate(chunks):
            crf = best_crf_for_lambda(idx, lam_star)
            assignments[chunk.index] = crf
            vmaf_pred, rate_pred = per_chunk_preds[idx].get(crf, (None, None))
            rate = rate_pred or 0.0
            pred_bits += rate * chunk.duration
            log.debug(
                "[Chunk %04d] Allocator → CRF %d  pred VMAF=%.1f  pred rate=%.0f kbps",
                chunk.index, crf, vmaf_pred or 0, rate,
            )

        pred_mean_rate = pred_bits / total_duration if total_duration > 0 else 0.0
        log.info(
            "TitleBudgetAllocator: λ*=%.6f  pred_mean_rate=%.0f kbps  budget=%.0f kbps",
            lam_star, pred_mean_rate, budget_kbps,
        )
        return assignments
