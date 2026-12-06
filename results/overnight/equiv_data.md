## B. Gaps as equivalent data

Anchors: RAND at F (mean of 5 seeds) and FULL at 5×F (seed 0 only). Main loss: RAND 0.8573 (seed sd 0.0005), FULL 0.8256, so b = 0.0137 per doubling of data. Cluster-balanced loss: RAND 0.9355 (sd 0.0010), FULL 0.8975, b = 0.0164. Equivalent data = the amount RAND would need for the method's loss, as a multiple of F, assuming a fixed change per doubling between and beyond the anchors.

**Seed noise in the same units:** RAND's own seed sd is worth a factor of 1.026 in data (main loss) and 1.042 (cluster-balanced): one seed standard deviation of RAND is worth about 3% / 4% more or less data.

**Extrapolation:** every method at or above RAND maps to F or below, outside the two anchors (F and 5F); only better-than-RAND gaps are interpolated. On the main loss 16 of 16 methods are extrapolated; on the cluster-balanced loss 12 of 16. FULL is a single seed, so b itself carries RAND's and FULL's seed noise (one RAND sd moves b by about 2%).

| Method | Seeds | Main gap | Equivalent data (seed range) | Cluster-bal. gap | Equivalent data (seed range) |
|---|---|---|---|---|---|
| T-EXCESS | 3 | +0.0000 | 1.00×F (0.96–1.04) | −0.0011 | 1.05×F (0.97–1.11) (interp.) |
| T-LEARN | 5 | +0.0000 | 1.00×F (0.95–1.06) | −0.0030 | 1.14×F (1.09–1.22) (interp.) |
| UNIF | 5 | +0.0012 | 0.94×F (0.90–0.98) | +0.0010 | 0.96×F (0.88–1.04) |
| HIGH-LOSS | 3 | +0.0014 | 0.93×F (0.91–0.96) | +0.0002 | 0.99×F (0.92–1.05) |
| WC-Count | 5 | +0.0016 | 0.92×F (0.88–0.96) | −0.0009 | 1.04×F (1.00–1.10) (interp.) |
| WC-Adam | 3 | +0.0016 | 0.92×F (0.89–0.95) | −0.0008 | 1.03×F (0.96–1.09) (interp.) |
| GOLD-ref | 3 | +0.0016 | 0.92×F (0.89–0.95) | +0.0017 | 0.93×F (0.87–0.98) |
| GOLD-solve | 3 | +0.0031 | 0.85×F (0.85–0.86) | +0.0024 | 0.90×F (0.86–0.94) |
| LP-abs | 3 | +0.0040 | 0.82×F (0.79–0.83) | +0.0027 | 0.89×F (0.84–0.92) |
| STATIC-E2H | 3 | +0.0043 | 0.81×F (0.80–0.81) | +0.0031 | 0.88×F (0.84–0.92) |
| LP-rel | 5 | +0.0047 | 0.79×F (0.76–0.82) | +0.0043 | 0.83×F (0.79–0.88) |
| LP-solve | 3 | +0.0053 | 0.76×F (0.74–0.78) | +0.0051 | 0.81×F (0.76–0.84) |
| T-LLM-BLIND | 3 | +0.0056 | 0.75×F (0.72–0.81) | +0.0074 | 0.73×F (0.65–0.83) |
| T-LLM-SHUFFLED | 3 | +0.0083 | 0.66×F (0.57–0.84) | +0.0109 | 0.63×F (0.53–0.79) |
| T-LLM | 3 | +0.0099 | 0.61×F (0.57–0.67) | +0.0121 | 0.60×F (0.53–0.65) |
| MID-PPL | 3 | +0.0167 | 0.43×F (0.42–0.43) | +0.0213 | 0.41×F (0.39–0.42) |

**Other runs considered as anchors (none usable):** the M2 tuning runs at half budget (`tune-lr4e-4` etc., RAND at 0.5×F with the same LR) measured their loss on the dev split, not the held-out set, and no RAND run at F was measured on dev, so they can't be put on this scale; the mid-run evals of RAND and FULL are not runs with a smaller budget (the LR hasn't decayed there, analysis A); the secondary-budget, τ-sensitivity and M5 runs are not RAND (or not LoRA).

**Proposal (not run):** RAND at 0.5×F on the held-out set, seeds 0–2. It adds a third anchor below F, where every worse-than-RAND method lands, and tests the fixed-per-doubling assumption there. Estimate: about half of a RAND run's training (≈ 4 of 8 GPU-min) plus the same measurement and generation evals (≈ 5–6 min), so ≈ 10 min per seed, ≈ 0.5 GPU-h for 3 seeds. Optional: 0.25×F as well (≈ 0.4 GPU-h).
