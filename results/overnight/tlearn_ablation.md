## E. T-LEARN cost and input ablation

### Cost breakdown (logged, main pool, seeds 0–4)

T-LEARN's charged overhead is 4.75% of its charged FLOPs (seed range 4.62–4.91%):

| Category | % of charged FLOPs (mean) | GPU seconds per run (mean) |
|---|---|---|
| Probe forward passes (loss probes and the forward half of the WC probes) | 3.17% | 17.8 |
| WC backward passes | 1.58% | 18.7 |
| Teacher (ridge fit and prediction) | 4.86e-09% (1.25e+06 FLOPs) | 0.0 (CPU, not timed on the GPU) |

So the overhead is all measuring; the teacher itself is negligible. For reference, training used 458 GPU-s per run.

### Offline replay of the teacher (main pool, the 5 WC-Count runs)

Replay check: feeding the real T-LEARN runs' own probe sets and observations through the reconstructed inputs reproduces their logged predictions to within 0.0e+00 (largest difference, 30 rounds × seeds).

Measuring cost, from T-LEARN's own logs: round 1 (every cluster) costs 2.14% of F and each later cluster measurement 0.048% of F (rounds 2–7 cost ÷ clusters measured), so the full version reproduces T-LEARN's logged 4.75%. Real T-LEARN runs measured 88 clusters per run over rounds 1–7 (replay of the full version: 88). The WC-Count runs' mean cost per measurement is higher (0.063% of F; T-LEARN's top-predicted clusters have cheaper probes); with that rate the costs would be about 15% higher, which changes no ranking.

Rank correlation = Spearman between the scores a version selects with (measured where it measures, predicted elsewhere) and the true WC-Count, over the active clusters, averaged over rounds 1–7, seeds and 20 replay draws (the random probe picks). 'Mix differing' = total-variation distance between the training mixes (rank-normalize, softmax τ = 0.5, ε = 0.1), i.e. the share of the mix that would go elsewhere.

| Version | Inputs | Rank corr. (rounds 1–7) | seed range | Rounds 2–7 | Mix differing from full T-LEARN | Mix differing from WC-Count | Measuring cost (% of F) |
|---|---|---|---|---|---|---|---|
| full T-LEARN (all inputs) | 37 | 0.885 | 0.851 to 0.901 | 0.866 | 0.0% | 6.7% | 4.75 |
| without topic | 5 | 0.621 | 0.572 to 0.648 | 0.558 | 13.9% | 14.3% | 4.75 |
| without last2 | 35 | 0.890 | 0.856 to 0.906 | 0.872 | 0.8% | 6.4% | 4.75 |
| without since | 36 | 0.928 | 0.903 to 0.942 | 0.915 | 4.4% | 4.9% | 4.75 |
| without budget | 36 | 0.804 | 0.771 to 0.824 | 0.771 | 4.4% | 9.0% | 4.75 |
| without left | 36 | 0.842 | 0.813 to 0.869 | 0.816 | 4.2% | 7.7% | 4.75 |
| topic only | 32 | 0.744 | 0.691 to 0.778 | 0.701 | 11.2% | 10.6% | 4.75 |
| last2 only | 2 | 0.264 | 0.259 to 0.270 | 0.142 | 22.7% | 23.1% | 4.75 |
| since only | 1 | 0.386 | 0.377 to 0.401 | 0.284 | 16.5% | 18.5% | 4.75 |
| budget only | 1 | 0.409 | 0.385 to 0.423 | 0.311 | 16.8% | 17.5% | 4.75 |
| left only | 1 | 0.311 | 0.242 to 0.398 | 0.196 | 21.4% | 21.4% | 4.75 |
| last measured score | 2 | 0.701 | 0.649 to 0.734 | 0.651 | 12.2% | 12.2% | 4.75 |
| round-1 score forever | 0 | 0.956 | 0.915 to 0.990 | 0.948 | 6.7% | 2.9% | 2.14 |
| pretrained teacher (LOSO, free inputs) | 34 | 0.933 | 0.924 to 0.945 | 0.968 | 9.8% | 5.9% | 0.00 |

**Pre-set choice rule** (cheapest version within 0.03 of full T-LEARN's rank correlation, 0.885; ties to fewer inputs): **pretrained teacher (LOSO, free inputs)** (rank correlation 0.933, measuring cost 0.00% of F, 34 inputs, mix differing from full T-LEARN 9.8%). Named as the candidate; not run.

Caveat: the replay runs on WC-Count's trajectory, not on the trajectory each version would have produced; budget used and examples left would differ in a real run.

### Secondary: the same replay on junk20 (WC-Count seeds 0–2)

Costs as above, from tonight's junk20 T-LEARN runs (round 1 2.31% of F, later 0.050% per measurement). The last two columns are the share of each version's mix on the junk clusters (2 random-token, 2 mismatched-reply; 10% + 10% of the pool), mean over rounds 1–7. For reference, WC-Count's own mix (true scores, every cluster measured every round) puts 2.1% on random-token and 7.0% on mismatched-reply clusters.

| Version | Inputs | Rank corr. (rounds 1–7) | seed range | Rounds 2–7 | Mix differing from full T-LEARN | Mix differing from WC-Count | Measuring cost (% of F) | Mix on random-token | Mix on mismatched |
|---|---|---|---|---|---|---|---|---|---|
| full T-LEARN (all inputs) | 37 | 0.843 | 0.817 to 0.858 | 0.817 | 0.0% | 7.9% | 5.32 | 2.7% | 4.1% |
| without topic | 5 | 0.679 | 0.643 to 0.716 | 0.626 | 11.4% | 12.7% | 5.32 | 2.3% | 4.2% |
| without last2 | 35 | 0.845 | 0.822 to 0.858 | 0.820 | 1.3% | 7.7% | 5.32 | 2.7% | 4.1% |
| without since | 36 | 0.876 | 0.853 to 0.890 | 0.855 | 4.2% | 6.9% | 5.32 | 2.6% | 4.0% |
| without budget | 36 | 0.763 | 0.743 to 0.778 | 0.723 | 5.1% | 10.1% | 5.32 | 3.1% | 4.2% |
| without left | 36 | 0.795 | 0.770 to 0.808 | 0.761 | 5.4% | 8.8% | 5.32 | 3.1% | 4.1% |
| topic only | 32 | 0.672 | 0.621 to 0.715 | 0.618 | 11.0% | 12.6% | 5.32 | 3.3% | 3.9% |
| last2 only | 2 | 0.311 | 0.232 to 0.442 | 0.196 | 22.0% | 21.7% | 5.32 | 4.0% | 5.7% |
| since only | 1 | 0.408 | 0.376 to 0.445 | 0.309 | 17.9% | 18.1% | 5.32 | 4.3% | 5.3% |
| budget only | 1 | 0.398 | 0.387 to 0.409 | 0.298 | 17.5% | 17.3% | 5.32 | 4.5% | 5.5% |
| left only | 1 | 0.543 | 0.518 to 0.582 | 0.467 | 14.7% | 15.6% | 5.32 | 2.5% | 4.3% |
| last measured score | 2 | 0.708 | 0.645 to 0.755 | 0.659 | 13.1% | 12.3% | 5.32 | 2.6% | 6.2% |
| round-1 score forever | 0 | 0.988 | 0.981 to 0.992 | 0.986 | 8.3% | 2.8% | 2.31 | 2.1% | 7.0% |
| pretrained teacher (LOSO, free inputs) | 34 | 0.759 | 0.733 to 0.773 | 0.818 | 11.4% | 10.4% | 0.00 | 2.2% | 2.5% |

Same rule on junk20 (not a decision, for comparison): round-1 score forever (rank correlation 0.988 vs full 0.843).
