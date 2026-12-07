# D and E1: cluster reply length vs what T-LEARN and RAND-short train on (post hoc, exploratory)

## D. Per cluster (32 real clusters; shares and gaps from seeds 5–9; gaps on the balanced set)

- Reply length vs training share relative to RAND (Spearman): T-LEARN -0.67, RAND-short -0.86 (negative = more weight on short-reply clusters).
- T-LEARN's and RAND-short's per-cluster gains vs RAND line up: Spearman +0.73.
- Reply length vs per-cluster gain: T-LEARN +0.75, RAND-short +0.88 (positive = bigger gains, i.e. more negative gaps, on short-reply clusters).
- The clusters T-LEARN over-weights (≥ 1.5× RAND's share, seeds 5–9): 6; their reply-length ranks (1 = shortest of 32): 7: 4, 3: 1, 9: 15, 2: 2, 14: 10, 1: 17; of these, small clusters: 4.

| Cluster | Small | Pool share | Mean reply tokens (rank) | T-LEARN × RAND | RAND-short × RAND | T-LEARN gap | RAND-short gap |
|---|---|---|---|---|---|---|---|
| 3 | yes | 2.2% | 32 (1) | 2.44 | 1.19 | -0.0393 | -0.0183 |
| 2 |  | 3.4% | 56 (2) | 1.68 | 1.18 | -0.0051 | -0.0037 |
| 5 |  | 3.4% | 88 (3) | 1.25 | 1.03 | -0.0087 | -0.0049 |
| 7 | yes | 1.8% | 137 (4) | 3.30 | 1.07 | -0.0268 | -0.0072 |
| 24 |  | 4.8% | 174 (5) | 0.78 | 1.05 | +0.0020 | -0.0053 |
| 30 |  | 2.9% | 187 (6) | 1.13 | 1.05 | -0.0038 | -0.0050 |
| 12 | yes | 2.6% | 187 (7) | 1.46 | 1.14 | -0.0181 | -0.0142 |
| 27 |  | 3.0% | 187 (8) | 0.87 | 1.11 | -0.0125 | -0.0133 |
| 0 |  | 3.7% | 198 (9) | 1.09 | 1.00 | -0.0038 | -0.0039 |
| 14 |  | 3.3% | 212 (10) | 1.63 | 1.15 | -0.0124 | -0.0072 |
| 4 |  | 3.2% | 219 (11) | 0.83 | 1.09 | +0.0001 | -0.0053 |
| 15 |  | 2.7% | 224 (12) | 0.97 | 1.01 | -0.0006 | -0.0025 |
| 23 |  | 2.9% | 227 (13) | 1.03 | 1.07 | -0.0000 | -0.0018 |
| 22 | yes | 2.3% | 235 (14) | 1.49 | 1.12 | -0.0131 | -0.0103 |
| 9 | yes | 1.7% | 236 (15) | 1.77 | 1.02 | -0.0064 | -0.0035 |
| 28 |  | 3.9% | 266 (16) | 0.81 | 1.07 | +0.0005 | -0.0025 |
| 1 | yes | 2.1% | 293 (17) | 1.54 | 1.01 | -0.0001 | -0.0039 |
| 17 |  | 4.2% | 300 (18) | 0.52 | 1.03 | +0.0023 | -0.0037 |
| 8 |  | 3.0% | 346 (19) | 0.65 | 1.03 | +0.0008 | -0.0013 |
| 13 |  | 4.2% | 357 (20) | 0.85 | 1.00 | -0.0037 | -0.0013 |
| 21 |  | 3.3% | 372 (21) | 0.64 | 1.01 | -0.0005 | -0.0010 |
| 29 |  | 3.6% | 420 (22) | 1.11 | 0.94 | -0.0055 | -0.0021 |
| 25 | yes | 2.5% | 462 (23) | 0.83 | 1.03 | +0.0032 | -0.0022 |
| 6 | yes | 2.3% | 471 (24) | 0.95 | 0.89 | +0.0016 | -0.0006 |
| 10 |  | 2.8% | 479 (25) | 0.87 | 0.88 | +0.0006 | -0.0002 |
| 16 | yes | 2.6% | 505 (26) | 0.65 | 0.93 | +0.0076 | -0.0022 |
| 26 | yes | 1.9% | 512 (27) | 0.82 | 0.85 | +0.0027 | +0.0004 |
| 19 | yes | 1.7% | 536 (28) | 1.15 | 0.80 | -0.0003 | +0.0003 |
| 18 |  | 3.7% | 558 (29) | 0.42 | 0.78 | +0.0039 | +0.0011 |
| 11 |  | 3.6% | 563 (30) | 0.48 | 0.88 | +0.0028 | +0.0004 |
| 31 |  | 2.8% | 608 (31) | 0.55 | 0.79 | +0.0024 | +0.0011 |
| 20 |  | 4.0% | 619 (32) | 0.40 | 0.82 | +0.0028 | +0.0008 |

## E1. WC-Count score vs reply length across clusters (logged Exp 1a WC-Count runs, seeds 0–4; descriptive)

Averaged over rounds 1–7 and seeds: Spearman with the WC probes' mean reply length -0.90; with the pool's mean reply length -0.86 (negative = shorter-reply clusters score higher).

| Round | vs WC probes' reply length | vs pool reply length |
|---|---|---|
| 1 | -0.89 | -0.85 |
| 2 | -0.90 | -0.86 |
| 3 | -0.90 | -0.86 |
| 4 | -0.90 | -0.86 |
| 5 | -0.90 | -0.86 |
| 6 | -0.90 | -0.86 |
| 7 | -0.90 | -0.86 |
