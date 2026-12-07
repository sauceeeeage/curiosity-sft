# Item 6: gaps as equivalent data, with RAND at 0.5F as a third anchor

**old held-out, main loss.** RAND at 0.5F 0.8696 (3 seeds), RAND at F 0.8573 (10 seeds, sd 0.0004), FULL at 5F 0.8256. Change per doubling: 0.0123 from 0.5F to F (paired seeds: 0.0122), 0.0137 from F to 5F; ratio 0.90. One RAND seed sd = 2% of data below F.

**old held-out, cluster-balanced loss.** RAND at 0.5F 0.9516 (3 seeds), RAND at F 0.9356 (10 seeds, sd 0.0009), FULL at 5F 0.8975. Change per doubling: 0.0160 from 0.5F to F (paired seeds: 0.0159), 0.0164 from F to 5F; ratio 0.97. One RAND seed sd = 4% of data below F.

**fresh (natural / balanced), main loss.** RAND at 0.5F 0.8846 (3 seeds), RAND at F 0.8715 (10 seeds, sd 0.0005), FULL at 5F 0.8379. Change per doubling: 0.0131 from 0.5F to F (paired seeds: 0.0130), 0.0145 from F to 5F; ratio 0.91. One RAND seed sd = 3% of data below F.

**fresh (natural / balanced), cluster-balanced loss.** RAND at 0.5F 1.0006 (3 seeds), RAND at F 0.9841 (10 seeds, sd 0.0008), FULL at 5F 0.9440. Change per doubling: 0.0165 from 0.5F to F (paired seeds: 0.0165), 0.0173 from F to 5F; ratio 0.96. One RAND seed sd = 3% of data below F.

**old held-out, main loss**

| Method | Seeds | Gap to RAND | Equivalent data (x F) | Seed range (x F) | Two anchors only (x F) | Where |
|---|---|---|---|---|---|---|
| t-excess | 3 | +0.0000 | 1.00 | 0.96–1.04 | 1.00 | between 0.5F and F |
| t-learn | 10 | +0.0001 | 0.99 | 0.93–1.06 | 0.99 | between 0.5F and F |
| unif | 5 | +0.0012 | 0.93 | 0.89–0.98 | 0.94 | between 0.5F and F |
| high-loss | 3 | +0.0014 | 0.93 | 0.89–0.96 | 0.93 | between 0.5F and F |
| wc-count | 5 | +0.0016 | 0.92 | 0.87–0.95 | 0.92 | between 0.5F and F |
| wc-adam | 3 | +0.0016 | 0.92 | 0.88–0.94 | 0.92 | between 0.5F and F |
| gold-ref | 3 | +0.0016 | 0.91 | 0.88–0.94 | 0.92 | between 0.5F and F |
| gold-solve | 3 | +0.0031 | 0.84 | 0.83–0.85 | 0.85 | between 0.5F and F |
| lp-abs | 3 | +0.0040 | 0.80 | 0.77–0.82 | 0.82 | between 0.5F and F |
| static-e2h | 3 | +0.0043 | 0.79 | 0.77–0.79 | 0.81 | between 0.5F and F |
| lp-rel | 5 | +0.0047 | 0.77 | 0.74–0.80 | 0.79 | between 0.5F and F |
| lp-solve | 3 | +0.0053 | 0.74 | 0.71–0.76 | 0.76 | between 0.5F and F |
| t-llm-blind | 3 | +0.0056 | 0.73 | 0.70–0.79 | 0.75 | between 0.5F and F |
| t-llm-shuffled | 3 | +0.0083 | 0.63 | 0.54–0.82 | 0.66 | between 0.5F and F |
| t-llm | 3 | +0.0099 | 0.57 | 0.53–0.64 | 0.61 | between 0.5F and F |
| mid-ppl | 3 | +0.0167 | 0.39 | 0.38–0.39 | 0.43 | below 0.5F (extrapolated) |

**old held-out, cluster-balanced loss**

| Method | Seeds | Gap to RAND | Equivalent data (x F) | Seed range (x F) | Two anchors only (x F) | Where |
|---|---|---|---|---|---|---|
| t-learn | 10 | -0.0031 | 1.14 | 1.05–1.23 | 1.14 | between F and 5F |
| t-excess | 3 | -0.0011 | 1.05 | 0.97–1.11 | 1.05 | between F and 5F |
| wc-count | 5 | -0.0009 | 1.04 | 1.00–1.10 | 1.04 | between F and 5F |
| wc-adam | 3 | -0.0008 | 1.03 | 0.96–1.09 | 1.03 | between F and 5F |
| high-loss | 3 | +0.0002 | 0.99 | 0.92–1.05 | 0.99 | between 0.5F and F |
| unif | 5 | +0.0010 | 0.96 | 0.87–1.04 | 0.96 | between 0.5F and F |
| gold-ref | 3 | +0.0017 | 0.93 | 0.87–0.98 | 0.93 | between 0.5F and F |
| gold-solve | 3 | +0.0024 | 0.90 | 0.86–0.94 | 0.90 | between 0.5F and F |
| lp-abs | 3 | +0.0027 | 0.89 | 0.83–0.92 | 0.89 | between 0.5F and F |
| static-e2h | 3 | +0.0031 | 0.87 | 0.84–0.92 | 0.88 | between 0.5F and F |
| lp-rel | 5 | +0.0043 | 0.83 | 0.79–0.88 | 0.83 | between 0.5F and F |
| lp-solve | 3 | +0.0051 | 0.80 | 0.76–0.84 | 0.81 | between 0.5F and F |
| t-llm-blind | 3 | +0.0074 | 0.73 | 0.64–0.82 | 0.73 | between 0.5F and F |
| t-llm-shuffled | 3 | +0.0109 | 0.62 | 0.53–0.79 | 0.63 | between 0.5F and F |
| t-llm | 3 | +0.0121 | 0.59 | 0.52–0.65 | 0.60 | between 0.5F and F |
| mid-ppl | 3 | +0.0213 | 0.40 | 0.39–0.41 | 0.41 | below 0.5F (extrapolated) |

**fresh (natural / balanced), main loss**

| Method | Seeds | Gap to RAND | Equivalent data (x F) | Seed range (x F) | Two anchors only (x F) | Where |
|---|---|---|---|---|---|---|
| t-learn | 10 | -0.0000 | 1.00 | 0.93–1.09 | 1.00 | between F and 5F |

**fresh (natural / balanced), cluster-balanced loss**

| Method | Seeds | Gap to RAND | Equivalent data (x F) | Seed range (x F) | Two anchors only (x F) | Where |
|---|---|---|---|---|---|---|
| t-learn | 10 | -0.0036 | 1.15 | 1.05–1.26 | 1.15 | between F and 5F |

