# Gaps vs trained example length and count (exploratory, post hoc; old held-out set, all seeds)

Rank correlation across the 19 methods (Spearman): mean trained length vs main gap 0.76, vs topic-balanced gap 0.83; number of examples vs main gap -0.62, vs topic-balanced gap -0.59. Length, count and cluster choice move together, so these are not causal.

| Method | Family | Seeds | Mean trained length (tokens) | Examples | Steps | Main gap | Topic-balanced gap |
|---|---|---|---|---|---|---|---|
| WC-ONCE | Follow-ups (post hoc) | 5 | 432.0 | 10946 | 171.8 | -0.0004 | -0.0037 |
| WC-Count | Weight change | 5 | 433.6 | 9476 | 149.6 | +0.0016 | -0.0009 |
| RAND-short | Follow-ups (post hoc) | 5 | 433.7 | 11139 | 174.8 | -0.0017 | -0.0036 |
| T-LEARN | Teachers | 10 | 434.7 | 10584 | 166.3 | +0.0001 | -0.0031 |
| PRETRAIN-T | Follow-ups (post hoc) | 5 | 434.8 | 11112 | 174.0 | -0.0013 | -0.0043 |
| WC-Adam | Weight change | 3 | 435.6 | 9432 | 148.0 | +0.0016 | -0.0008 |
| T-EXCESS | Teachers | 3 | 453.8 | 9581 | 150.3 | +0.0000 | -0.0011 |
| HIGH-LOSS | Baselines | 3 | 454.9 | 9558 | 150.0 | +0.0014 | +0.0002 |
| LP-abs | Learning progress | 3 | 455.4 | 9547 | 150.3 | +0.0040 | +0.0027 |
| MID-PPL | Baselines | 3 | 457.0 | 10571 | 166.0 | +0.0167 | +0.0213 |
| GOLD-solve | Solve rate | 3 | 460.2 | 9009 | 142.3 | +0.0031 | +0.0024 |
| GOLD-ref | Partly known | 3 | 461.7 | 9419 | 147.7 | +0.0016 | +0.0017 |
| STATIC-E2H | Baselines | 3 | 470.7 | 10264 | 161.3 | +0.0043 | +0.0031 |
| LP-rel | Learning progress | 5 | 473.5 | 9183 | 144.6 | +0.0047 | +0.0043 |
| LP-solve | Solve rate | 3 | 476.2 | 8705 | 136.7 | +0.0053 | +0.0051 |
| RAND | reference | 10 | 483.9 | 9984 | 156.7 | +0.0000 | +0.0000 |
| UNIF | Baselines | 5 | 487.0 | 9920 | 155.4 | +0.0012 | +0.0010 |
| T-LLM | Teachers | 3 | 500.0 | 8678 | 136.7 | +0.0099 | +0.0121 |
| T-LLM-BLIND | Teachers | 3 | 500.3 | 9633 | 151.3 | +0.0056 | +0.0074 |
| T-LLM-SHUFFLED | Teachers | 3 | 502.8 | 8620 | 135.0 | +0.0083 | +0.0109 |
