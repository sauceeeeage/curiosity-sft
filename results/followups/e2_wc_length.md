# E2: does WC-Count have a built-in pull toward short text? (post hoc; WC-Count's round-1 point, seeds 0-1)

**Seed 0.** Check: the uncut WC-Count reproduces the logged round-1 values (max difference 0.0e+00). Probes kept (of 128 over 32 real clusters): 64 tokens: 104, 128 tokens: 86, 256 tokens: 70.
- Within clusters: WC-Count at 256 tokens lower than at 64 tokens in 24 of 27 clusters (89%): **built-in pull toward short text**.
- Across clusters at 128 tokens: rank correlation with the uncut ranking 0.71 (28 clusters): **mostly content**.

**Seed 1.** Check: the uncut WC-Count reproduces the logged round-1 values (max difference 0.0e+00). Probes kept (of 128 over 32 real clusters): 64 tokens: 104, 128 tokens: 86, 256 tokens: 70.
- Within clusters: WC-Count at 256 tokens lower than at 64 tokens in 24 of 27 clusters (89%): **built-in pull toward short text**.
- Across clusters at 128 tokens: rank correlation with the uncut ranking 0.72 (28 clusters): **mostly content**.

