## Tulu sources

| source | n_total | dropped | share | mean_tok | median_tok | lost_at_1024 | lost_at_1536 | lost_at_2048 | strict_answer |
|---|---|---|---|---|---|---|---|---|---|
| personahub_math_v5_regen_149960 | 149960 | False | 0.179 | 1289 | 1224 | 0.745 | 0.207 | 0.036 | 0.174 |
| evol_codealpaca_heval_decontaminated | 107276 | False | 0.128 | 540 | 466 | 0.056 | 0.021 | 0.011 | 0.001 |
| tulu_v3.9_aya_100k | 100000 | True | 0.000 | 508 | 158 | 0.128 | 0.079 | 0.050 | 0.000 |
| tulu_v3.9_wildchat_100k | 100000 | False | 0.119 | 2730 | 1038 | 0.506 | 0.358 | 0.283 | 0.007 |
| flan_v2_converted | 89982 | False | 0.107 | 324 | 224 | 0.037 | 0.011 | 0.004 | 0.000 |
| numinamath_tir_math_decontaminated | 64312 | False | 0.077 | 697 | 588 | 0.158 | 0.047 | 0.011 | 1.000 |
| tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k | 50000 | False | 0.060 | 194 | 158 | 0.000 | 0.000 | 0.000 | 0.000 |
| tulu_v3.9_open_math_2_gsm8k_50k | 50000 | False | 0.060 | 219 | 203 | 0.001 | 0.000 | 0.000 | 1.000 |
| tulu_v3.9_wildjailbreak_decontaminated_50k | 50000 | False | 0.060 | 285 | 274 | 0.000 | 0.000 | 0.000 | 0.002 |
| tulu-3-sft-personas-math-grade | 49980 | False | 0.060 | 441 | 422 | 0.001 | 0.000 | 0.000 | 0.992 |
| personahub_code_v2_34999 | 34999 | False | 0.042 | 375 | 330 | 0.001 | 0.000 | 0.000 | 0.000 |
| personahub_ifdata_manual_seed_v3_29980 | 29980 | False | 0.036 | 396 | 335 | 0.028 | 0.013 | 0.007 | 0.005 |
| tulu_v3.9_personahub_math_interm_algebra_20k | 20000 | False | 0.024 | 996 | 1015 | 0.479 | 0.000 | 0.000 | 0.036 |
| coconot_converted | 10983 | False | 0.013 | 104 | 105 | 0.001 | 0.000 | 0.000 | 0.000 |
| tulu_v3.9_sciriff_10k | 10000 | False | 0.012 | 1113 | 668 | 0.327 | 0.246 | 0.198 | 0.000 |
| no_robots_converted | 9500 | False | 0.011 | 291 | 232 | 0.019 | 0.006 | 0.003 | 0.000 |
| oasst1_converted | 7131 | False | 0.009 | 395 | 324 | 0.041 | 0.012 | 0.005 | 0.001 |
| tulu_v3.9_table_gpt_5k | 5000 | False | 0.006 | 789 | 520 | 0.264 | 0.145 | 0.081 | 0.000 |
| tulu_hard_coded_repeated_10 | 240 | True | 0.000 | 93 | 84 | 0.000 | 0.000 | 0.000 | 0.000 |

## KodCode

Counts by style and difficulty (train split):

| style | easy | medium | hard |
|---|---|---|---|
| complete | 90164 | 42343 | 34812 |
| instruct | 161552 | 65053 | 49619 |
| online_judge | 19327 | 11077 | 10150 |

Filter funnel, instruct style, all difficulties:

| subset | instruct | no_solution_import | parse_error | needs_third_party | kept |
|---|---|---|---|---|---|
| Algorithm | 21347 | 4535 | 0 | 854 | 15991 |
| Apps | 10473 | 1459 | 0 | 34 | 8982 |
| Code_Contests | 19123 | 3812 | 0 | 24 | 15288 |
| Codeforces | 17722 | 3109 | 0 | 46 | 14573 |
| Data_Structure | 17101 | 1694 | 0 | 182 | 15231 |
| Docs | 21017 | 2145 | 0 | 7845 | 12082 |
| Evol | 6629 | 445 | 0 | 252 | 5946 |
| Filter | 76676 | 3739 | 0 | 7995 | 65254 |
| Leetcode | 17609 | 1392 | 0 | 4 | 16213 |
| Package | 6687 | 637 | 0 | 1401 | 4690 |
| Prefill | 21320 | 517 | 0 | 151 | 20652 |
| Taco | 40520 | 8340 | 0 | 88 | 32097 |
| TOTAL | 276224 | 31824 | 0 | 18876 | 226999 |

Most common third-party modules among dropped problems:

| module | n_problems |
|---|---|
| numpy | 6401 |
| matplotlib | 3820 |
| pandas | 3803 |
| torch | 3483 |
| sklearn | 2606 |
| seaborn | 2359 |
| requests | 1318 |
| flask | 1139 |
| PIL | 589 |
| scipy | 500 |

Token lengths after formatting (kept problems):

| difficulty | n_sampled | tok_mean | tok_median | tok_p90 | lost_at_1024 | lost_at_1536 | lost_at_2048 |
|---|---|---|---|---|---|---|---|
| easy | 3000 | 421.316 | 356.500 | 762.100 | 0.029 | 0.002 | 0.001 |
| medium | 3000 | 519.269 | 485.000 | 859.000 | 0.041 | 0.004 | 0.000 |
| hard | 3000 | 546.686 | 509.000 | 897.000 | 0.057 | 0.009 | 0.001 |

Kept problems by difficulty: {'easy': 137540, 'medium': 50675, 'hard': 38784}.

Reference solutions passing their own tests in our sandbox: 0.983 of 300 ({'pass': 295, 'fail': 4, 'timeout': 1}).

Learnability check (allenai/OLMo-2-0425-1B-SFT, greedy, max 768 new tokens):

| difficulty | n | solve_rate | pass | fail | error | timeout | skipped_ref_fail | no_code_block |
|---|---|---|---|---|---|---|---|---|
| easy | 200 | 0.240 | 48 | 129 | 22 | 1 | 1 | 27 |
| medium | 200 | 0.110 | 22 | 139 | 38 | 1 | 5 | 14 |

Decision rule result: **easy + medium**.

## Length-rule projection

| length_rule | projected_pool_mean_tokens |
|---|---|
| A_1024 | 478.5 |
| B_1536_long_math | 522.5 |

| rule | source | limit | fit_rate | mean_tokens_fit |
|---|---|---|---|---|
| A_1024 | personahub_math_v5_regen_149960 | 1024 | 0.255 | 883.231 |
| B_1536_long_math | personahub_math_v5_regen_149960 | 1536 | 0.793 | 1135.224 |
| A_1024 | tulu_v3.9_personahub_math_interm_algebra_20k | 1024 | 0.521 | 834.811 |
| B_1536_long_math | tulu_v3.9_personahub_math_interm_algebra_20k | 1536 | 1.000 | 995.561 |

## MVP pool

Sizes: {'pool': 10000, 'pool_real': 9600, 'noise': 200, 'repeat': 200, 'probes': 288, 'eval': 500, 'eval_round_subset': 500, 'dev': 500, 'kodcode_heldout': 200}. Mean tokens per pool example: 478.8. Uniform-guessing loss for NOISE: ln(100257) = 11.515. Probes borrowed from the pool: 0.

Composition by source:

| source | n | share | mean_tok | verifiable |
|---|---|---|---|---|
| personahub_math_v5_regen_149960 | 1539 | 0.154 | 881.056 | 0.000 |
| evol_codealpaca_heval_decontaminated | 1089 | 0.109 | 469.735 | 0.000 |
| tulu_v3.9_wildchat_100k | 1033 | 0.103 | 548.525 | 0.000 |
| kodcode | 940 | 0.094 | 426.096 | 1.000 |
| flan_v2_converted | 922 | 0.092 | 283.132 | 0.000 |
| numinamath_tir_math_decontaminated | 654 | 0.065 | 559.997 | 1.000 |
| tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k | 551 | 0.055 | 187.238 | 0.000 |
| tulu_v3.9_open_math_2_gsm8k_50k | 529 | 0.053 | 215.420 | 1.000 |
| tulu_v3.9_wildjailbreak_decontaminated_50k | 522 | 0.052 | 282.146 | 0.000 |
| tulu-3-sft-personas-math-grade | 506 | 0.051 | 443.285 | 0.990 |
| personahub_code_v2_34999 | 355 | 0.035 | 384.856 | 0.000 |
| personahub_ifdata_manual_seed_v3_29980 | 307 | 0.031 | 318.420 | 0.000 |
| tulu_v3.9_personahub_math_interm_algebra_20k | 205 | 0.021 | 838.166 | 0.000 |
| planted/noise | 200 | 0.020 | 491.170 | 0.000 |
| planted/repeat | 200 | 0.020 | 453.700 | 0.500 |
| coconot_converted | 115 | 0.011 | 100.626 | 0.000 |
| tulu_v3.9_sciriff_10k | 105 | 0.011 | 536.533 | 0.000 |
| no_robots_converted | 97 | 0.010 | 259.990 | 0.000 |
| oasst1_converted | 78 | 0.008 | 328.269 | 0.000 |
| tulu_v3.9_table_gpt_5k | 53 | 0.005 | 448.698 | 0.000 |

Cluster purity (size-weighted top-source share 0.583; clusters with ≥80% verifiable probes: 2):

| cluster | size | top_source | top_share | second_source | second_share | n_sources | verifiable_share | mean_tokens | probe_verifiable_share |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 525 | personahub_code_v2_34999 | 0.564 | kodcode | 0.286 | 10 | 0.290 | 422.147 | 0.438 |
| 1 | 755 | personahub_math_v5_regen_149960 | 0.808 | tulu_v3.9_personahub_math_interm_algebra_20k | 0.066 | 12 | 0.048 | 839.657 | 0.000 |
| 2 | 390 | tulu_v3.9_wildchat_100k | 0.777 | oasst1_converted | 0.136 | 11 | 0.005 | 517.810 | 0.000 |
| 3 | 631 | tulu_v3.9_wildjailbreak_decontaminated_50k | 0.518 | tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k | 0.385 | 9 | 0.000 | 245.036 | 0.000 |
| 4 | 544 | personahub_math_v5_regen_149960 | 0.467 | allenai/tulu-3-sft-personas-math-grade | 0.175 | 16 | 0.296 | 672.638 | 0.500 |
| 5 | 816 | kodcode | 0.598 | evol_codealpaca_heval_decontaminated | 0.310 | 8 | 0.608 | 433.694 | 0.562 |
| 6 | 713 | personahub_math_v5_regen_149960 | 0.644 | tulu_v3.9_personahub_math_interm_algebra_20k | 0.090 | 11 | 0.175 | 795.101 | 0.250 |
| 7 | 648 | flan_v2_converted | 0.458 | personahub_ifdata_manual_seed_v3_29980 | 0.323 | 12 | 0.002 | 291.627 | 0.000 |
| 8 | 522 | tulu_v3.9_wildchat_100k | 0.506 | tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k | 0.299 | 11 | 0.004 | 448.554 | 0.000 |
| 9 | 627 | tulu_v3.9_open_math_2_gsm8k_50k | 0.576 | numinamath_tir_math_decontaminated | 0.158 | 12 | 0.890 | 331.852 | 0.875 |
| 10 | 493 | numinamath_tir_math_decontaminated | 0.799 | evol_codealpaca_heval_decontaminated | 0.069 | 10 | 0.803 | 574.700 | 0.875 |
| 11 | 743 | evol_codealpaca_heval_decontaminated | 0.563 | tulu_v3.9_sciriff_10k | 0.122 | 14 | 0.032 | 508.910 | 0.000 |
| 12 | 627 | tulu_v3.9_wildchat_100k | 0.297 | tulu_v3.9_wildjailbreak_decontaminated_50k | 0.215 | 14 | 0.008 | 288.970 | 0.000 |
| 13 | 629 | allenai/tulu-3-sft-personas-math-grade | 0.429 | personahub_math_v5_regen_149960 | 0.211 | 13 | 0.703 | 503.067 | 0.750 |
| 14 | 431 | kodcode | 0.508 | evol_codealpaca_heval_decontaminated | 0.362 | 8 | 0.510 | 367.097 | 0.250 |
| 15 | 506 | flan_v2_converted | 0.883 | tulu_v3.9_wildchat_100k | 0.038 | 12 | 0.008 | 300.462 | 0.000 |

## GPU benchmark

GPU: NVIDIA GeForce RTX 4090; memory cap 21.0 GB; other processes were using 2025 MB at start.

| mode | optimizer | max_len | grad_ckpt | max_micro_batch | tok_per_s_at_max | peak_gb_at_max |
|---|---|---|---|---|---|---|
| lora | adamw32 | 1024 | False | 4 | 11427.7 | 17.8 |
| lora | adamw32 | 1024 | True | 32 | 7128.9 | 12.6 |
| full | adamw32 | 1024 | False | does not fit | nan | nan |
| full | adamw32 | 1024 | True | does not fit | nan | nan |
| full | adamw8 | 1024 | False | 2 | 8625.1 | 19.5 |
| full | adamw8 | 1024 | True | 16 | 7458.9 | 17.5 |
| lora | adamw32 | 2048 | False | 2 | 11328.9 | 17.8 |
| lora | adamw32 | 2048 | True | 16 | 7003.3 | 12.6 |
| full | adamw32 | 2048 | False | does not fit | nan | nan |
| full | adamw32 | 2048 | True | does not fit | nan | nan |
| full | adamw8 | 2048 | False | 1 | 8268.9 | 19.5 |
| full | adamw8 | 2048 | True | 8 | 7290.2 | 17.5 |

Forward only (probing / eval): len 1024: 24078 tok/s (micro-batch 16); len 2048: 23195 tok/s (micro-batch 16).

HF greedy generation (AI2-SFT, 128 GSM8K train questions):

| batch_size | max_new_tokens | n | generated_tokens | seconds | gen_tokens_per_s | peak_mem_gb |
|---|---|---|---|---|---|---|
| 32.0 | 384.0 | 128.0 | 22941.0 | 17.2 | 1331.5 | 5.2 |
| 64.0 | 384.0 | 128.0 | 22356.0 | 21.4 | 1043.3 | 7.4 |
| 128.0 | 384.0 | 128.0 | 22817.0 | 15.5 | 1472.4 | 11.8 |

## Timing run

Run `runs/20261202_m0timing_rand_s0`: 32 steps, 1997 examples, charged/F = 0.9996, wall clock 222 s, peak memory {'measure': 7.04788224, 'train': 17.234917888}.

| category | tokens | gpu_s | tok_per_s |
|---|---|---|---|
| train | 957294 | 93.7 | 10214.1 |
| logging | 2710265 | 122.6 | 22108.3 |
| one_time | 65290 | 3.3 | 19548.6 |
