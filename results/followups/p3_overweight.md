# P3. Which clusters does T-LEARN over-weight? (main pool, seeds 0-4; CPU, logged numbers)

Over-weighted = T-LEARN's mean training share >= 1.5x the reference's; k/5 = seeds where the same-seed ratio is >= 1.5. Small = the 11 real clusters with the smallest pool share. Gap = T-LEARN minus RAND per-cluster loss (old held-out set, mean of seeds 0-4); contribution = gap/32 (the 32 contributions add up to the cluster-balanced gap).

Cluster-balanced gap on the old set: -0.0030. Seed agreement of the per-cluster weight ratios (mean pairwise Spearman over 34 clusters): vs RAND 0.89, vs WC-Count 0.33.

**Over-weighted vs RAND (>= 1.5x)** (6 clusters; 4 of them small; their summed contribution to the cluster-balanced gap: old set -0.0022 of -0.0030; on the fresh balanced set -0.0025 of -0.0032)

| Cluster | Pool share | Small | RAND | WC-Count | T-LEARN | x RAND (k/5) | x WC-Count (k/5) | Gap (old) | Gap (fresh bal.) | About |
|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 1.8% | yes | 1.7% | 5.6% | 5.8% | 3.34 (5/5) | 1.03 (0/5) | -0.0241 | -0.0238 | Training diverse tasks in medical, scientific, and AI domains involving risk assessment, classification, abstract writing, and question generation. |
| 3 | 2.2% | yes | 2.1% | 4.8% | 4.9% | 2.26 (5/5) | 1.01 (0/5) | -0.0203 | -0.0323 | Determining if a premise entails a hypothesis or conclusion through logical analysis. |
| 9 | 1.7% | yes | 1.7% | 2.7% | 3.0% | 1.75 (5/5) | 1.09 (0/5) | -0.0085 | -0.0073 | Restoring and managing legacy SQL Server databases and queries for data recovery and analysis. |
| 2 | 3.4% |  | 3.5% | 5.9% | 6.0% | 1.74 (5/5) | 1.02 (0/5) | -0.0079 | -0.0039 | Training a language model to classify languages, translate texts, and assess sentence validity. |
| 14 | 3.3% |  | 3.2% | 5.2% | 5.3% | 1.65 (5/5) | 1.03 (0/5) | -0.0085 | -0.0111 | Requests about historical military regiments, general information queries, and topics on LGBTQ+ and modern education. |
| 1 | 2.1% | yes | 2.0% | 3.0% | 3.3% | 1.62 (4/5) | 1.07 (0/5) | +0.0005 | -0.0011 | Calculating solutions for nutrition, distribution, water savings, and vegetable yields. |

**Over-weighted vs WC-Count (>= 1.5x)** (0 clusters; 0 of them small; their summed contribution to the cluster-balanced gap: old set +0.0000 of -0.0030; on the fresh balanced set +0.0000 of -0.0032)

| Cluster | Pool share | Small | RAND | WC-Count | T-LEARN | x RAND (k/5) | x WC-Count (k/5) | Gap (old) | Gap (fresh bal.) | About |
|---|---|---|---|---|---|---|---|---|---|---|

**Under-weighted vs RAND (<= 1/1.5)** (7 clusters; 1 of them small; their summed contribution to the cluster-balanced gap: old set +0.0008 of -0.0030; on the fresh balanced set +0.0007 of -0.0032)

| Cluster | Pool share | Small | RAND | WC-Count | T-LEARN | x RAND (k/5) | x WC-Count (k/5) | Gap (old) | Gap (fresh bal.) | About |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 3.0% |  | 2.9% | 1.9% | 1.9% | 0.66 (0/5) | 0.99 (0/5) | +0.0012 | +0.0027 | Requests about coordinating schedules, calculating time and costs, and understanding support for individuals in various situations. |
| 16 | 2.6% | yes | 2.7% | 1.7% | 1.7% | 0.64 (0/5) | 1.04 (0/5) | +0.0064 | +0.0073 | Solving algebraic, calculus, and sequence problems involving factoring, interpolation, recurrence limits, and system intersections. |
| 17 | 4.2% |  | 4.2% | 2.2% | 2.2% | 0.52 (0/5) | 1.03 (0/5) | +0.0086 | +0.0024 | Diverse tasks testing language, structure, creativity, and data formatting. |
| 31 | 2.8% |  | 2.7% | 1.5% | 1.4% | 0.52 (0/5) | 0.93 (0/5) | +0.0038 | +0.0022 | Diverse math and logic problems requiring calculations, equations, and real-world scenarios. |
| 11 | 3.6% |  | 3.7% | 1.6% | 1.6% | 0.45 (0/5) | 1.02 (0/5) | +0.0029 | +0.0026 | Mathematical and design challenges in gardens, sculptures, vectors, and photography. |
| 18 | 3.7% |  | 3.8% | 1.5% | 1.5% | 0.40 (0/5) | 1.05 (0/5) | +0.0024 | +0.0035 | Requests involve modeling, optimization, predictions, and budget constraints in diverse scenarios. |
| 20 | 4.0% |  | 4.0% | 1.6% | 1.6% | 0.40 (0/5) | 0.99 (0/5) | +0.0018 | +0.0025 | Statistical probability calculations and analyses across various scenarios. |

Two sample prompts per over-weighted cluster (shortened):

- 1: I am trying to make dinner but need some suggestions. I want something with ground beef an | Sarah is a pregnant woman who is currently in her second trimester and is closely monitori
- 2: You will be given a definition of a task first, then an example. Follow the example to sol | TASK DEFINITION: In this task, you are given a text from tweets. Your task is to classify 
- 3: Premise: "Two men sitting on a railroad tie showing the camera something in his hand." Hyp | QUESTION: Premise: "A woman wearing a black jacket and scarf carrying shopping bags down a
- 7: Description: Kindly analyze the input table and notify me of any cell or cells that are er | A friend mentioned a new untested diet regime that claims to reverse type 2 diabetes. Coul
- 9: I need a database that could be stored network drive and would allow multiple users (up to | Initiate an AJAX request operation incorporating the subsequent JSON array, comprising dic
- 14: Where can I get a "tradable quote" and daily historical data on CDX.NA.IG and CDX.NA.HY in | yap a little
