# M8 joint experiments (J1, J2): inventory of the teammate's repo and a plan

**Status:** read-only inventory, Dec 4, 2026 (STATUS decision 31.2). Nothing is built, installed, downloaded or run. **Waiting for the user** before building.

**Source:** `../nanogpt`, branch `master` at commit `e9c9bd6` ("Add LLaMA-style model upgrade, 7-domain Automated Curriculum Learning, and L4 experiment reports"), on top of Karpathy's nanoGPT (`3adf61e`). The copy also holds one untracked file, `PROJECT_SUMMARY.md`. I read it with commands that don't write (no `git status` index refresh, no checkout).

## 1. How domains are sampled (`train.py`, `curriculum.py`)

- **One domain per optimizer step.** Each step, a sampler picks one of the 7 domains. All 16 micro-batches of that step (16 × 16 × 1,024 = 262,144 tokens) come from that domain. Each micro-batch holds 16 random 1,024-token windows from that domain's training file, drawn with the global torch RNG.
- **natural / uniform:** `StaticDomainSampler`. It draws with a seeded numpy RNG from fixed weights. natural uses the domains' token shares from `domains_meta.json`: commoncrawl 49.7%, c4 25.5%, github 7.2%, arxiv 5.0%, wikipedia 4.8%, stackexchange 4.0%, books 3.8%. uniform uses 1/7 each.
- **pg:** `Exp3SBandit`, a log-space Exp3.S (Graves et al. 2017).
  - Settings: η = 0.02, ε = 0.05, β = 0, α_min = 1e-3.
  - **The reward (prediction gain on the same batch):** the loss on the step's first 2 micro-batches before the update, minus the loss on the same 2 micro-batches after it.
  - The reward is rescaled to [−1, 1] by the 20th and 80th percentiles of the last 200 raw rewards.
  - `spg` and `mpg` are also implemented (fresh batches for the reward) but were never run.
- **No replay sampler exists.** J1 needs one: a sampler that returns a given per-step domain sequence.
  - It is small, because natural, uniform and pg share one code path. Only pg adds the cached reward batches and the extra forward pass after the update.
  - pg's extra forward pass doesn't touch the torch RNG, and the bandit uses its own numpy RNG. So a replay with the same seed and the same data files draws **the same training windows at every step** as the original pg run.
  - Evidence: the uniform and pg runs both picked stackexchange at step 0, and their step-0 training losses are identical (10.724002).
  - So J1(a) at seed 1337 is a near-exact rerun of their pg run. It can only differ through GPU numerics (L4 vs 4090, compiled kernels, bf16).

## 2. Their L4 comparison: exact config and evaluation

**Config:** `config/train_slimpajama_a100_curriculum.py`, with the overrides from `run_l4_experiments.py`. These match `reports/curriculum_report_en.md`.

| Setting | Value |
|---|---|
| Model | 124M LLaMA-style (12 layers, 12 heads, 768 wide; RMSNorm, SwiGLU, RoPE; no bias; tied embeddings; vocab 50,304) |
| Steps | `max_iters = 1500`. The loop stops only after step 1500, so it trains **1,501 steps** (0–1500). The last evaluation is at step 1500, before that step's update. |
| Tokens per step | 262,144 = batch 16 × gradient accumulation 16 × 1,024 (the runner falls back to 8 × 32 if 16 × 16 doesn't fit; the report says 16 × 16) |
| Tokens per run | ≈ 393M |
| LR | peak 1e-3; linear warmup over 100 steps (`max(100, 1500 // 20)`); cosine decay to 1e-4 at step 1500 |
| Optimizer | AdamW (0.9, 0.95), weight decay 0.1, grad clip 1.0, fused |
| Precision | bf16 autocast, `torch.compile` |
| Seeds | **one seed, 1337, for all three runs** (natural, uniform, pg) |
| Hardware | Colab L4; ≈ 9.75 h for the 3 runs, including data sync and plotting (18.92 CU at 1.94 CU/h) |

**Evaluation they report** (`estimate_loss`, every 100 steps):
- For each of the 7 domains, the train and val loss is averaged over 20 batches of 16 random 1,024-token windows (≈ 328k tokens per domain and split). The windows are drawn with the same global torch RNG as training.
- **Reported metrics:**
  - **macro val loss**, the plain mean over the 7 domains (their primary, L_MT);
  - **natural-weighted val loss**;
  - per-domain val loss;
  - tokens seen and epochs per domain;
  - per-step domain shares.
- **Results at step 1500** (macro / natural-weighted):

  | Run | Macro val loss | Natural-weighted val loss |
  |---|---|---|
  | natural | 3.5995 | 4.0898 |
  | uniform | 4.1137 | 4.8573 |
  | pg | 4.2465 | 5.0365 |

  natural is best on every domain.

## 3. What is in the repo, and what isn't

**In the repo (all committed in `e9c9bd6`):**
- `out_l4_comparison/{natural,uniform,pg}/curriculum_log.jsonl`: **pg's per-step domain log is there.**
  - It has 1,501 records (steps 0–1500, no gaps or duplicates).
  - Each record holds the step, domain, arm, raw and scaled reward, the bandit's probabilities, and the training loss.
  - pg's step counts: arxiv 333, github 283, wikipedia 283, stackexchange 161, commoncrawl 160, books 146, c4 135.
- `out_l4_comparison/*/loss_history.json`: the per-domain train and val losses every 100 steps (16 evaluations), the tokens and epochs per domain, and the 5 plots.
- `reports/curriculum_report{,_en}.md`: their write-up (the numbers above).
- `transfer_ablation_plan.md`, `two_stage_curriculum_plan.md`: their own follow-ups. Not ours to implement (decision 31.2).

**Not in the repo:**
- The tokenized data (11.7 GB, on their Google Drive).
- The checkpoints (1.48 GB each, Drive).
- The runs' stdout logs (step times, and which batch split the runner actually used).
- The exact package versions.

None of these blocks J1 or J2 (§4). The list for the teammate is in §7.

## 4. Data pipeline, and how much data and disk J1 and J2 need

**Pipeline** (`data/SlimPajama-6B/prepare_domains.py`):
- It streams the 48 train parquet shards and the validation shard of `DKYoon/SlimPajama-6B` from Hugging Face. This is public, and no token is needed.
- It tokenizes with `tiktoken`'s GPT-2 encoding, adding an end-of-text token per document.
- It writes `train_{domain}.bin` and `val_{domain}.bin` (uint16) plus `domains_meta.json`.
- Each shard is deleted after tokenization. File order is deterministic: pool `map` keeps the order.
- Totals: 5,827,933,038 train tokens and 9,479,563 val tokens.

**How much J1 and J2 need:**
- **J1(a) has to reproduce their pg run, so it needs the full, identical files.** Training windows are drawn over each domain's whole file. A subset would change which windows are drawn and, for small domains, how often text repeats.
  - pg reached 0.30 epochs of arxiv. With a quarter of the data, arxiv would repeat about 1.2 times.
  - So: **the full 48 shards.**
- **Download and disk:** about 14 GB downloaded, but each ≈ 0.3 GB shard is deleted as it goes. The output is **11.7 GB** of `.bin` files.
  - J2 adds a random-token domain: about 0.2 GB (100M tokens) is plenty.
  - Checkpoints are 1.5 GB each, and only the last one per run is kept.
  - In total, about 14 GB of the 115 GB free.
- **CPU:** tokenizing 6B tokens on 32 cores should take roughly 0.5–1 h (their Colab CPU stage took 0.14 CU). It happens during the Exp 2 follow-ups or M5 (decision 31.2), never during M7.
- **Check that our files match theirs:**
  - Their natural run logs the natural weights as exact floats. Multiplied by the reported total, these give each domain's exact token count: commoncrawl 2,894,466,682; c4 1,487,755,885; github 422,483,990; books 220,804,106; arxiv 291,122,163; wikipedia 278,263,223; stackexchange 233,036,989.
  - Our rebuilt `domains_meta.json` must match these. Their step-0 training losses (in all three logs) are a second check that the windows are identical.

## 5. GPU time on the 4090

**Estimate per run:**
- Cost per token: training ≈ 6 × 124M parameters + attention ≈ 0.86 GFLOP. One step is 262,144 tokens ≈ 2.2e14 FLOPs, so 1,501 steps ≈ 3.4e17 FLOPs.
- Extras: the evaluation adds ≈ 6%, and pg's extra forward pass ≈ 4%.
- At 35–45% of the 4090's bf16 peak (165 TFLOPS), that is **≈ 1.3–1.8 h per run**.
- Their L4 took ≈ 3.1 h per run, and a 4090 is usually 2–2.5× faster than an L4, which fits.
- I'll measure it with a 20-step run before queueing; that run is a few minutes, outside M7.

| Experiment | Runs | GPU-hours (est.) |
|---|---|---|
| **J1:** pg's exact sequence (a) and the same counts shuffled (b), seeds 1337 and 1338 | 4 | ≈ 6 (5–7) |
| **J2:** an 8th random-token domain at 5% natural weight; pg and natural, seeds 1337 and 1338 | 4 | ≈ 6.5 (5–7.5) |
| Data preparation (CPU), 20-step timing run | – | CPU ≈ 0.5–1 h; GPU ≈ 0.1 h |
| **Total** | 8 | **≈ 12.5 (10–15)** |

Each run is ≈ 1.5 h, far under the 12 GPU-h per-job limit.

- **Share of what's left:** the GPU work still to come without M8 is ≈ 18 h (junk 3.8, M7 4.7, M5 2.2, M9 ≈ 7), plus the Exp 2 follow-ups and the LP-abs replay. So M8 would be about 40% of what's left.
- **Project total:** ≈ 37 h without M8, ≈ 50 h with it.
- With the decision 31.1 order, M9 is the first to go if we fall behind.

## 6. What I would build (only after your go-ahead)

All of it would be in `../nanoGPT-joint`, on a new branch from `e9c9bd6`, with its own uv environment.

**J1:**
- A `ReplayDomainSampler` in `curriculum.py`: it reads a `curriculum_log.jsonl` and returns its domains in the original order, or in an order shuffled with a seed.
- A new `curriculum_mode = 'replay'` in `train.py`. It runs the natural/uniform path, and the existing modes are unchanged.
- Test: at seed 1337, the replay's sequence is pg's exactly, and its step-0 training loss is 10.724002.

**J2:**
- A script that writes `train_noise.bin` and `val_noise.bin` with tokens drawn uniformly from the 50,257 GPT-2 ids, using a fixed seed.
- A J2 data folder whose `domains_meta.json` lists 8 domains, with natural weights = 0.95 × the original 7, plus 0.05 for noise. The original bins are linked, not copied.
- pg then simply has 8 arms.

**Metrics:**
- With noise added, their macro and natural-weighted val losses would include the noise domain, whose loss is ≈ 10.8 at best. So J2 adds:
  - macro val over the **7 real domains**;
  - natural-weighted val over the **7 real domains** (original weights);
  - the noise domain's own val loss;
  - the share of steps on noise, overall and per 100-step window.
- Their original metrics stay as they are.

**Outputs:** run directories stay in `../nanoGPT-joint`. Summaries, figures and the commit hashes go to `results/joint/` here (PLAN §15).

**Two choices for you:**
1. **Worktree or clone.** A `git worktree` writes its metadata into `../nanogpt/.git` and shares their GitHub remote. A local `git clone ../nanogpt ../nanoGPT-joint` writes nothing into `../nanogpt`, and its only remote is the local folder. I recommend the clone; it does the same job.
2. **Packages for its environment** (Python 3.12 via uv): torch (CUDA wheel, with triton for `torch.compile`), numpy, **tiktoken**, **pyarrow**, **huggingface_hub**, tqdm, matplotlib.
   - The ones in bold aren't on our approved list. pyarrow and huggingface_hub already come in with `datasets`, which is approved; tiktoken is new.
   - `datasets` and `transformers` aren't needed (only their quick-start script uses them).

**Optional (not proposed for now):** J2's comparison "with noise vs without" uses their L4 runs (1 seed) and our J1(a) seed-1337 rerun as the no-noise references. Running natural without noise on the 4090 too would add 2 runs (≈ 3 h).

## 7. For the teammate (one message)

> Hi! We're running the two joint experiments (J1: replay pg's exact domain sequence vs the same counts shuffled; J2: an added random-token domain) from a local copy of your repo at commit e9c9bd6, on a new branch, without pushing anything to your remote. A few things the repo doesn't record — could you confirm or send these when you have a moment?
> 1. Is it OK with you that we run these from your code and report them in our part of the paper (crediting your repo)?
> 2. Did all three L4 runs (natural, uniform, pg) run with batch_size=16 and gradient_accumulation_steps=16, or did the runner fall back to 8 × 32? (It changes which data windows are drawn; the `config` saved in each `ckpt.pt` would show it.)
> 3. Were the L4 runs made with the code exactly at e9c9bd6?
> 4. Your torch, CUDA and tiktoken versions on Colab, if you still have them.
> 5. The run logs (stdout) of the three L4 runs, if saved: we'd like the per-step times for the hardware comparison.
> 6. Your `domains_meta.json` (a tiny file on Drive), so we can check that our re-tokenized SlimPajama-6B matches yours token for token. Alternatively, read-only access to the Drive `data/` folder (11.7 GB) would save us the re-tokenization, but we can rebuild it.
> 7. Did you run any other seeds of natural, uniform or pg? Your write-up has one seed (1337) per mode.
