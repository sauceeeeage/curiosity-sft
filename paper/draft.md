**Superseded by paper/main.tex as of v3 (Dec 9, 2026): main.tex is now the source of truth for the paper text; this file is kept for reference only.**

# Paper draft v3 — Part 2

This version replaces the main text of paper/main.tex. The figure and table code that already exists is kept. The target length is about 4.5 pages of main text.

Conventions:
- ⟦fill: …⟧ marks a value Claude Code takes from the results. It is never estimated.
- ⟦verify: …⟧ marks a statement whose wording or number must be checked against the results.
- Every other number must also be checked against the results.
- [@key] marks a citation and uses the existing refs.bib keys.
- † marks a method added after seeing results.
- Where a bullet list here is short, run it inline as prose if that saves space; bullet lists take extra room in two columns.

---

## Title

Does Curiosity Help a Language Model Choose What to Learn? A Compute-Matched Study of Fine-Tuning Data Selection

**Author:** Shaotong Sun, Brown University

---

## Abstract

Curious people choose what to learn by how fast they are improving, what they partly know, and what would change them most. Can a language model choose its own fine-tuning data the same way? We fine-tune OLMo 2 1B with LoRA on 50,000 instruction and code examples grouped into 32 topics. We compare 11 curiosity scores and teachers with random selection at equal compute, charging the compute spent measuring curiosity to the training budget.

None beat random selection on our main test, and five times more data helped far more. Learning-progress scores mistook memorizing for learning, plausible junk looked interesting, and an LLM judge of what is interesting chose worst.

The curiosity ranking barely changed during training, and the less a method spent measuring it, the better it did. Measuring once beat measuring every round. A teacher that predicted the ranking from earlier runs, measuring nothing, beat random selection on both tests.

Much of this benefit came through shorter examples. A control that only samples shorter examples matched the learned teacher on clean data, but lost to it when the pool held junk.

---

## 1 Introduction

People do not choose what to learn at random. Psychology describes curiosity as a pull toward three things: what we are getting better at [@oudeyer2007], gaps in what we partly know [@loewenstein1994; @kang2009], and information that would change what we believe [@gottlieb2013; @kidd2015]. People track their own learning progress when they choose what to explore [@ten2021]. If a language model followed the same pulls when choosing its training data, it might learn more from the same compute.

Machine learning has borrowed these ideas before. Learning-progress curricula pick the tasks whose loss falls fastest [@graves2017], and recent methods adapt a language model's data mix to its learning progress [@albalak2023; @jiang2024ado; @gaven2025; @chen2025sec]. But curiosity is not free. Every measurement takes forward or backward passes that could have gone into training. We ask whether curiosity still helps when that cost counts.

We fine-tune OLMo 2 1B on 32 topics of instruction and code data, plus two trap topics: one of gibberish and one of duplicates. We turn each psychological idea into a score that the model computes for every topic, and add teachers that predict those scores. We compare them with random selection at equal compute, under win rules fixed before the runs. Our findings answer four questions:

1. **Does curiosity beat random selection?** Measured during training, no. None of 11 scores and teachers beat random selection on our main test, and five times more data helped far more (§4.1).
2. **Why not?** Measuring used 10–15% of the budget. Learning-progress scores mistook memorizing for learning, plausible junk looked interesting, and an LLM judge of what is interesting chose worst (§4.2).
3. **What, or when?** Which data the model trained on mattered more than its order. The ranking was stable, so measuring less did better: measuring once, or predicting the ranking from earlier runs, beat random selection on at least one test (§4.3).
4. **Is the gain curiosity?** Much of it came through shorter examples. A free length-only control matched the learned teacher on clean data, but not on junk (§4.4).

We do not propose a new method. Our contribution is a careful, compute-matched comparison of curiosity-driven data selection, with diagnostics of where its gains come from.

---

## 2 Related Work

**Curiosity in people.** Psychology links curiosity to information gaps in what is partly known [@loewenstein1994]. Curiosity peaks at intermediate confidence [@kang2009], and infants prefer stimuli that are neither too simple nor too complex [@kidd2012]. Curiosity also follows the expected gain in information [@gottlieb2013; @kidd2015; @gureckis2012]. Learning progress, the rate at which prediction error falls, has been proposed as a formal account of curiosity and used as an intrinsic reward for artificial learners [@schmidhuber2010; @oudeyer2007].

**Learning progress for language models.** Graves et al. [@graves2017] chose tasks by learning progress with a bandit. For language models, online data mixing and adaptive data optimization reweight data sources during training [@albalak2023; @jiang2024ado]. MAGELLAN predicts learning progress over goals [@gaven2025]. Self-paced and self-evolving curricula, and error-driven concept prioritization, apply related ideas [@do2026space; @chen2025sec; @yang2026progress]. Reordering data alone often helps little [@bengio2009; @wu2021].

**Data selection for fine-tuning.** RHO-LOSS prefers points that are learnable but not yet learned, judged against a reference model [@mindermann2022]. Perplexity bands select data for pretraining [@marion2023]. LESS selects instruction data by gradients and notes that gradient size favors short examples [@xia2024less]. At scale, random selection is hard to beat [@xia2025random]. Like the learning-progress methods above, we score topics rather than single examples.

---

## 3 Setup

### 3.1 Model, data and topics

We fine-tune OLMo-2-0425-1B [@olmo2024] with LoRA [@hu2022lora]: rank 64, α = 128, all linear layers. The learning rate is 4×10⁻⁴ with 3% warmup, then linear decay to 10% of the peak, and examples have at most 1,024 tokens.

The pool holds 43,223 examples from the Tülu 3 SFT mixture [@lambert2024tulu3] and 4,777 from KodCode [@xu2025kodcode]. We embed the examples with bge-small-en-v1.5 [@xiao2024cpack] and group them by k-means into 32 topics of 865 to 2,422 examples (Appendix D).

Two trap topics of 1,000 examples each test whether curiosity can be fooled. NOISE pairs real prompts with random-token replies of the same length. REPEAT is 20 real examples, each repeated 50 times.

### 3.2 Choosing data by curiosity

The first eighth of the budget samples topics uniformly. Training then runs in 7 rounds. At each round, a selector scores every topic. The scores are ranked, scaled to 0–1, passed through a softmax with temperature 0.5, and mixed with a 10% uniform share. Each batch of 64 examples samples topics by these weights, then examples at random within a topic. Scores are measured on fixed probe examples that are never trained on.

### 3.3 Curiosity scores and teachers

**Curiosity scores.** These are computed by the learner itself:
- **Learning progress** asks whether a topic's loss is still dropping. LP-rel scores the relative drop in the topic's probe loss since the last round. LP-abs scores the size of the change in either direction, so it also catches forgetting.
- **Partly known.** GOLD-ref prefers topics whose probe loss is halfway between the base model's starting loss and that of a model already fine-tuned on similar data. This is a "Goldilocks" zone [@kidd2012].
- **Weight change** asks how much a topic would change the model. WC-Count counts how many LoRA weights the topic's probe gradient would move by more than 1/256 of their current value, using the optimizer's current step sizes, without updating anything. WC-Adam measures the overall size of that step.
- **Correctness.** On math and code topics, LP-solve and GOLD-solve use the share of probe problems solved instead of loss. They also pay for generating answers.

**Teachers.** These predict what is worth learning instead of measuring it:
- **T-LEARN** is a ridge regression that predicts each topic's weight-change score from cheap inputs: a 32-number summary of the topic's embedding, its last two scores, the rounds since it was last measured, the budget used, and the examples left. It measures every topic in round 1 and about 9 of 34 per round after that.
- **T-EXCESS** prefers topics where the learner's loss most exceeds that of OLMo-2-1124-7B-SFT, as in RHO-LOSS.
- **T-LLM** shows Olmo 3 7B Instruct (4-bit) a short description of each topic and the learner's losses, and asks which topics are most interesting. T-LLM-BLIND gives the model a random shortlist and the descriptions only. T-LLM-SHUFFLED, an ablation, shows T-LLM its shortlist in random order.

**Baselines** are random selection in the natural mix (RAND), uniform over topics (UNIF), highest loss first (HIGH-LOSS), a fixed middle-perplexity subset (MID-PPL) [@marion2023], and a fixed easy-to-hard curriculum (STATIC-E2H). Appendix B defines every method.

### 3.4 Equal compute

Every run gets the same budget: about the cost of training on 10,000 random examples, which is about 4.8 million tokens or 2.6×10¹⁶ FLOPs. For a model with N parameters, a forward pass costs about 2N operations per token. A LoRA backward pass costs about another 2N, because gradients still flow back through the frozen weights.

Every pass spent measuring curiosity is charged to the same budget, so a method that measures more trains on less. One-time work for the whole project is not charged, such as clustering and the 7B model's probe losses (Appendix A). Batches hold a fixed 64 examples, so a method that picks shorter examples trains on more examples and takes more optimizer steps.

### 3.5 Tests and rules

**Main test.** Fixed as primary before the runs: the loss per token on 2,000 held-out examples in the pool's natural topic mix. It is pooled over tokens, so longer replies count more.

**Topic-balanced loss.** The mean of the 32 per-topic losses. It was added after the first experiment as an exploratory measure.

**Test sets.** Table 1 and Figures 1–2 use this original held-out set. To confirm wins found on it, we drew new test sets (2,000 natural-mix examples and 3,200 topic-balanced examples, 100 per topic). We re-ran the key methods on new seeds 5–9 on these sets (§4.4).

**Junk pool.** A separate pool tests robustness. Twenty percent of its examples are junk: half have random-token replies, and half pair a real prompt with another example's reply.

**Equivalent data.** This measure says how much randomly selected data would reach a method's main-test loss. We read it off random-selection runs at 0.5, 1 and 5 times the budget, assuming the loss falls by a fixed amount per doubling between neighboring runs (compare [@hernandez2021]). For example, 1.09× means a method is worth 9% more random data.

**Seeds and the win rule.** Methods run with 3 to 10 seeds (Table 1). Before the runs we fixed the win rule: a method beats random only if its loss is lower on every paired seed.

---

## 4 Results

### 4.1 Curiosity measured during training did not beat random

Figure 1 and Table 1 show every method. None of the 11 planned scores and teachers beat random selection on the main test. The best, T-EXCESS and T-LEARN, tie it (1.00× and 0.99× equivalent data), and MID-PPL is worth the least (0.39×).

By contrast, training on the whole pool, at five times the compute, lowers the main-test loss by 0.031. At equal compute, no method lowered it by more than 0.002.

Four methods added after seeing the results do clear the random line:
- two obtain the weight-change ranking more cheaply (§4.3);
- one samples shorter examples (§4.4);
- one is random selection with smaller batches, which takes more optimizer steps (1.04×; §4.4).

**[Figure 1 — NEW, one column.]** Spec: a scatter of equivalent data (y) against share of the budget spent measuring (x, 0–15%), one point per equal-compute method from table1_v2.csv, with vertical bars for the range over seeds.
- Draw a dashed line at 1.0 (random).
- Connect the weight-change family with a line, in this order: WC-Count, T-LEARN, WC-ONCE†, PRETRAIN-T†. Label each point.
- Draw short random† as an open marker. Draw other methods as grey points, labeled only where there is room (at least T-LLM and MID-PPL, with MID-PPL marked as extrapolated).
- Jitter points at 0% slightly so they do not overlap.
- Move the current bar chart (old Figure 1) to Appendix A.

Caption: *Equivalent data against the share of the budget spent measuring curiosity, for every equal-compute method (higher is better; 1.0 = random selection; bars show the range over seeds). The line joins the weight-change family: the score measured every round (WC-Count), predicted by a cheap teacher (T-LEARN), measured once (WC-ONCE†), and predicted from earlier runs with no measuring (PRETRAIN-T†). The open marker is short random†, which samples shorter examples and measures nothing. † = added after seeing results.*

**[Table 1 — keep as built.]** Add to its caption: *Original held-out set; the topic-balanced loss is the mean of the 32 per-topic losses (exploratory).*

### 4.2 Why curiosity went wrong

Four problems explain most of the failures (Appendix E).

**Memorizing looks like progress.** REPEAT's duplicated examples are memorized fast, so their probe loss falls fast. Under LP-rel it fell from 0.67 to 0.07, and REPEAT's share of training rose to 6–7%, three times its 2% share of the pool.

**Measuring costs training time.** Measuring every topic every round took 10% of the budget for the loss-based scores, 14% for the correctness-based ones (which also generate answers), and 15% for weight change. As a result, these methods trained on 4–13% fewer examples than random selection.

**Plausible junk fools some scores.** In the junk pool, GOLD-ref and WC-Count cut random-token replies to under 3% of training, against 10% under random selection. But GOLD-ref ranked the mismatched replies near the top. Their rank score rose from 0.71 to 0.96 on a 0–1 scale, against 0.07 or less for random tokens, and GOLD-ref trained on them about as often as random selection did (9.2% against 10.0%).

**An outside judge chose worst.** T-LLM, which asks a 7B model what is interesting, had the worst main-test loss of all teachers: 0.0099 above random selection. It also chose duplicated examples 9% of the time. Teachers that predicted the learner's own signals did better.

### 4.3 What matters more than when, and measuring less did better

Does curiosity help through *which* data it chooses, or *when* it shows it? We replayed the exact examples chosen by WC-Count and LP-abs in shuffled order, with the same learning-rate schedule. Shuffling made results slightly worse on 6 of 6 seed pairs (+0.0007 and +0.0012; Figure 2, left), so the chosen order helped a little. But both methods stayed worse than random selection, so which data they chose mattered more.

Order can matter. Sorting the same examples from easy to hard by the base model's loss hurt badly: +0.042 against the shuffled order, even with the junk removed (Appendix F). Curiosity's own order, however, did not sort examples by difficulty.

The ranking itself barely moved. The weight-change ranking from round 1 had a rank correlation of 0.95 with the rankings from rounds 2–7 (5 seeds), and topics did not lose priority as they were learned (Appendix E). If the ranking is stable, measuring it less should cost little, and it did better:
- **WC-ONCE†** measures once, in round 1, and keeps that ranking. It beat measuring every round by 0.0020 on 5 of 5 seeds (Figure 2, right), spending 2% of the budget instead of 15%. It beat random selection on the topic-balanced loss (5/5; not re-run on new seeds) and tied it on the main test.
- **PRETRAIN-T†** uses T-LEARN's ridge model, trained beforehand on the weight-change scores logged in earlier runs ⟦verify: which runs and seeds⟧, with inputs that cost nothing to compute. It measures nothing during training. It beat random selection on both the main test (−0.0013) and the topic-balanced loss (−0.0043), on 5 of 5 seeds each (1.07×) ⟦verify: you reported −0.0018 and −0.0050 by its rule; use one set of numbers and say which test set⟧.

Across this family, equivalent data rose as the cost of measuring fell: 0.92× at 15%, 0.99× at 5%, 1.02× at 2%, and 1.07× at none (Figure 1).

There are two caveats. First, PRETRAIN-T needs earlier runs on the same pool, whose compute we do not charge, so it shows what a stable ranking is worth, not a free method for new data. Second, like the score it predicts, it favored shorter examples (⟦fill: its tokens per example⟧ against 484 for random selection ⟦verify⟧), which by itself is worth a lot (§4.4).

**[Figure 2 — keep as built.]** Change the caption's first sentence to: *Left: replaying the exact examples chosen by WC-Count and LP-abs in shuffled order (3 seeds each) made results only slightly worse.*

### 4.4 The teacher and short examples: neither wins outright

**The teacher.** T-LEARN spends 4.8% of the budget measuring. On the new test sets (seeds 5–9), it tied random selection on the main test (0.0000) and beat it on the topic-balanced test by 0.0040 (5/5). This confirmed its win on the original set (−0.0031, 10/10). About 70% of that gain came from the smallest third of topics, so it helped topics that are under-represented in the pool. On the junk pool it beat random selection by 0.0032 (5/5).

**What it chose.** Its examples were shorter than random selection's: 435 against 484 tokens, counting prompt plus reply. So despite its measuring cost, it trained on more examples (10,584 against 9,984).

To test whether length alone explains its gain, we added **short random†**. It samples each example with probability proportional to e^(−λ·length), with λ set so that its average length matches T-LEARN's (λ = 0.000701 per token; 0.000616 on the junk pool). It measures nothing.

**Neither wins outright (Figure 3).** On the new sets, short random beat random selection on the main test by 0.0020 and on the topic-balanced test by 0.0039 (5/5 each). On the topic-balanced test it tied T-LEARN (+0.0001; T-LEARN was better on 3 of 5 seeds).

On the junk pool, short random beat random selection by only 0.0009 and lost to T-LEARN by 0.0022 (5/5). T-LEARN trained on 7% junk; short random trained on 20%.

So on clean data, short random is as good or better than the teacher and costs nothing. On data with junk, the teacher is better, without being told what junk looks like.

**Where the short-example gain comes from.** With a fixed batch of 64 examples, short random fits 12% more examples (11,139 against 9,980), and more optimizer steps, into the same compute.
- Stopping it at random selection's example count (SHORT-N†) removed its main-test gain.
- Giving random selection the same number of steps through smaller batches (RAND-STEPS†) recovered 45% of that gain (Appendix H).

So on the main test, the gain is mostly more practice, not better choices. On the topic-balanced test, SHORT-N kept a third of the gain (−0.0013 of −0.0039), so which examples it chooses matters there too.

The gains also land where the practice was. For both methods, on the shortest quarter of test replies, loss fell by about 0.020 ⟦verify: both methods⟧. The longest quarter got slightly worse (+0.0003 to +0.0021).

**Why the curiosity score leans short.** Part of the lean is built in. Cutting probe replies shorter raised the weight-change score in 24 of the 27 topics that have a probe reply of at least 256 tokens. Whether this comes from averaging the loss over fewer tokens, or from the start of a reply producing the largest updates, remains open.

Part of the lean is content: at a fixed length, the topic ranking still agreed with the original at 0.71.

Curiosity found the length signal; inspecting its choices is how we found it. But the score would lean short even where short examples do not help, as in a setting reported by Xia et al. [@xia2024less].

**[Figure 3 — keep as built.]**
**[Figure 4 and the in-text comparison table — move both to Appendix H.]**

---

## 5 Discussion

**What curiosity did.** In compute-matched fine-tuning, the curiosity scores acted as a fixed preference, set in the first round, for some topics and for short examples. Measured live, that preference cost more than it returned. Obtained cheaply, it helped. On clean data, a free length-only rule captured much of that help. The learned teacher's clearest benefit of its own was avoiding junk without being told what junk was.

**Lessons for data selection.** Charge the cost of measuring to the budget. Compare against random controls matched on simple properties such as example length and number of optimizer steps. If the ranking is stable, measure once. Prefer the learner's own signals to an outside judge.

**For human–AI interaction.** Ideas from human curiosity transferred unevenly. Learning progress, which people track when they explore [@ten2021], rewarded memorization, which people would call rote learning. An LLM asked what is "interesting" chose worst, while signals from the learner itself did better. Short, digestible examples gave a small model more practice per unit of compute. This echoes common advice for human learners, but we do not claim it extends beyond our setup.

**Limitations.**
- **Scope.** We tested one 1B model and one pool, mostly with LoRA. A two-seed check with full fine-tuning showed the same pattern (Appendix G).
- **Seeds and effect sizes.** Most methods have 3 to 5 seeds. Gains over random selection are small (at most 0.005 in loss per token) next to five times more data (0.031).
- **The random baseline.** Random selection with smaller batches also beat our random baseline (1.04×). So the fixed batch size of 64 leaves some benefit of extra steps unused, for every method.
- **Benchmarks.** Our main measure is loss. On GSM8K, a generated math set, IFEval and KodCode (Appendix G), repeated evaluations of one model varied by up to 2 points, and few differences held on every seed. T-LLM gained 2.7 points on GSM8K (3/3) despite its poor loss. ⟦fill: the other differences that held on every seed, with sizes: MID-PPL and short random on GSM8K, STATIC-E2H on IFEval⟧
- **Methods added after seeing results.** Short random, PRETRAIN-T and WC-ONCE were added after seeing results. Whether short examples help elsewhere depends on how long the answers need to be.

**Future work.** Compute the weight-change score from real training batches, without separate probes. Match batches on tokens rather than examples. Test random subsets of tokens to explain the score's lean toward short text.

---

## 6 Conclusion

Can a language model choose its fine-tuning data the way curious people do? Measured live, at a fair price, curiosity did not beat random selection. Memorization and plausible junk fooled it, and measuring cost more than it returned. Its ranking was stable, and obtained cheaply it helped, but much of that help came through shorter examples, which a free control reproduces on clean data. The learned teacher still helped under-represented topics and, unlike the control, avoided junk without being told what junk was. Curiosity found a useful signal; it did not know why the signal was useful.

---

## Disclosure (keep, before the references)

Experiment code and the first draft of this paper were written with help from Claude (Anthropic). All experiments, results and claims were checked by the author.

---

## Appendix changes from v2

Keep the v2 appendix plan as built, with these changes:
- **A:** add the old Figure 1 (equivalent-data bars).
- **B:** add definitions of WC-ONCE, PRETRAIN-T (which runs its ridge model was trained on, and its inputs), short random, SHORT-N and RAND-STEPS.
- **H:** add the old Figure 4 and the short random vs. T-LEARN comparison table that was in §4.4. Write the table's tied cell as "tied (+0.0001; T-LEARN better on 3/5)".
- Every appendix caption that reports results should say which test set and seeds it uses.
