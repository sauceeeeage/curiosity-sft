# Paper draft — Part 2 (to be typeset in the existing paper/ folder)

Conventions for this draft:
- ⟦fill: …⟧ marks a value or detail that Claude Code takes from the results, reports or PLAN. It is never estimated.
- ⟦verify: …⟧ marks a statement I believe is right but whose wording or number must be checked against the results.
- Every other number must also be checked against the results files before typesetting.
- [@key] is a citation. Use the matching key in the existing paper/refs.bib. The list at the end says which entries are new.
- **[Figure …]** and **[Table …]** blocks give the spec and caption for each float.
- "Appendix X" refers to the appendix plan at the end.

---

## Title

Does Curiosity Help a Language Model Choose What to Learn? A Compute-Matched Study of Fine-Tuning Data Selection

**Author:** Shaotong Sun, Brown University

---

## Abstract

Curious people choose what to learn by how fast they are improving, what they partly know, and what would change them most. Can a language model choose its own fine-tuning data the same way?

We fine-tune a 1B-parameter model (OLMo 2) with LoRA on a 50,000-example pool of instructions and code split into 32 topics. We compare 13 curiosity scores and teachers with random selection at equal compute, charging the compute spent measuring curiosity to the training budget.

No curiosity method beat random selection on our main test, while five times more data helped far more than any way of choosing data. Curiosity went wrong in four ways:
- learning-progress scores mistook memorizing for learning;
- measuring ate into the budget;
- plausible junk looked interesting;
- an LLM asked to judge what is interesting chose worst.

What the model trained on mattered more than when, and the first curiosity ranking predicted later ones closely, so measuring once was enough.

A cheap learned teacher beat random selection when every topic counts equally and when the pool held junk. We later added a control that only samples shorter examples. It matched the teacher on the first test and lost to it on the second. Neither wins outright.

---

## 1 Introduction

People do not choose what to learn at random. Psychology describes curiosity as a pull toward three things:
- things we are getting better at [@oudeyer2007];
- gaps in what we partly know [@loewenstein1994; @kang2009];
- information that would change what we believe the most [@gottlieb2013; @kidd2015].

People also track their own learning progress when choosing what to explore [@ten2021]. If a language model could follow the same pulls when choosing its own training data, it might learn more from the same compute.

Machine learning has borrowed these ideas before. Learning-progress curricula choose the tasks whose loss is falling fastest [@graves2017]. Recent methods adapt a language model's data mix or goals to its learning progress [@albalak2023; @jiang2024ado; @gaven2025; @chen2025sec].

But curiosity is not free. Every measurement takes forward or backward passes on probe examples, and that compute could have gone into training. We ask whether curiosity still helps when its cost counts.

We fine-tune OLMo 2 1B [@olmo2024] with LoRA [@hu2022lora] on a pool of 50,000 examples from Tülu 3 [@lambert2024tulu3] and KodCode [@xu2025kodcode]. The pool is grouped into 32 topics, plus two trap topics: one of gibberish and one of duplicated examples. We turn each psychological idea into a score that the model computes for every topic, and add teachers that predict those scores. We then compare 13 scores and teachers with random selection at equal compute, with win rules fixed before the runs and 3 to 5 seeds per method.

Our findings answer four questions:

1. **Does curiosity beat random selection?** No score or teacher beat random selection on our main test. Training on five times more data helped far more than any way of choosing data (§4.1).
2. **Why not?** Learning-progress scores mistook memorizing for learning. Measuring ate into the budget. Plausible junk looked interesting. An LLM judge of what is interesting chose worst (§4.2).
3. **Does it matter what the model learns, or when?** Which data the model trained on mattered more than its order. The first curiosity ranking predicted later ones so closely that measuring once beat measuring every round (§4.3).
4. **Is the teacher's gain curiosity?** A cheap learned teacher beat random selection when every topic counts equally and when the pool held junk. Its choices favored short examples. A control that samples short examples at random, with no measuring, matched it on clean data but not on junk (§4.4).

We do not propose a new method. Our contribution is a careful, compute-matched comparison of curiosity-driven data selection for fine-tuning, with diagnostics of where its gains come from and where they fail.

---

## 2 Related Work

**Curiosity in people.** Psychology links curiosity to an information gap: wanting to know more about something already partly known [@loewenstein1994]. Curiosity peaks at intermediate confidence [@kang2009]. Infants attend most to things that are neither too simple nor too complex [@kidd2012], and curiosity is tied to the expected gain in information [@gottlieb2013; @kidd2015; @gureckis2012]. Learning progress, the rate at which prediction error falls, has been proposed as a formal account of curiosity and used as an intrinsic reward for artificial learners [@schmidhuber2010; @oudeyer2007].

**Learning progress for neural networks.** Graves et al. [@graves2017] used a bandit to choose tasks by learning progress. For language models:
- online data mixing [@albalak2023] and adaptive data optimization [@jiang2024ado] reweight data sources as training goes;
- MAGELLAN predicts learning progress over a large space of goals [@gaven2025];
- self-paced and self-evolving curricula apply related ideas to LLM training and reasoning [@do2026space; @chen2025sec];
- PROGRESS prioritizes concepts by relative error [@yang2026progress].

Like these methods, we score groups of examples (topics), not single examples. Curricula that only reorder data often help little under standard training budgets [@bengio2009; @wu2021].

**Data selection for fine-tuning.** RHO-LOSS prefers points that are learnable and not yet learned, judged against a reference model [@mindermann2022]; our T-EXCESS teacher follows this idea. Marion et al. [@marion2023] keep examples in a middle band of perplexity; this is our MID-PPL baseline. LESS selects instruction data by gradient similarity and notes that gradient size favors short examples [@xia2024less], a point that returns in §4.4. At scale, random selection is often hard to beat [@xia2025random].

---

## 3 Setup

### 3.1 Model, data and topics

We fine-tune OLMo-2-0425-1B with LoRA (⟦fill: rank, alpha, target modules⟧; learning rate ⟦fill⟧ with ⟦fill: schedule and warmup⟧; maximum length ⟦fill⟧ tokens).

The pool holds 50,000 examples from the Tülu 3 SFT mixture and KodCode (⟦fill: counts per source⟧). We embed each prompt with ⟦fill: embedding model⟧ [@xiao2024cpack] and group the real data into 32 topics with ⟦fill: clustering method⟧. Topics range from 865 to 2,422 examples, so the pool's natural mix is far from uniform (Appendix D).

Two trap topics, each about 2% of the pool ⟦verify⟧, test whether curiosity can be fooled:
- NOISE: ⟦fill: what the gibberish is⟧;
- REPEAT: ⟦fill: what is duplicated and how often⟧.

### 3.2 Choosing data by curiosity

Training runs in ⟦verify: 8⟧ rounds. At the start of each round, a selector gives every topic a score. The scores become sampling weights (⟦fill: how, e.g. rank-normalized and mixed with a small uniform share⟧). Each batch of 64 examples is drawn by sampling topics by these weights, then examples at random within each topic. Scores are measured on a few fixed probe examples per topic that are never trained on.

### 3.3 Curiosity scores and teachers

We test four families of curiosity score, each computed by the learner itself. Full definitions are in Appendix B.

- **Learning progress: is the loss on this topic still dropping?** LP-rel uses the relative drop in the topic's probe loss since the last round. LP-abs uses the size of the change in either direction, so it also notices forgetting.
- **Partly known: is this topic partly known, but not yet learned?** GOLD-ref prefers topics whose probe loss is ⟦fill: one plain line on the GOLD-ref rule and its reference⟧. Its name comes from the "Goldilocks" zone of the infant studies [@kidd2012].
- **Weight change: how much would this topic change the model?** WC-Count takes the gradient of the topic's probe loss. Using the optimizer's current step size for each weight, it counts how many weights in the LoRA A matrices that gradient would move by more than 1/256 of their current value. It updates neither the model nor the optimizer. WC-Adam ⟦fill: one plain line⟧.
- **Correctness instead of loss.** On math and code topics, where answers can be checked, LP-solve and GOLD-solve use the share of probe problems the model solves in place of loss. They also pay for generating answers.

**Teachers** predict what is worth learning instead of measuring it:
- **T-LEARN** is a ridge regression that predicts each topic's weight-change score from cheap inputs:
  - a 32-number summary of the topic's content (a PCA of its embedding);
  - its last two scores;
  - the rounds since it was last measured;
  - the share of the budget used;
  - the examples it has left.
  
  It measures every topic in round 1 and only about 9 of 34 per round after that, using its predictions for the rest.
- **T-EXCESS** prefers topics where the learner's loss is furthest above that of a 7B model (⟦fill: model name⟧), in the spirit of RHO-LOSS.
- **T-LLM** asks a 7B instruction-tuned model (⟦fill: model name⟧) which topics are most interesting, given a short description of each. T-LLM-BLIND ⟦fill: one plain line⟧.

**Baselines:**
- random selection in the natural mix (RAND);
- uniform over topics (UNIF);
- highest loss first (HIGH-LOSS);
- a fixed subset of middle-perplexity examples (MID-PPL) [@marion2023];
- a fixed easy-to-hard curriculum (STATIC-E2H).

⟦verify: these lists add up to the "13 curiosity scores and teachers" counted in Table 1; name any method that is missing or extra⟧

### 3.4 Equal compute

Every run gets the same compute budget, about the cost of training on 10,000 random examples (⟦fill: tokens and FLOPs⟧). We count compute from model size and tokens. For a model with N parameters, a forward pass costs about 2N operations per token. A LoRA backward pass costs about another 2N, because gradients still flow back through the frozen weights.

- **Measuring is charged.** Every forward or backward pass spent measuring curiosity counts against the same budget, so a method that measures more trains on less.
- **One-time work is not charged.** This includes work done once for the whole project, such as clustering the pool or scoring the probes with the 7B model. Appendix A lists it.
- **Batch size is fixed at 64 examples.** A method that picks shorter examples therefore trains on more examples and takes more optimizer steps within the same budget. This matters in §4.4.

### 3.5 Tests and rules

**Tests:**
- **Main test:** the loss per token on 2,000 held-out examples in the pool's natural topic mix. The loss is pooled over all tokens, so longer replies count more.
- **Topic-balanced test:** 3,200 held-out examples, 100 per topic, with every topic counting equally (⟦verify: computed as the mean of per-topic losses⟧). Before the runs we fixed the main test as primary and labeled this test exploratory.
- **Junk pool:** a separate pool in which 20% of examples are junk, used to test robustness. Half the junk replies are random tokens; the other half are real replies attached to the wrong question ⟦verify: how the mismatched replies were made⟧.

**Equivalent data.** Loss differences are small, so we also report equivalent data: how much randomly selected data would reach the same main-test loss. It is read off random-selection runs at 0.5, 1 and 5 times the budget (⟦fill: how the curve is fitted between these points⟧; compare [@hernandez2021]). For example, 1.09× means a method is worth 9% more random data.

**Rules:**
- Each method runs with 3 to 5 seeds; Table 1 gives the number.
- Before the runs, we fixed what counts as a win (⟦fill: the rule⟧). We report every comparison as a mean difference, together with the number of seeds on which it holds (for example, 5/5).
- Results that looked like wins, including every win on the exploratory test, were re-run on 5 new seeds (5–9) and a newly drawn test set.
- Methods added after seeing results are labeled post hoc.

---

## 4 Results

### 4.1 No curiosity score beat random selection on the main test

Figure 1 shows each method's equivalent data. No curiosity score or teacher clears the random line. The best, the learned teacher T-LEARN, is worth 0.99× random data, and ⟦fill: the worst method and its value⟧ is worth the least.

By contrast, training on the whole pool, at five times the compute, lowers the main-test loss by 0.031. No selection method lowered it by more than 0.0020 at equal compute.

The one bar past the random line is not curiosity. It is random sampling that prefers shorter examples, worth 1.09× random data, which we added after seeing the results (§4.4). Table 1 lists every method.

**[Figure 1 — one column, 3.3 in wide.]** Spec: horizontal bars of equivalent data for every equal-compute method, sorted. Add a dashed line at 1.0 (random). Outline the post hoc short-random bar. Note the 5× full-pool run as off the chart. Redraw S1 at 8–9 pt with plain labels.
Caption: *Equivalent data at equal compute: how much randomly selected data each method is worth (1.0 = random selection). No curiosity score or teacher clears the random line. Training on the whole pool (5× compute) is off the chart. The outlined bar, random sampling of shorter examples, was added after seeing the results. ⟦fill: what the error bars show⟧*

**[Table 1 — one column, or full width if it does not fit.]** Spec: generate it from results/tables/table1_v2.csv, not from the older Table 1 in the skeleton.
- Rows: one per method, grouped as learning progress, partly known, weight change, correctness, teachers, baselines and post hoc.
- Columns:
  - number of seeds;
  - share of the budget spent measuring;
  - main-test loss minus RAND (mean, with k/n seeds better than RAND);
  - topic-balanced loss minus RAND (mean, with k/n);
  - equivalent data.
- Mark post hoc rows with †.

Caption: *All methods at equal compute. Loss columns show loss minus random selection (lower is better; k/n = seeds better than random). † = added after seeing results.*

### 4.2 Why curiosity went wrong

Four problems explain most of the failures (details in Appendix E).

**Memorizing looks like progress.** Learning-progress scores reward topics whose probe loss is falling fastest. The REPEAT topic's examples are duplicated, so its loss falls fast as they are memorized. Under LP-rel, REPEAT's probe loss fell from 0.67 to 0.07 over training, and its share of training rose to about 6–7%. That is three times its 2% share of the pool, which is about what random selection gave it.

**Measuring costs training time.** Measuring every topic every round used:
- 10% of the budget for the loss-based scores;
- 14% for the correctness-based scores, which must also generate answers;
- 15% for the weight-change scores (Table 1).

Under equal compute, that share comes out of training. These methods trained on about 5–13% fewer examples than random selection ⟦verify⟧.

**Plausible junk fools some scores.** In the junk pool, random-token replies were easy to spot. GOLD-ref and WC-Count cut them to under 3% of training, against 10% under random selection.

Replies attached to the wrong question were not easy to spot. GOLD-ref rated those topics as highly interesting: their score rose from 0.71 to 0.96 over training, against 0.07 or less for random tokens. It trained on them about as often as random selection did (9.2% against 10.0%).

**An outside judge chose worst.** Asking a 7B model which topics are interesting (T-LLM) gave the worst result of all the teachers: main-test loss 0.0098 higher than random selection. It also chose duplicated examples 9% of the time. Teachers that predicted the learner's own signals did better (Table 1).

### 4.3 What the model trains on matters more than when

Does curiosity help through *which* data it chooses or *when* it shows that data? We replayed the exact examples chosen by WC-Count and LP-abs in shuffled order, with the same learning-rate schedule (Figure 2, left). Shuffling made results slightly worse on 6 of 6 seed pairs (+0.0007 and +0.0012 on average) ⟦verify⟧, so the order curiosity chose helped a little. But both methods remained worse than random selection, so which data they chose mattered more than its order.

Order is not irrelevant. Sorting the same examples from easy to hard by the base model's loss hurt badly: +0.042 against the shuffled order, even with the junk removed (Appendix F). Curiosity's own order, however, did not sort examples by difficulty, and its effect was small.

The ranking of topics also barely moved during training. The weight-change ranking from round 1 had a rank correlation of 0.96 with the rankings from later rounds (5 seeds). Topics did not lose priority as they were learned, so the score showed no sign of boredom (Appendix E).

So we measured it once, in round 1, and kept that ranking for the whole run (WC-ONCE). This beat measuring every round by 0.0020 on 5 of 5 seeds (Figure 2, right). It spent 2% of the budget on measuring instead of 15%. In our setup, curiosity acted like a fixed preference set early, not a signal that tracks what the model has already learned.

**[Figure 2 — one column, two panels.]** Spec: from S2, with plain axis labels.
- Left: main-test loss of the original run against a shuffled replay of the same examples, for WC-Count and LP-abs, with paired seeds joined by lines.
- Right: main-test loss of WC-Count (measured every round) against WC-ONCE (measured once), per seed.

Caption: *What versus when. Left: replaying the exact examples chosen by WC-Count and LP-abs in shuffled order (3 seeds each) changed main-test loss only slightly. Right: measuring the weight-change score once, in round 1 (WC-ONCE), beat measuring it every round (5 seeds). Lower is better.*

### 4.4 The teacher and short examples: neither wins outright

**The teacher.** T-LEARN spent 4.8% of the budget on measuring. It tied random selection on the main test (0.0000) but beat it on the topic-balanced test by 0.0040. That win held on 5 of 5 new seeds with a new test set. 71% of the gain came from the smallest third of topics, so on this test it helped topics that are under-represented in the pool. On the junk pool, it beat random selection by 0.0032 (5/5).

**What it chose.** T-LEARN's examples were somewhat shorter than random selection's: 436 tokens on average against 484 ⟦verify: whether length counts prompt plus reply⟧. Despite its measuring cost, it trained on more examples than random selection did (10,556 against 9,977) ⟦verify⟧. To test whether length alone explains the gain, we added a control after seeing these results:

- **Short random** samples each example with a probability that falls off exponentially with its length, in proportion to e^(−λ · length).
- Its one setting, λ, is chosen so that its average example length matches T-LEARN's (λ = 0.000701 per token; 0.000616 on the junk pool).
- It needs no measuring, so it costs nothing beyond training.

**Neither wins outright (Figure 3).** The two methods split the three tests:

| Test | Short random vs. random | Short random vs. T-LEARN |
|---|---|---|
| Main | better by 0.0020 (5/5) | better |
| Topic-balanced | better by 0.0039 (5/5) | tied (+0.0001; each better on 3 and 2 of 5 seeds) |
| Junk pool | ⟦fill⟧ | worse by 0.0022 (5/5) |

On the junk pool, T-LEARN trained on 7% junk; short random, which cannot tell junk from good data, trained on 20%. So on clean data, short random is better and costs nothing. On data with junk, the teacher is better, and it needed no prior knowledge of what the junk was.

**[Figure 3 — one column.]** Spec: S4. Three panels (main test, topic-balanced, junk pool), each showing loss minus RAND for T-LEARN and short random. Dots are seeds, bars are means, and a dashed zero line marks RAND.
Caption: *T-LEARN versus short random (loss minus random selection; lower is better; dots are seeds, bars are means). Short random is better on the main test, ties on the topic-balanced test and loses on the junk pool. Main and topic-balanced: seeds 5–9 on the new test sets. Junk pool: seeds 0–4.*

**Where the short-example gain comes from (Figure 4).** With a fixed batch of 64 examples, shorter examples fit more examples (11,139 against 9,980, +12%) and more optimizer steps into the same compute. Two runs separate these effects:

- Stopping short random at random selection's example count removed its main-test gain.
- Running random selection with smaller batches, so that it takes as many steps as short random, recovered about half of that gain ⟦verify⟧.

On the topic-balanced test, short random kept part of its gain even when stopped at random's example count, so which examples it chooses also matters there ⟦verify⟧.

The gains also land where the practice was. On the shortest quarter of test replies, loss fell by about 0.020. The longest quarter got slightly worse (+0.0003 to +0.0021) ⟦verify: which methods these numbers cover⟧.

**[Figure 4 — one column, two panels (new).]** Spec:
- (a) Main-test loss minus RAND, per seed, for short random, SHORT-N (short random stopped at RAND's example count) and RAND-STEPS (RAND with batches of 57–58 so that its step count matches short random's).
- (b) Loss minus RAND by quarter of test-reply length, for T-LEARN and short random.

Caption: *Where the short-example gain comes from. (a) Stopping short random at random's example count (SHORT-N) removes its main-test gain; giving random selection the same number of steps (RAND-STEPS) recovers about half of it. (b) Gains concentrate on the shortest test replies. Lower is better.*

**Why the curiosity score leans short.** Part of the lean is built into the score. Cutting the same replies shorter raised the weight-change score in 24 of the 27 topics tested ⟦verify: why 27⟧. We do not yet know whether this comes from averaging the loss over fewer tokens or from the start of a reply producing the largest updates. A test on random subsets of tokens would separate the two.

Part of the lean is content. With length held fixed, the topic ranking still agreed with the original at 0.71.

So curiosity found the length signal: inspecting its choices is how we found it. But the score would lean short even on data where short examples do not help. Xia et al. [@xia2024less] report a setting where short-biased selection hurt.

---

## 5 Discussion

**What curiosity did and did not do.** In compute-matched fine-tuning, the curiosity scores behaved like fixed preferences set in the first round. The teacher's measurable benefits came through two routes:
- a preference for short examples, which a free length-only control matches on clean data;
- avoiding junk, which that control cannot do.

**Lessons for curiosity-driven data selection.**
- Charge the cost of measuring to the budget.
- Compare against simple random controls matched on properties such as example length.
- If the ranking is stable, measure once.
- Prefer the learner's own signals to an outside judge.

**For human–AI interaction.** Ideas from human curiosity transferred unevenly:
- Learning progress, a standard model of human curiosity [@ten2021], rewarded memorization, which people would call rote learning rather than learning.
- An LLM asked what is "interesting" chose worst, while the learner's own signals did better.
- Short, digestible examples gave a small model more practice per unit of compute, which echoes common advice for human learners. We do not claim the analogy holds beyond our setup.

**Limitations.**
- We tested one 1B model and one 50,000-example pool, mostly with LoRA. A two-seed check with full fine-tuning showed the same pattern (Appendix G).
- Most methods have 3 seeds; the key comparisons have 5.
- The differences between methods are small (0.002–0.004 in loss per token) next to the effect of five times more data (0.031).
- Our main measure is test loss. We also scored GSM8K, a generated math set, IFEval and KodCode (Appendix G); ⟦verify: no curiosity method beat random selection consistently across seeds on them, and repeated evaluations of one model varied by up to 2 points⟧.
- Short random was added after seeing the results.
- Whether short examples help elsewhere depends on how long the answers need to be.

**Future work.**
- Compute the weight-change score from the real training batches, with no separate probes.
- Match batches on tokens instead of examples.
- Run the random-token-subset test above.

---

## 6 Conclusion

We asked whether a language model can pick its own fine-tuning data the way curious people do, with the cost of measuring curiosity charged to the budget. It mostly could not beat random selection:
- 13 curiosity scores and teachers tied or lost on our main test.
- Five times more data helped far more.
- The scores were fooled by memorization and plausible junk.
- One early measurement carried as much information as measuring every round.

A cheap learned teacher did help topics that are under-represented in the pool, and it avoided junk without being told what junk was. But on clean data, a free control that simply samples shorter examples did as well or better. Curiosity found a useful signal; it did not know why the signal was useful.

---

## Appendix plan

Reuse tables and figures from the existing skeleton where noted. Give each one a real caption in place of "[Draft caption in the source.]", and refresh it from the latest results.

Claude Code writes 2–4 plain sentences per section. They only describe what that section's tables and figures show and make no new claims; I will review them.

Drop everything not listed here, including all Part 1 material.

- **A Compute accounting.** Reuse skeleton Tables 7 and 8 (compute by category; one-time costs and the curve-based views). Add a short table of the cost per token for training, for measuring each kind of score (forward only vs. forward and backward) and for the teachers.
- **B Method definitions.** New. One row per method in Table 1, giving:
  - the exact score rule, explained in words;
  - the number of probe examples;
  - how often it is measured;
  - its measuring cost.
  
  Take these from PLAN §4–§7 and the code.
- **C Rules, seeds and test sets.** New. Cover:
  - the pre-set win rule;
  - the seeds used for each comparison;
  - how the new test sets were drawn.
  
  Note that the new test sets could not be rebuilt bit-for-bit because of ⟦fill: reason, e.g. the 10-second timeout in the code sandbox⟧, and that a rebuilt copy gave the same conclusions (⟦fill: numbers from the 1R robustness check⟧).
- **D The 34 topics.** Reuse skeleton Tables 9 and 10, plus rows for NOISE and REPEAT.
- **E Why curiosity went wrong.** Reuse:
  - the cluster-share figure (skeleton Figure 2, or Figures 10–11 if clearer);
  - the REPEAT table (Table 28);
  - the junk-pool tables (Tables 11, 12 and 30);
  - the teacher table (Table 16);
  - the boredom check (Table 27).
- **F Order.** Reuse skeleton Figure 8 and Tables 13–15.
- **G Benchmarks, evaluation noise and full fine-tuning.** Reuse:
  - skeleton Tables 22–23 (benchmarks), refreshed with the latest runs;
  - Table 26 (evaluation noise);
  - Figure 6 with Tables 4–5 (full fine-tuning against LoRA).
- **H Length follow-ups.** New:
  - a table of RAND, RAND-short, SHORT-N and RAND-STEPS (examples, steps, main and topic-balanced loss minus RAND);
  - each topic's weight-change score before and after cutting replies shorter (the 24-of-27 test);
  - the junk share over training on the junk pool, for T-LEARN against short random;
  - each topic's share of training for T-LEARN against RAND.

### Disclosure (keep or delete)

Experiment code and the first draft of this paper were written with help from Claude (Anthropic). All experiments, results and claims were checked by the author.

---

## References

Use the existing paper/refs.bib entries and keys. These cited works should already be in it: Albalak 2023; Bengio 2009; Chen 2026 (SEC); Do 2026 (SPaCe); Gaven 2025; Gottlieb 2013; Graves 2017; Gureckis & Markant 2012; Hu 2022 (LoRA); Jiang 2025 (ADO); Kidd & Hayden 2015; Kidd, Piantadosi & Aslin 2012; Lambert 2024 (Tülu 3); Marion 2023; Mindermann 2022; Oudeyer, Kaplan & Hafner 2007; Schmidhuber 2010; Team OLMo 2024; Ten et al. 2021; Wu, Dyer & Neyshabur 2021; Xia et al. 2025 (random selection); Xiao et al. 2024 (C-Pack); Xu et al. 2025 (KodCode); Yang et al. 2026 (PROGRESS); and the benchmark papers cited in Appendix G.

New entries to add. Fetch their BibTeX by title from DBLP, arXiv or the publisher; never write one from memory.
- Loewenstein. The Psychology of Curiosity: A Review and Reinterpretation. Psychological Bulletin, 1994.
- Kang et al. The Wick in the Candle of Learning: Epistemic Curiosity Activates Reward Circuitry and Enhances Memory. Psychological Science, 2009.
- Hernandez, Kaplan, Henighan, McCandlish. Scaling Laws for Transfer. 2021.
- Xia, Malladi, Gururangan, Arora, Chen. LESS: Selecting Influential Data for Targeted Instruction Tuning. ICML 2024.
