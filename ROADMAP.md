# Roadmap

`sal-torch` makes transformers **survive compression**, by measuring what a
given model stands to lose, routing it to the method that suits it, and training
it to reorganize around the structure you remove.

This document is where the project is going. Dates are release dates, not
promises about the future ones.

**v0.7.0 is the first release whose numbers were produced by the shipped
pipeline.** Everything published before it was measured by the research
scripts, and the release gate below is where the two were finally made to
agree: six bands pre-registered before the runs, five reproduced, one failed
and is recorded as failed.

---

## Shipped

### v0.1.0: Core SAL + Fragility Index · 2026-06-25

The mechanism and the diagnostic.

- **SAL training-time head masking** (`SALConfig`, `HeadMasker`, `SALCallback`,
  `SALTrainer`): heads are progressively silenced during a training window and
  *stay* silenced, forcing the model to redistribute their function into the
  survivors. Three lines to add to a HuggingFace `Trainer`, or bring your own
  PyTorch loop.
- **Fragility Index** (`compute_fi`, `FIScanner`, `FIMonitor`): a `[0,1]`
  structural score for how much redundant pathway a model's attention graph
  has. Low FI = robust, high FI = fragile. Purely diagnostic; usable with or
  without SAL.
- Architecture auto-detection for 12 transformer families.

### v0.2.0: Know your model before you touch it · 2026-06-26

- **`PlasticityScanner`**: a three-axis absorption map (routing flexibility,
  inter-layer redundancy, intra-layer redundancy) that labels every layer
  `ELASTIC` / `SATURATED` / `HUB`, then turns it into concrete
  *prune-these* / *never-touch-these* head lists.
- **`sal.compare()`**: benchmark SAL against magnitude and random post-hoc
  pruning at a matched compression level. Plug in your own method.
- **Visual PDF reports** for every scanner.

### v0.3.0: Continual learning without replay buffers · 2026-06-27

- **`StructuralGuard`**: fine-tune on a new task without overwriting the old
  one. The structural map picks the critical attention heads and freezes them
  via gradient masking; the redundant heads stay free to absorb the new domain.
  No EWC, no replay buffer, no distillation. Head-level granularity, so some
  heads in a layer can be frozen while others keep learning.
- **`DriftMonitor`**, measure structural forgetting after *any* fine-tuning,
  guarded or not: a forgetting score, per-layer retention, and which layers
  changed class.

### v0.4.0: the Robustness Suite · 2026-07-29

**Shipped. Validated across four single-seed runs (below), then re-validated
across five seeds in v0.5.0, which confirmed most of it and corrected one
claim.**

We asked practitioners how they actually compress models. 33 people answered:

| How you compress | Share |
|---|---|
| Quantization (INT8 / INT4) | **39%** |
| Magnitude pruning | 24% |
| Distillation | 21% |
| Not compressing yet | 15% |

SAL was built and validated against **head pruning**. But most of you quantize.
So the question v0.4.0 has to answer is blunt:

> **Does a SAL-trained model survive quantization better than a standard one?**

If yes, structural resilience is a general property, not a pruning trick. If no,
we will say so in this document and scope SAL honestly.

**Answer: yes, but only if you fully fine-tune.** The full evidence, including
the two runs where SAL lost, is below.

**Scope:**

- ✅ **`RobustnessTest`**: run one model through a battery of degradations
  (INT8, INT4, head pruning at several rates, inference-time neuron dropout) and
  report baseline / after / delta / survived per method, plus an aggregate
  robustness score.
- ✅ **`robustness_compare()`**, the head-to-head: a SAL-trained model versus a
  standard one, across every method, with a winner per row.
- ✅ **Visual robustness reports**: bar and radar charts, JSON and PDF.
- ✅ **Honest publication of the result**, whichever way it lands.

INT4 uses bitsandbytes NF4 when `sal-torch[quant]` is installed, and falls back
to a simulated per-channel INT4 round-trip otherwise, so the row never silently
vanishes from a report.

### The evidence, in the order we got it

Four runs. Two of them SAL lost. They are all here because the losses are what
explain the wins.

Each run trains one model twice from identical weights: plain vs. SAL at
`prune_fraction=0.33`, then evaluates both **dense** under the battery. SAL
wins per category, scored by absolute accuracy:

| # | model / task | training | clean cost | quant | prune | combined |
|---|---|---|---|---|---|---|
| 1 | DistilBERT / SST-2 | full FT | +1.17pp | 1/2 | **2/2** | not tested |
| 2 | GPT-2 Medium / SST-2 | **LoRA r=16** | **-3.12pp** | 0/2 | 1/2 | 1/2 |
| 3 | Phi-2 2.7B / MMLU | **LoRA r=16** | -1.17pp | 0/2 | 1/2 | 0/2 |
| 4 | GPT-2 Medium / SST-2 | **full FT** | +0.39pp | **2/2** | **2/2** | **2/2** |

Run 1 also tested inference-time neuron dropout at 10% and 20%; the standard
model won both, by 0.5pp and 0.6pp, inside that run's noise floor. Runs 2-4 do
not test dropout, so it gets no column.

**Run 1: DistilBERT.** Head pruning: a large, real win. At 50% of heads removed
the standard model gives up 14.3% of its accuracy and the SAL model gives up
6.7%, less than half. Quantization: nothing measurable, every margin under one
accuracy point, and INT4 made the *standard* model look better than fp32, which
is the giveaway that you are reading sampling noise. We published that as "SAL
is pruning-specific" and went looking for a scale where quantization hurts.

**Runs 2 and 3: LoRA.** Both negative. On GPT-2 Medium, SAL lost four of six
compressed variants and paid 3.1 points of clean accuracy for the privilege. On
Phi-2 2.7B every margin landed within one or two eval examples of zero, and the
premise failed outright: NF4 cost Phi-2 *nothing* (0.4570 dense → 0.4570 int4 at
a third the size), so there was no damage for SAL to mitigate. What did hurt
Phi-2 was head pruning, -7.8pp at 33%, and SAL did not help there either.

At that point the plausible readings were "SAL does not scale" or "LoRA starves
it", and they were confounded: model size and training method had varied
together across every run.

**Run 4: the control.** Same model, task, data, seed and battery as run 2. The
only change is that every weight moves instead of rank-16 adapters:

```
variant           baseline       SAL     delta  base_size  sal_size    winner
-----------------------------------------------------------------------------
dense               0.8848    0.8887   +0.0039     1419.3    1419.3       SAL
int8                0.8828    0.8887   +0.0059      513.3     513.3       SAL
int4                0.8750    0.8926   +0.0176      361.9     361.9       SAL
prune33             0.8359    0.8555   +0.0195     1419.3    1419.3       SAL
prune50             0.8145    0.8379   +0.0234     1419.3    1419.3       SAL
prune33+int8        0.8398    0.8555   +0.0156      513.3     513.3       SAL
prune33+int4        0.8340    0.8613   +0.0273      361.9     361.9       SAL
```

Seven for seven, on absolute accuracy and on retention, at no cost to the clean
model. `int4` and both pruning and both combined rows clear the 0.195pp noise
floor; `dense` and `int8` individually do not, but all seven agree in sign.

### What it means

**SAL requires full fine-tuning.** The mechanism is the model reorganizing
around silenced heads. LoRA freezes exactly the weights that would do the
reorganizing, so the perturbation lands and the adaptation cannot. Rank-16
adapters on `c_attn` cannot absorb 126 silenced heads. Under LoRA you get the
cost of SAL and none of the benefit: that is not a subtle effect, it is
-3.12pp of clean accuracy and four lost variants.

**Under full fine-tuning, the benefit extends past pruning to quantization.**
Which answers the question this release was built to ask, for the 39%.

### The Pareto result, as it looked on one seed

`SAL/int4` scores **0.8926 at 361.9MB**. The *uncompressed* standard model
scores 0.8848 at 1419.3MB.

Higher accuracy, one quarter the size, and the only point on the
accuracy-vs-size frontier.

**This is the claim the five-seed run corrected.** Across seeds `SAL/int4`
averages 0.9023 against the uncompressed standard model's 0.9005: a 0.18pp gap
inside a ±1pp spread. The deployment recommendation survives, but as *equal
accuracy at a quarter of the size* rather than higher accuracy. See the v0.5.0
section below.

### What was still open after run 4

- **Full fine-tuning is necessary, not automatically sufficient.** Run 1 was
  full fine-tuning too and showed no quantization effect, but its INT4 cost the
  baseline nothing, so there was no headroom. The pattern across all four runs is
  that SAL recovers quantization damage in proportion to how much damage there
  is.
- **Scale.** Run 3 was LoRA-only, so at 2.7B the two explanations are still
  confounded. Phi-2 under full fine-tuning separates them; it needs roughly 44GB
  for weights, gradients and optimizer state.
- ~~**Single seed everywhere.**~~ **Closed in v0.5.0**: five seeds on the full
  eval split, below.

Reproduce: `scripts/modal_v040_test.py` (run 1) and
`scripts/modal_robustness_scale.py` (runs 2-4, via `SAL_TIERS`). Raw numbers in
`scripts/robustness_scale_results.json`.

For the 24% on magnitude pruning: `sal.compare()` already covers you today.
For the 21% on distillation: see v0.7.0.
For the 15% not compressing yet: the docs are getting a real getting-started
path, because "should I compress at all?" is a legitimate answer.

### v0.5.0: `CompressionPipeline`, and five seeds instead of one · 2026-08-12

The v0.4.0 evidence pointed at one specific recipe: **fully fine-tune with SAL,
then compress.** Getting there by hand means wiring `SALConfig` → `HeadMasker` →
your training loop → head selection → a quantization backend → `RobustnessTest`,
and getting the training method wrong silently costs 3 points of accuracy. This
release makes that path the default, and then runs it five times to find out
how much of the v0.4.0 result was the seed.

Shipped:

- ✅ **`slice_heads()`**: the missing piece. Everything before v0.5.0 *masked*
  heads, so the model behaved as if smaller while staying exactly as large.
  Slicing removes them from the weights: a model that actually shrinks, runs
  without hooks, and does not need sal-torch installed.
- ✅ **`quantize()` / `quantize_info()`**: one call over bitsandbytes and
  `torch.ao`, with the output head never quantized and GPT-2's `Conv1D`
  converted first (miss that and nothing gets quantized, silently).
- ✅ **`CompressionPipeline`**: scan → sal_train → compress → validate →
  export, measured at every stage. **Refuses LoRA/QLoRA** with an explanation,
  warns under 100M parameters, and `export()` reloads what it wrote rather than
  assuming the round trip held.
- ✅ End-to-end validation on GPT-2 Medium: the pipeline runs, and the export
  reloads at exactly the accuracy that was measured.
- ✅ **Five-seed validation on the full eval split**: the outstanding item from
  v0.4.0, closed. See "Five seeds" below.

**The validation run, honestly.** GPT-2 Medium / SST-2 on one T4, both arms
through the identical pipeline (`scripts/modal_v050_test.py`):

```
                       original      trained    sliced      int4     final size
SAL                      0.5020       0.8965    0.8496    0.8398    347MB (4.1x)
standard (no SAL)        0.5020       0.8926    0.8770    0.8633    347MB (4.1x)
```

The pipeline does what it claims: 1419MB → 347MB, every stage measured, and the
exported artifact reloads at 0.8398, the number it was given, to four decimals.

**SAL lost this one.** Dense accuracy was a tie (0.8965 vs 0.8926, two eval
examples apart), so the 2.3-point gap opened under compression: the reverse of
the v0.4.0 result on the same model and task.

The difference we could name was **head selection**. `compress()` removed the
lowest-magnitude heads at the time; the v0.4.0 battery removed *random* ones,
and random removal is exactly what SAL trains against. So the hypothesis was
that magnitude ranking is a worse guide on a SAL-trained model specifically:
one deliberately made resilient to losing any given head. That turned out to be
half right, and the default has since changed to `random`.

**Measured** (`scripts/modal_selection_experiment.py`, 2 arms × 3 strategies, the
same 120 heads removed in every cell, masked then INT4 so only *which* heads
varies):

```
arm           dense    magnitude       random    fi_guided
----------------------------------------------------------
standard     0.8926       0.8594       0.8867       0.7520
SAL          0.8965       0.8398       0.8906       0.7617

retention vs each arm's own dense model
standard    100.00%       96.28%       99.34%       84.25%
SAL         100.00%       93.68%       99.35%       84.97%
```

Three things fall out of it:

1. **The default was the problem.** `magnitude` is the worst viable strategy for
   *both* arms: it costs the standard model 2.7 points and the SAL model 5.7.
   `random` is better for everyone, and that finding has nothing to do with SAL.
   The v0.5.0 regression was substantially an artifact of the default.
2. **On this seed, SAL still did not win.** Under `random` the two arms were
   0.0039 apart: two eval examples, exactly the noise floor. Fixing the
   selection removed the regression; it did not, on one seed, restore the win.
   The five-seed run below is what actually answered that.
3. **`fi_guided` is bad here, on both arms.** ~84% retention against random's
   ~99%. Concentrating removal in the layers a fragility scan calls cheap does
   far more damage than spreading it evenly, at least at a 33% budget on a
   model where only two layers classify as non-CRITICAL, forcing most of the
   budget into CRITICAL layers anyway (spill of 64–80 of 120 heads).

**Also fixed by this run:** `sal_train` was not clipping gradients while
`SALTrainer` clips by default. Silencing a third of the heads makes gradients
spikier, and the unclipped run scored 0.7676 against the clipped run's 0.8965:
a 13-point artifact that would have been reported as "SAL does not work".

### Five seeds: the item this project has owed since v0.4.0

Every SAL-vs-standard number above is one seed. That has been the standing
caveat since v0.4.0, and it is not a small one: two GPT-2 baselines on identical
data differ by about a point, one conclusion here was already overturned by a
missing gradient clip, and the pipeline run above reversed v0.4.0 outright on
the same model and task. So the v0.4.0 protocol was run five times.

GPT-2 Medium / SST-2, **full fine-tuning**, seeds 42/123/456/789/1337, scored on
the **complete 872-example validation split** rather than a 512 subset. Each
seed trains the same checkpoint twice and runs both arms through the same
battery, with both arms losing the same heads
(`scripts/modal_multiseed_validation.py`, one T4 per seed):

```
variant        standard            SAL                 delta    ahead  consistent
----------------------------------------------------------------------------------
dense          0.9005 +- 0.0104    0.9062 +- 0.0080   +0.0057    4/5      yes
int8           0.8888 +- 0.0102    0.8961 +- 0.0033   +0.0073    4/5      yes
int4           0.9002 +- 0.0111    0.9023 +- 0.0094   +0.0021    3/5      NO
prune33        0.8571 +- 0.0240    0.8817 +- 0.0121   +0.0245    5/5      yes
prune50        0.8087 +- 0.0455    0.8294 +- 0.0368   +0.0206    4/5      yes
prune33+int8   0.8284 +- 0.0090    0.8472 +- 0.0229   +0.0188    4/5      yes
prune33+int4   0.8567 +- 0.0208    0.8725 +- 0.0132   +0.0158    5/5      yes
```

"Consistent" is a sign test: SAL ahead on 4 or more of the 5 seeds. It asks
whether the *direction* holds, which is precisely what a single seed cannot say.

**What replicates.** SAL wins 5 of the 6 compressed variants, at no cost to
clean accuracy (+0.57pp: it is not buying resilience with accuracy). The effect
is largest and most reliable where SAL was designed to work: **head pruning**,
+2.45pp at 33% on *every* seed and +2.06pp at 50%. Both combined recipes hold.
That is the core v0.4.0 claim, confirmed.

**What does not.** *INT4 on its own does not replicate.* Three seeds of five and
+0.21pp: inside the run-to-run spread, i.e. a coin flip. The v0.4.0 headline
that SAL won *all seven* variants including INT4 was one seed. Across five,
quantization-only gains are small, and INT4 is the weakest row in the table.
Where SAL helps at INT4 is alongside pruning (`prune33+int4`, +1.58pp on 5/5),
which is the pruning effect carrying the row.

**And the Pareto claim softens.** `SAL/int4` averages 0.9023 at 361.9MB against
the uncompressed standard model's 0.9005 at 1419.3MB. A 0.18pp gap inside a ±1pp
spread is not "higher accuracy at a quarter of the size": it is **equal
accuracy at a quarter of the size**. Still the deployment recommendation. Not a
free accuracy gain, and the README has been corrected to say so.

**One observation, not a claim.** The SAL arm has the smaller standard deviation
on 6 of the 7 variants, most sharply on `prune33` (0.0121 vs 0.0240). Five seeds
is far too few to call that a property, but compression outcomes were more
*predictable* here, not merely better on average. Worth a proper test later.

Two protocol notes, both recorded in `scripts/multiseed_results.json`. INT8 here
is `torch.ao` dynamic quantization on CPU where v0.4.0 used bitsandbytes
LLM.int8() on CUDA, so those rows are a different measurement rather than a
replication; INT4 is bitsandbytes NF4 in both. And the eval-time head choice is
seeded independently of the training seed, so SAL is never scored on the exact
heads it trained against.

**What is still open after this.** The five seeds cover one model on one task.
DistilBERT and Phi-2 are still single-seed, the LoRA result is single-seed, and
nothing above 355M has been fully fine-tuned at all. Multi-seed is now the bar
for new claims, not something to retrofit again later.

---

### v0.5.1: SAL for self-supervised models · 2026-09-17

`SALTrainer` was wired to cross-entropy, which meant SAL only applied to models
with a task head. It now takes a `train_step=` callback, so the objective lives
wherever the caller wants it and SAL keeps only the prune schedule. Shipped with
the metrics that replace accuracy for encoders (linear probe, kNN, CKA,
latency), `ijepa`/`dinov2` architecture support, and `slice_heads()` working on
ViT-family encoders.

**The falsification test was run.** I-JEPA ViT-H/14 on ImageNet-100, SAL-trained
vs a control trained identically minus head masking, three seeds. The direction
is not noise: **SAL wins 35 of 36 paired comparisons** at 33% and 50% pruning.
The size is small: +0.4 to +1.9pp, so the honest reading is a reliable but
modest effect, not a large one.

What else the runs showed:

- **70% pruning is outside SAL's range.** SAL ≈ control within ±1.6pp, both
  when trained at 30% masking and at 70%.
- **DINOv2 ViT-L/14** (one seed): 13/18 wins, larger where the pruned model
  survives (+3.0pp probe, +6.9pp kNN at 33% sliced), and both arms collapse at
  50%. Consistent with "SAL recovers damage in proportion to how much there is",
  still a post-hoc reading.
- **Slicing is real but modest.** 50% of I-JEPA's heads: 631M → 526M, 1.10× GPU
  and 1.20× CPU. Attention is a third of a ViT block; heads alone cannot reach 2×.

Two things the scoping got wrong, recorded so they are not rediscovered:
Meta never released an I-JEPA ViT-B/16 (H/14 and g/16 are the catalogue), and a
"predict your own clean representation" objective has a loss of exactly zero for
any arm that is not being perturbed.

---

### v0.6.0 / v0.6.1: two methods, two regimes, and the control arm that won · 2026-11

Run on LUMI-G (AMD MI250X / ROCm 6.2) under a 5,000 GPU-hour EuroHPC
allocation. The campaign that was meant to confirm SAL at scale instead
reorganised the product around what the measurements said. Full trail in
`results/lumi_v060/`.

**The setting that settles things.** ViT-B/16 on **ImageNet-1k**
(`evanarlian/imagenet_1k_resized_256`, the open mirror of the gated set:
canonical 1000 classes, 256px shortest side), **three seeds, the full 50 000-image
validation split**. Every earlier ImageNet-100 figure is superseded where the
cells overlap.

**DropHead (resampling the mask every step) beat SAL as a head-training
method.** It entered as SAL's control arm, to test whether progressive
accumulation was doing anything. It was, and the sign was negative:

| at 50% of heads + INT4, vs the *same* baseline | |
|---|---|
| SAL, on sets it did not train for | +14.6pp |
| **DropHead, on any set** | **+57.2pp** |
| DropHead over SAL | **+42.7pp** |

- **Pruning 33% of DropHead's heads costs +0.14pp against its own dense row**
  (77.69% vs 77.54%, 76.12 vs 76.09 at INT4), **but that row is not the
  control**. Against the dense checkpoint trained for the same five epochs with
  nothing pruned (80.44%) the cell reads **−2.75pp**, because DropHead's
  training costs **2.90pp** on its own. Earlier revisions called this "free",
  which compared an arm to itself; that wording is withdrawn. At 50% it costs
  5.0pp against its own dense row. On a fixed magnitude-chosen set DropHead is
  **+63.5pp** over a standard fine-tune, and **+54.7pp** on SAL's own set: a
  set it has no more seen than any other.
- **DropHead is also stable**: seed-to-seed sd of 0.02-0.92pp across six
  measured rows, against SAL's 0.50-17.55pp. One SAL row reads
  60.15 / 51.83 / 26.46% on three seeds of the same configuration.

**SAL keeps a narrower, real claim: one head set, fixed at training time.** On
its own trained-for set SAL reads **76.51%**, against **34.52%** on sets it
never saw, and against **20.33%** for the baseline checkpoint on the identical
set. So the adaptation is genuine (+56pp) and entirely set-specific (+0.05pp of
it is the set being intrinsically easier). The honest cost is **−3.93pp** against
the matched baseline, at a 16.5% smaller model, not the drop its dense row
suggests. The ratio must be fixed too: at 33%, a subset of its own set, it falls
to 72.76%.

**SAL is not a pre-conditioner.** At a fixed head set, neither SAL's nor
DropHead's weights beat the pretrained ones after a recovery fine-tune:
**+0.05pp** and **+0.07pp**. What survives is a head-*selection* signal worth
+0.60pp, and nothing at 33%.

**The probe routes compression. The fragility score does not.** Tested across six
architectures (DeiT-small, BERT-base, ViT-B/16, DINOv2-large, I-JEPA ViT-H/14,
phi-2), FI read off a pretrained checkpoint fails to predict the pruning regime
at both ends: BERT-base has a higher FI than ViT-B/16 and loses 5pp where
ViT-B/16 loses 62; DINOv2-large has an FI 25× lower than DeiT-small and collapses
to chance on the same task and protocol. Parameter count does not order it
either. What does is **how far an ordinary fine-tune falls when you prune it**,
which `CompressionPipeline.probe()` measures directly in two evaluation sweeps
and no training:

| probe drop at 50% of heads | route | what it means |
|---|---|---|
| **> 30pp** | `sal_aligned` | head training pays for itself. The route string names the *regime*, not a method. |
| **10-30pp** | `drophead` | head training pays for itself less. |
| **< 10pp** | `skip_heads` | head training buys nothing measurable: **the one row the evidence contradicts**, see exp34 below. |

**The method is not chosen by the route; it is chosen by whether you can
fine-tune after pruning.** If you can, magnitude selection + a 2-epoch recovery
is the strongest option measured and the training-time method is close to
irrelevant (+0.05pp for SAL's weights, +0.07pp for DropHead's, at a fixed head
set). If you cannot, DropHead is the general method and SAL the specialist.
The earlier form of this table carried "SAL, if you control the deployed head
set" in the top row, which v0.7.0 step 3 withdraws three sections below; the
contradiction is resolved here in favour of the withdrawal.

**FI stays in the product for diagnosis and certification, not as a router**,
and not as a head selector either: fragility-weighted selection loses to uniform
random on 0/10 seeds at both mask ratios (−5.02pp and −4.77pp).

**FFN pruning is where the compression actually is.** Measured against a matched
control that saw the same five epochs with nothing pruned, at comparable size
removed: **25% of FFN neurons costs 0.63pp** where **50% of heads costs 3.17pp**
, heads are roughly five times more expensive per unit of size. At an identical
32.7% of parameters removed, all-FFN beats head+FFN by 1.55pp.

**On speedup, the honest numbers.** The **highest measured speedup is 1.74×**, at
49.1% of parameters removed (50% heads + 50% FFN) and a cost of 6.82pp, **at
batch 32**. **At batch 1 every configuration is 1.00×**: 8.09-8.37 ms against
8.16 ms dense, because a ViT-B/16 at batch 1 is kernel-launch bound. The 2×
target carried by earlier versions of this roadmap **is not reachable by
magnitude pruning on this model and has been withdrawn.** Any latency figure
here is a batch-32 figure.

**What did not work, recorded so it is not rediscovered.** The first attempt to
scale the campaign to I-JEPA ViT-H/14 (631M) on ImageNet-1k failed as an
experiment: two epochs of continued self-supervised pretraining collapsed
**every** arm including the unmasked control (linear probe 46.07% pretrained
→ 15.32% baseline, 3.20% DropHead, 2.69% SAL, three-seed means), with the
training loss falling the whole way. **196.6 GPU-hours, no method comparison
obtained.** The cause turned out to be neither the scale nor the
hyperparameters but the objective itself: the step computed its target from the
same live weights it was training, so an encoder drifting toward a low-variance
output drags both sides of the loss down together. On that objective **loss
progress is decoupled from representation quality**, which is why nothing being
watched looked wrong. The lesson is now a standing rule: **gate on the control
arm, not on completion**: see "Training harness" under v0.7.0.

**What the corrected run then measured.** With a **frozen target encoder** (LR
5e-6, 10% warmup, cosine decay) the control arm holds across two full
ImageNet-1k epochs on **3/3 seeds**, and the comparison the collapsed run could
not make goes through. On a 631M self-supervised encoder, **DropHead beats SAL
on every cell and every seed**: **+29.02pp** over the control at 50% head
pruning against SAL's +7.89pp, **+11.88pp** at 33% where SAL reads −0.22pp and
changes sign with the seed, and **+0.67pp on SAL's own trained-for head
set**, the one cell where SAL was still expected to win. SAL also gives up
**12.35pp** of dense accuracy (3/3 seeds) and its best cell lands 5.11pp below
the control's dense row. As on ViT-B/16, **pruning 33% of heads is free for
DropHead** (−0.04pp) and 50% costs 1.14pp. 223.6 GPU-hours; 420.2 for the 1B
campaign as a whole. This is why step 3 of v0.7.0 no longer carries an exception
for SAL.

---

### v0.7.0: diagnose, route, compress, recover · 2026-11-21

v0.6.x established that there is no single best method, and that the choice is
measurable before any training happens. v0.7.0 makes that the shape of the
product: one pipeline that measures a model, picks the method, compresses, and
repairs.

**The pipeline, in order:**

1. **Diagnose**: `FIScanner` for structural fragility, reported and
   certifiable. A diagnostic, not a decision.
2. **Route**: `CompressionPipeline.probe()` returns `sal_aligned` /
   `drophead` / `skip_heads` from measured accuracy loss. Already shipped in
   v0.6.1; v0.7.0 adds routing for the FFN ratio, which currently has no
   equivalent.
3. **Compress**: **the choice is set by whether a post-pruning fine-tune is
   available, not by the route.** If it is, prune by magnitude and recover;
   head-training methods are worth +0.05pp (SAL) and +0.07pp (DropHead) as
   starting points for that fine-tune, i.e. nothing, and on BERT-base across
   four GLUE tasks magnitude + 2 epochs beat DropHead on 8/8 cells (exp34). If
   it is not, **DropHead, with no exception among head-training methods**: the
   "SAL when the deployed head set is fixed at training time" carve-out is
   **withdrawn**, since exp28b measured exactly that cell on a 631M
   self-supervised encoder and DropHead matched or beat SAL on 3/3 seeds while
   leaving the head set free until deployment. SAL stays in the package,
   documented and supported, scoped to "no recovery possible and the deployed
   set is fixed before training". FFN neuron pruning carries the bulk of the
   size reduction.
4. **Recover**: a short fine-tune after pruning, which is worth more than any
   training-time masking when the deployment architecture is known. **Two
   epochs**, not five: exp29 measured the curve and it peaks at 2, with 5 below
   2 on 3/3 seeds in FP and INT4, and 10 epochs below 1. Two epochs is 39% of
   the cost of the old default and 0.31pp better. The pipeline should also
   **probe after each recovery epoch and keep the best checkpoint**, since the
   last one is measurably worse than the best.

**Also in v0.7.0:**

- **`recover()` as a pipeline stage: item 1. IMPLEMENTED**, see the
  `[Unreleased]` entry in `CHANGELOG.md`; what follows is the specification it
  was built to, kept because it carries the measured reason for every default.
  Before it, `CompressionPipeline` had no recovery stage, so every accuracy
  this project published for post-hoc pruning included a step the product did
  not perform. Default 2 epochs,
  mask-preserving by default, and matched-control reporting that separates
  `fine_tuning_gain_pp` from `pruning_cost_pp` and emits the second only when
  the epoch counts match. Specified in `SPEC_V070_RECOVERY.md`.

  **`recover()` must take its data from the target domain, and must check
  that the repair is larger than the domain shift it introduces.** This is
  not a refinement, it is a condition under which the stage is worth
  running at all. On OPT-1.3B, 32M tokens of C4 make the *unpruned* model
  worse on raw-WikiText-2 by **0.6398 perplexity** (pretrained 14.6240,
  dense control 15.3260 / 15.3536 / 15.1120 over three seeds). The
  recovery is a domain shift that costs, not a gain that offsets, which is
  why a cost taken against the pretrained checkpoint instead of the
  matched control is inflated on every arm: for unstructured-50 it reads
  1.6338 instead of 0.9939, **65% too high**. Source: the OPT-1.3B
  per-cell result files in the public data archive, DOI [10.5281/zenodo.24391200](https://doi.org/10.5281/zenodo.24391200), under
  `data/pro/results/exp36_rec_*/exp36_opt_sparse.json`, with the
  write-up at `data/pro/results/EXP36_OPT_SPARSE.md`.

  **And at 6.7B the stage stops paying on the cheapest arm.** The
  figures were withheld from this page until the archive had a DOI;
  it has one, so they are here. WikiText-2 perplexity, OPT-6.7B,
  three seeds, `wanda_unstructured_50`:

  | | WikiText-2 ppl |
  |---|---|
  | dense, no training | 10.8601 |
  | dense control, after 32M C4 tokens | 11.9907 / 12.0425 / 11.7714, mean 11.9349 |
  | the corpus's own cost | **+1.0748** |
  | one-shot | 11.8898 / 12.2210 / 12.0657, mean 12.0588 |
  | one-shot damage against dense | **+1.1987** |
  | recovered | 12.2012 / 12.2703 / 12.2829, mean 12.2514 |
  | recovered minus its own one-shot | **+0.1926**, worse on 3 of 3 seeds |

  The domain cost of the recovery corpus and the damage it is
  repairing are the same size, so the recovered arm ends **worse than
  its own one-shot model**. Nothing is wrong with the recovery; it is
  being asked to repair less than it breaks. Sources:
  `data/pro/results/w5_opt67_{ctrl,wu50}_s{42,123,456}/exp36_opt_sparse.json`
  in the same archive.

  At 1.3B the stage still pays, because the damage it repairs is several
  times that 0.64: the 2:4 and FFN arms lose about 3.2 perplexity
  one-shot. What the figure bounds is the arms at the *other* end. An arm
  whose one-shot damage is itself near 0.64 is asking the recovery to
  repair about as much as the recovery breaks, and 50% unstructured
  pruning is exactly such an arm at this scale (+0.9939 against the
  matched control after recovery). The margin is a property of the scale
  and the arm, not a constant, so it has to be reported per cell rather
  than assumed.

  So the API should make the corpus an explicit, required decision rather
  than a default, report the control's own movement on the evaluation set
  beside the arm's, and say plainly that a recovery whose matched control
  degrades is measuring a domain shift. A two-line guard covers the case:
  if the dense control moves against the evaluation metric by as much as
  the arm's one-shot damage, the honest output is the one-shot model.

  **`recover()` must clip the gradient norm, and must not ramp the
  learning rate on a heavily damaged one-shot model.** The shipped stage
  is not free to inherit the research harness's optimizer settings here:
  that harness runs an unclipped AdamW under a one-cycle schedule whose
  learning rate climbs through the first tenth of the run, and **a
  recovery under it diverged on the most damaged arm, on every seed**.
  Two seeds came back inside the token budget and one did not, which is
  the worst shape a failure can have: the stage returns a model, the
  loss curve ends lower than it started, and nothing in the output says
  the run went through a blow-up it never fully left. So:

  - **clip the gradient norm** (a configurable `max_grad_norm`, on by
    default), because the damaged model's first steps are where the
    large gradients are;
  - **warm up rather than ramp**: the learning rate must not still be
    climbing while the model is at its most damaged;
  - **log the gradient norm per step and keep it with the result**, with
    the loss curve and not merely its endpoints. The diagnosis above had
    to be reconstructed from job logs because the result files carried
    `loss_first` and `loss_last`, and the first and last of a curve that
    rises in the middle and comes most of the way back look unremarkable.
    A stage that cannot show its own instability is not reporting.

  `recover()` has no published comparison to preserve, so it is free to
  do all three; the research harness is not, since changing the optimizer
  there would silently make already-measured arms incomparable, and it
  has therefore gained the logging only. The measured evidence is in the public data archive, DOI [10.5281/zenodo.24391200](https://doi.org/10.5281/zenodo.24391200):
  the per-cell result files under `data/pro/results/w5_opt67_*/` and
  the recovery-stability table generated from them, in
  `tables/CANONICAL_TABLES.md`. The arm is `ffn_random_50` at 6.7B,
  whose cost against the matched control spans **+9.33 to +201.62
  perplexity** over three seeds. That is reported as a range with
  **no central value**, because neither a mean nor a median over a
  diverged seed is a measurement; the stability column gives each
  cell's largest rise above its own running minimum, and the step it
  peaked at.

- **Selection defaults differ by component, and both are measured.**
  `recover()` and the compression stage ahead of it should default to
  **random selection for attention heads** and **magnitude for FFN
  neurons**. These are not the same answer and the project has stopped
  assuming they would be. On heads, random beats magnitude by **1.17pp**
  at 50% with no overlap between the two seed ranges. On FFN neurons at
  25%, magnitude costs **-0.869pp** against the matched 2-epoch control
  (range -0.988 to -0.664 over **7 seeds**) where random costs
  **-1.397pp** (range -1.668 to -1.212 over 7 seeds): the ranges are
  disjoint, so the 0.528pp is a result and not seed noise. Note the
  inversion that makes this worth stating: random is **1.91pp better
  one-shot** and 0.528pp worse after recovery, so a one-shot benchmark
  picks the wrong FFN default. Magnitude's one-shot figure is identical
  across seeds because the selection is deterministic; only the recovery
  differs. Sources, in the public data archive, DOI [10.5281/zenodo.24391200](https://doi.org/10.5281/zenodo.24391200):
  `data/pro/results/w3_ffn25_magnitude_s*/exp35_mlp_matched.json` and
  `data/pro/results/w3_ffn25_random_s*/exp35_mlp_matched.json`, with
  the generated table in `tables/CANONICAL_TABLES.md`.
- **`mask_mode="drophead"` on `HeadMasker`: item 2. SHIPPED.** DropHead was
  recommended throughout this document and was **not callable from the
  package**: `HeadMasker` accumulates and holds, which is SAL, and the
  per-step resampled variant existed only in
  `scripts/run_sal_qat_prototype.py`. It is now a supported mode, verified
  against that prototype's own `ResampleMasker` at identical seeds and
  identical masks, step for step, over three seeds and three quotas.
  `"accumulate"` stays the default for backward compatibility and
  `SALConfig.auto()` does not choose between them, because they are different
  methods with different scopes.
- **A multi-probe layer classifier, item 3.** exp42 measured
  `classify_layers_by_rank` over six independent probe draws on an unchanged
  ViT-B/16: `k=1` and `k=5` return the same set on 6 of 6 draws and `k=3`,
  the current default, shares **one layer of three** between draws. What is
  stable is the top-5 *block*; the ordering inside it is not, so `k=3` cuts
  through a block that has no reproducible internal order.
  **The default is not changed to 5**: `k=5` is stable on this model, and
  which `k` is stable is a property of the model's delta distribution, not of
  the API. The fix is to stop asking for one draw. Add a variant that takes
  several probe draws and returns layers partitioned into **stable /
  unstable / undecided** rather than a single ranked list, so the caller sees
  the reproducibility instead of inferring it. Same for `classify_layers`,
  whose shipped `critical_thr = 0.25` leaves exactly one layer of twelve
  undecided on this model (layer 3, CRITICAL on 4 of 6 draws): the best
  threshold in the swept range, and still not a stable partition.
  Source: `results/lumi_v060/EXP42_FI_THRESHOLDS.md`.
- **Say what a CRITICAL label is for, item 4.** `classify_layers`'
  documentation must state that the label is **descriptive, not pruning
  advice**: it says a layer's removal moves FI, not that the layer should be
  kept or dropped. exp17 tested FI as a compression router across six
  architectures and it fails at both ends (`PHASE2H.md`), and FI-weighted
  head *selection* loses to uniform random on 0/10 seeds (`PHASE2E.md`).
  A user who reads CRITICAL as "do not prune this" is reading a routing
  claim the project has measured and rejected. Docs change only; the
  classification itself is unaffected.
- **An FFN-ratio router**, so step 2 covers the component that carries most of
  the compression rather than only the heads.
- **Make DropHead's masking cheaper than a forward hook.** Measured on
  BERT-base (exp34's smoke, MI250X, seq 128, batch 32): a plain fine-tune runs
  at **453 samples/s** and the same fine-tune with DropHead's per-step
  resampled masking runs at **284 samples/s**, the hooks cost **~37% of
  training throughput**. DropHead is the default method, so that overhead is
  paid on every recommended run. Two things to do, in order: **measure the
  same overhead on a ViT**, where the attention block is a smaller share of
  the step and the cost should differ; then **try applying the mask inside the
  attention computation as a vectorised op** rather than through a pre-hook on
  the output projection, and keep whichever is faster at identical masks. The
  hook is what makes the mechanism architecture-agnostic, so a faster path has
  to be shown equivalent before it replaces it, not instead of it.
- **The training harness safeguard**: the control gate, promoted from
  experiment script to library. Specced below.
- **A corrected self-supervised recipe**, **done, validated** (exp28b): a
  frozen target encoder, LR 5e-6, 10% warmup, cosine decay. The control arm holds
  across two full ImageNet-1k epochs on 3/3 seeds, against the ~32pp collapse of
  the uncorrected recipe. What remains for v0.7.0 is exposing it as a supported
  path rather than an experiment file.
- **Topology-guided distillation**: distillation throws away the teacher's
  structure and hopes the student rediscovers it. If we know which of the
  teacher's heads are structurally critical and which are redundant, we can tell
  the student what to preserve.
- **Mixture-of-Experts support** (`ExpertMasker`), and additional plasticity axes
  beyond the three shipped today.

#### Training harness: the control gate

A long training run can destroy a model while every signal you are watching looks
healthy. exp28 spent **196.6 GPU-hours** on three arms whose unmasked control arm
lost 27–33pp of representation quality: the losses fell the whole way, the
90-second smoke jobs passed, and a 1:22:53 gate job passed. The failure was only
visible by measuring the *control* checkpoint's features against where it
started.

exp28b added that measurement as an ad-hoc block in
`experiments/exp28b_jepa_corrected.py` and it ran clean on 3/3 seeds. v0.7.0
promotes it to a supported safeguard in the library. **Specification only; not
implemented yet.**

**What it does.** Before training, measure the starting checkpoint on a cheap
task-appropriate metric and keep it as the reference. After each epoch, measure
the control arm again. If it has regressed by more than a threshold against that
reference, abort loudly, and let the sibling arms of the same experiment abort
with it, since they are measuring against a control that no longer means
anything.

**The five properties that made it work, each of which is a requirement:**

1. **The reference is measured, not declared.** A hardcoded "48.6%" is wrong the
   moment the probe size, the dataset or the model changes. exp28b measures the
   untrained checkpoint in the same job, with the same probe, on the same data.
2. **It gates the control arm, not the perturbed ones.** A masked arm is
   *supposed* to score lower; only the control's own regression is unambiguous
   evidence that the recipe is broken.
3. **The verdict is a file, and siblings poll it.** The control arm writes a
   pass/fail sentinel atomically; every arm re-reads it on a fixed step interval
   and raises on fail. This is what lets one job's finding stop the other
   arms: they are separate SLURM jobs with no shared memory. Optionally it
   `scancel`s the named siblings outright.
4. **Compare within a measurement job, never across.** exp28b's probe reads
   41.04–48.60% on the *same untrained checkpoint* in three different jobs
   (7.56pp). A gate that compared a fresh epoch-1 probe against a reference
   measured in some earlier job would fire at random. The reference and the check
   must share the job, the probe size and the data shuffle.
5. **The threshold is generous.** exp28b used 5pp, and the real failure was
   27–33pp. The gate is there to catch catastrophe cheaply, not to adjudicate
   small differences; a tight threshold turns it into a source of false aborts.

**Shape of the API** (indicative, not settled):

```python
from sal.harness import ControlGate

gate = ControlGate(
    reference=lambda m: linear_probe(m, probe_train, probe_val),
    threshold_pp=5.0,
    sentinel="runs/exp/control_gate.json",
    role="control",          # or "sibling" — siblings only read
    poll_every_steps=200,
    siblings=["23567665", "23567667"],   # optional: scancel on abort
)
gate.establish(model)        # measures and stores the reference
...
gate.check(model, epoch=1)   # control arm: measure, write sentinel, raise on fail
gate.poll()                  # every arm, inside the step loop: raise if failed
```

**Cost and benefit.** One probe per epoch per run: ~10 GPU-hours against the
196.6 exp28 spent, i.e. about 5%. It belongs next to the existing "fail loudly on
a non-finite loss" rule, one level up: a diverged loss is caught in seconds, a
quietly collapsing control arm currently is not caught at all.

#### The v0.7.0 release gate: run, and five of six bands reproduced

**No v0.7.0 tag until the shipped pipeline reproduces the published figures.**
Every accuracy on this page and in the README was produced by
`scripts/run_sal_qat_prototype.py`, not by `CompressionPipeline`. That is
acceptable for a research trail and not acceptable for a product claim, and it
is how the missing recovery stage went unnoticed through two releases.

**How it was run.** Six bands, three cells scored twice each: once against the
archived recipe (paper mode, **two-sided**, because a reproduction landing
outside the cell has not reproduced it) and once against the shipped defaults
(default mode, one-sided). Every band was written into
`experiments/v070_gate_bands.py` **before** any job was submitted, with its
own control, its own tolerance and the source it came from, and no band was
widened afterwards. The scorer refuses a band whose recorded commit is not an
ancestor of what is published, and refuses to score at all while any result
cell does not declare whether it is an arm, a gate sentinel or a micro run.

| band | measured | verdict |
|---|---|---|
| G1-paper / G1-default | 78.814%, seeds 78.718 / 78.672 / 79.052, cost -2.740pp | **PASS** |
| G2-paper / G2-default | 77.611%, seeds 77.510 / 77.616 / 77.708, cost -3.943pp | **PASS** |
| G3-default | mean 21.867 perplexity | **PASS** |
| G3-paper | mean 21.996, seeds 21.498 / 21.896 / 22.596 | **FAIL**, two of three per-seed windows |

8.83 billed GPU-h over eleven jobs, three seeds per cell, the full
50 000-image validation split for vision and 32M C4 tokens for the decoder.

**What the gate caught in the shipped code**, none of which any unit test
could see and all of which was documented as correct:

- `recover()` defaulted the classifier learning rate to **10x** the backbone
  where every published vision figure was measured at **20x**
  (`make_optimizer` runs `LR_HEAD` 1e-3 against `LR_BACKBONE` 5e-5). Fixed,
  with a test that recomputes the ratio from those two constants rather than
  asserting a literal.
- `recover()` shuffled its loader once rather than every epoch.
- The gate's own vision data view omitted the archived recipe's **random
  horizontal flip**, p=0.5 per image. The signature was unmistakable once
  looked for: training loss 0.049 and 0.039 *below* the archive on 6 of 6 runs
  with a spread of 0.0006, and accuracy 0.15 to 0.26pp below it. Lower
  training loss with lower validation accuracy is what removing an
  augmentation does. With the flip restored in `make_step`'s own order, the
  loss deltas are ±0.0015 and change sign with the seed.
- The scorer could not tell a 4-minute gate sentinel from a 2-hour arm: same
  keys, same `last_stage`, same strategy, same file name. Scored as a fourth
  seed it reported G1's mean as 72.2255 instead of 78.6007. Every result now
  carries an explicit `role` written by the runner, and the scorer refuses
  rather than guessing.

**Why G3-paper failed, and why the tag proceeded anyway.** The decoder cell
reproduces on its mean (21.996 against an archived 22.013) and on its matched
pruning cost (+6.73 against +6.75); what misses is two of three per-seed
windows, one low and one high. Those windows had been widened by a tolerance
of 0.10 perplexity that was **declared, not measured**, no decoder cell in
the campaign had ever been re-run at a fixed seed, where the vision bands
could use an observed floor of 0.040-0.170pp over four control pairs. So the
original script was re-run unchanged at the failing seed. Its one-shot
perplexity reproduced the archive's to every stored digit, proving it removed
the same 384 heads, and its recovered perplexity read 21.574 against the
archive's 21.883: a same-seed floor of **0.3093**, three times what had been
declared. The pipeline's own value for that seed, 21.498, sits **0.076** from
the original script's and **0.385** from the archive's. Because 0.385 exceeds
0.3093, the rule pre-registered before any of this landed records the band as
**FAILED** rather than explained by measured noise, and the band was not
widened. The tag is an explicit owner decision recorded in a separate sealed
file that the release step checks, so the failure stays in the record and
cannot be read as a pass.

The lesson is now a cardinal rule: **a reproduction band for a decoder cell
must be built from a measured same-seed floor of at least two pairs, and a
declared tolerance is not a band.** An unmeasured tolerance decides verdicts
while looking like rigour.

### v0.8.0: the package can do what the papers say it does

**The scope is one sentence.** Every item is something this project measured
and published that the shipped package could not do, could not do correctly,
or described wrongly. Edge-deployment export was the nominal theme and is
deferred: a release whose own headline figures are unreachable from its API
is not ready to be exported anywhere.

The gap that framed it: **the two largest findings this project publishes are
feed-forward rows, and the package had no FFN neuron pruning at all.**
`compress()` reached attention heads and quantization only, so the cells
behind "FFN neurons are the cheaper structure" and "Wanda beats magnitude on
FFN neurons" came from research drivers and nobody could reproduce them from
the package.

#### FFN neuron selection, by the criterion that wins

`sal.prune_ffn_neurons()`, and `compress(ffn=0.25, ffn_criterion="wanda")`.
Loss cost against the matched dense control at 25% of FFN neurons, three
seeds each:

| model | Wanda | magnitude | difference |
|---|---|---|---|
| 1.5B decoder | +0.2126 nats | +0.9097 nats | 0.6971 |
| 7B decoder | +0.1763 nats | +0.6426 nats | 0.4663 |
| a second 7B decoder | +0.1275 nats | +0.4116 nats | 0.2841 |

Wanda is cheaper on all three and the margin **narrows** with scale rather
than widening, which should be read with care: the three models were
recovered at three different learning rates by the measured 1/width rule
below, so part of the narrowing could be the rate.

On a ViT the ordering between magnitude and **random** runs the other way and
inverts under recovery: magnitude costs 0.869pp against random's 1.397pp
after two epochs (7 seeds, disjoint ranges), while random is 1.91pp **better**
one-shot. A one-shot benchmark picks the wrong FFN default, which is why
`criterion="random"` ships as the control arm that measurement needs. One
criterion does not cover both structures: for attention heads random beats
magnitude by 1.174pp at 50%, and for FFN neurons magnitude beats random.

**It zeroes and does not slice, and it refuses to say otherwise.** Every
record carries `removed=False`, `size_change_mb=0.0` and a speedup of "none
by construction". Zeroing the contraction's input column removes that
neuron's contribution exactly, because the contraction's output is
`sum_j W[:, j] * h_j`, but the tensors keep their shapes and a dense kernel
does the same arithmetic. `params_zeroed_notional` is what physically
removing those neurons **would** take out and is named notional for the whole
of its life. **Size and speed gains need physical slicing, which is part of
the commercial extension and not of this package.** What is here is the
quality measurement, and the quality measurement is what the published
figures are.

#### The recovery learning rate has no default

It was `5e-5`, the archived **vision** backbone rate, for every model at every
scale. On a 7B decoder that rate, with the shipped `max_grad_norm=1.0` and
the shipped `warmup_cosine` schedule, drove a recovery whose evaluation loss
went from **2.19 to 6.79 nats** mid-run and only partly came back; the same
recipe at 1e-5 trained normally. It was also silent in a way the other knobs
are not: a caller who passed no `lr` inherited a rate five times the measured
one while `max_grad_norm`, `schedule` and `warmup_ratio` all inherited
correctly, so the run looked compliant in every record it wrote.

Pass `lr=`, or name a measured recipe. `recipe="decoder_1_over_width"` is
anchored at **1.0e-5 at hidden 1536**, the only width in that family a probe
validated, and scaled by `1536 / hidden`: the two rates it gives at larger
widths are the two that ran, 4.285714285714286e-06 at hidden 3584 and
3.75e-06 at hidden 4096. The record carries whether a probe validated the
rate **at this width**, which is `False` for the second of those, and the run
warns as well as records. `recipe="vision_archived"` is the flat 5.0e-5 with
the head at 20x.

**The two recipes do not meet**: at hidden 768 the rule gives 2.0e-5 and the
vision recipe gives 5.0e-5, so no single curve passes through both. That is
why the default was removed rather than retuned, and why which family a model
belongs to is a fact about the training recipe that the caller names and the
package does not guess. Omit both and the error names what each would have
given for **this** model.

#### The gradient-norm bound sits in the gap, not beside an edge of it

`1e10`, was `1e4`. Every norm observed on a run that **verifiably learned**
is at or below **7 993**; every one observed on a run that learned nothing is
at or above **6.93e14**. Eleven orders of magnitude with nothing in between,
so the bound has about 1.3e6 of margin below and 7e4 above instead of a
factor of twenty on one side and ten orders on the other.

The old value came from healthy maxima of 498.7 and 610.4 measured on a
**dense 1.5B decoder over fifteen steps**, which is not the
pruned-large-model case. Measured since: 3 496.7 at 1.5B with 50% of heads
masked, and 6 283 to 7 993 at 7B with 25 to 50% of FFN neurons masked while
recovering 4.2 to 9.2 nats. Two thirds of one such sweep were refused.

Three regions, because the evidence is three different things: past the bound
recovery **raises**, in the unobserved interval it **reports and continues**
with the count and the offending steps in the record, and a **non-finite**
norm is an unconditional stop at any bound. And
`CompressionPipeline.recover()` now forwards `grad_norm_bound`, which it
never did, so a user who meets the stop on the documented path has a
supported way past it.

#### Quantization: a backend everywhere, and `auto` stops picking the worst one

`backend="simulated"` is a group-wise symmetric weight-only round trip and is
available everywhere, so `method="int4"` has a backend outside CUDA plus
bitsandbytes for the first time: the documented INT4 example used to raise on
the very hardware every published INT4 figure was measured on.

`group_size=128` by default, the group GPTQ, AWQ and the llama.cpp Q4 family
use. Not a refinement: INT4 costs **+0.2247 nats at group 128** against
**+0.5539 per output channel**, the difference between a usable 4-bit model
and an unusable one. `group_size=None` is bit-identical to the published
per-channel column at `atol=0.0`, so the two rows differ in one parameter and
are a grouping comparison. It names itself a simulation, reports a size
change of zero, and says it is round-to-nearest with no calibration, so its
costs read as an upper bound on the damage a bit width does.

**`backend="auto"` no longer falls through to `torch.ao`.** Dynamic INT8 was
"always available with torch", so the documented call resolved to it on any
machine without bitsandbytes. On a 1.5B decoder it costs **+2.8469 nats and
+150.84 perplexity** against **+0.0045** for the grouped simulation on the
same model and split. It is still reachable by name, still shrinks the model,
and now logs that figure when it runs.

#### Honest labels, and the reports that carry them

A report says, per stage, whether parameters were **removed** or only
**zeroed**, and refuses a size or speed figure for a model nothing was taken
out of. `size_ratio` reading 1.0 for a masked model was not wrong; printing
"1.0x smaller" about it was. The notional count sits beside it and is never
called anything else.

#### The pipeline reaches what the package exports

`compress()` drives FFN neurons, attention heads, `prune_unstructured`,
`prune_2of4` and quantization, in that order: structure before weights,
weights before precision, so each stage's cost is measured on the model the
previous one produced. The two sparsity entry points were public API and were
not drivable through the pipeline at all, so a measurement of either was not
a measurement of the shipped pipeline. 2:4 keeps its own label, because its
speedup is **unmeasurable on this hardware, which is not the same as none**.

Calibration defaults to the evaluation split, which is what the published
Wanda rows calibrated on, and **the report says so**. No label is involved
and no gradient is taken, so it is not leakage in the supervised sense; a
reader is entitled to know.

#### The matched control comes from the pipeline

`CompressionPipeline.matched_control()`, and `recover(control_run=True)`.
Both halves of one cost now come from one code path. `recover()` used to
refuse an uncompressed model outright while `recover(control=...)` accepted a
control, so a user following the documented convention had to leave the
pipeline to produce half the comparison. An unmatched budget is still
refused.

#### Four silent failures that now raise or report

- **The checkpointing contract** is applied in full, and a gradient of
  exactly 0.0 across every trainable parameter after the first step raises.
  That is what 1220 steps across two pilots did quietly, reporting a loss
  curve that moved over a model that had not changed.
- **Eager attention is selected where SDPA is unsafe**, and the switch is
  **read back** before it is claimed. The combination returns finite logits
  with corrupted gradients, norms of 7.7e13 to `inf` against 15 to 140 under
  eager on the same batches, after which clipping scales every step by
  `1/inf = 0`. A forward-only check passes.
- **A seed that does not reach data sampling raises**, from indices alone. A
  measured campaign produced 55 bit-identical cells over ten seeds, and the
  spread it reported was a spread of nothing.
- **Sharded gradient clipping is refused** rather than done wrongly. Each
  rank clips by its own slice's norm, so the step is scaled unevenly by how
  the parameters happened to be divided, and nothing raises. No published
  figure is affected: every one is single-device.

#### And the smaller ones

`inference_benchmark()` reports per batch size, because a ViT-B/16 reached
1.74x from pruning at batch 32 and **1.00x at batch 1**, where it is
kernel-launch bound. `latency_detail()` carries the count, the spread and the
hardware, because a MIOpen first step measured 58.4 s against a 1.913 s
median. The evaluation and the calibration pass can be chunked without
changing what they compute, asserted at `atol=0.0`, and both default to off
so every published figure's path is unchanged. The default calibration path
runs under `no_grad`, which the grouped helper always did and it never did.

**The lint covers `experiments/`, `scripts/` and `examples/`.** 31 errors
were sitting there and all 31 are fixed, none configured. The reason this was
a release item: a red lint fails CI **before pytest**, so one lint error
hides every test result behind it. A red lint is a run that tested nothing.

## Planned

### v0.9.0: edge deployment exports

Deferred from v0.8.0, whose scope went to making the package able to produce
its own published figures. Nothing measured depends on these.

- **TensorRT export** (`sal.export.to_tensorrt()`), for NVIDIA Jetson
  (Orin NX, AGX Orin, Thor): a `.engine` file that runs natively on the
  Jetson's GPU.
- **OpenVINO export** (`sal.export.to_openvino()`), for Intel edge hardware
  (Movidius, Core Ultra NPU). Same principle: a deploy-ready artifact.
- **Batch optimization**: resolve the padding overhead identified in v0.4.0
  (batched inference slower than single-sample on short texts). Fixed shapes,
  dynamic batching and sequence bucketing. `inference_benchmark()` shipped in
  v0.8.0 is the instrument that would say whether the v0.4.0 finding still
  holds, and it should be run before any of this is designed.

### v0.8.1: the llama-family slicing fix, and the artifact CI builds

**Scope, fixed before the branch was cut.** A patch release carries the
defect fix and the items already declared for v0.8.1, nothing else.

**Correction, 2026-12-21: 0.8.1 also shipped `sal.kv_groups`; this paragraph
said otherwise.** It read: *"It is cut from the `v0.8.0` tag, not from `main`:
`main` carries a new public module (`sal/kv_groups.py`) and the docstring
change that references it, and new surface does not ship in a patch."*

**The cut was as described. A later merge widened it.** `release-0.8.1` was
cut from `v0.8.0`, and the first wheel built from it, at `8e26f87`, carried no
`sal/kv_groups.py`. Then `3479849`, "Merge branch 'main' into release-0.8.1",
brought `main` onto the branch with `021bd61`, the commit adding that module,
and the wheel was rebuilt from `22a8864` afterwards. With
`packages = ["sal"]`, the rebuild ships it.

**The lesson is about the merge, not the cut.** Merging `main` into a release
branch is the thing "cut from the tag, not from main" exists to prevent, and
nothing re-checked the branch's surface afterwards. The `release-*` CI
practice from v0.7.1 governs where a branch starts; it says nothing about what
is merged into it later, and that gap is what this release found.

The module stays released: a user may already import it, and this project does
not unship public surface to make an old note true. `sal.kv_groups` **measures
and plans** — the query-to-group mapping, whether a selection falls on whole
groups, and the nearest one that does — and removes nothing; group-aware
slicing is not in this package.

1. **`slice_heads()` on a llama-family model raised on its first forward.**
   The reason this release exists. Llama-style attention reshapes the
   attention output with an attribute holding the full attention width;
   retargeting rewrote the head count and left that attribute at the old
   width, so the sliced model died with `RuntimeError: shape '[1, 6, 32]' is
   invalid for input of size 96` (measured, Qwen2 module, 8 heads sliced to
   4). It hit the multi-head path too, so **every llama-family MHA decoder
   could not be sliced at all** in 0.8.0 — grouped-query models were refused
   for an unrelated reason, which is why two releases did not notice.
2. **`*.py` and `*.md text eol=lf`.** The item above, both halves.
3. **`CLAUDE.md` out of the sdist.** Measured on the published
   `sal_torch-0.8.0.tar.gz`: hatchling takes root files, and the published
   sdist carried this repository's agent-instruction file, which nothing in a
   published artifact reads.
4. **`publish.yml` builds without publishing.** `workflow_dispatch`, an
   uploaded `dist/*` artifact and the sha256 of each file in the log, with
   `twine upload` guarded to tag refs. This is the "change of practice" half
   of item 2: the acceptance now runs against **the wheel CI built**, fetched
   from the run, rather than a local rebuild whose digest cannot match.
   `SOURCE_DATE_EPOCH` is pinned so a dispatch build and the tag build can
   agree, and whether they do is **verified by dispatching twice and
   comparing the printed digests** before anything relies on it.
5. **The acceptance is pre-registered, as for v0.8.0**, and it physically
   slices: a llama-family MHA decoder through the public `slice_heads()`,
   checked against the masked model at the same head selection under the
   tolerance this package's own code applies -- `atol + rtol * |reference|`
   at the 1e-5 defaults `slice_heads()` already documents, not a number
   chosen for the occasion. The observed deviation and its margin against
   that tolerance are recorded, not only the verdict. A failure is a release
   blocker, not a new number.

   Why it needs a pretrained decoder and cannot be a unit test: the CPU
   suite's fixture is a 4x8x64 GPT-2-like model, and GPT-2 does not carry
   the attribute item 1 is about. That gap is the whole defect.

### Still open after v0.8.0

- **Head slicing at key/value-group granularity.** `slice_heads()` refuses a
  grouped-query model and the refusal is **right**: removing query heads
  without whole KV groups would corrupt the query-to-group mapping and return
  a model that runs and is wrong. Since GQA is the norm in modern decoders,
  the only mode available there is masking, which changes neither size nor
  speed, so a user who wants a genuinely smaller decoder has no path through
  the pipeline. v0.8.0 shipped the honest **label** for that, which was the
  part that misreported; the capability is larger than the label fix and
  should not have blocked it. Fix: slice whole KV groups.
- **A behavioural identity check as a shipped feature.** Measured on three
  models and the conclusion holds: a 64-anchor argmax rate is blind to the
  mildest tamper on 3 of 3 models while two continuous statistics separate 3
  of 3. But **the threshold does not transfer**: the mildest tamper clears
  the floor by 113x on the smallest model and 8.4x on the largest. What
  scales is "use a logit statistic", not the number, so a shipped check needs
  a per-model calibration step. That is a design question rather than a port.
- **`*.py text eol=lf` in `.gitattributes`**, a v0.8.1 item. Releases are
  published by CI on tag, so the distributed wheel is built on Linux, while a
  local build on Windows goes through `core.autocrlf`. With no rule for `*.py`
  the two artifacts therefore differ: for v0.8.0 the published wheel and a
  locally built one hold the **same 28 members** and 21 of them differ **only**
  in line endings, with `dist-info/RECORD` differing because it records those
  files' hashes. The code is the same either way, but the digests cannot be
  compared, and a release check whose strongest question is "is this the
  artifact that was tested" then cannot be answered.

  **Landed, and it is a partial fix: measured, not assumed.** With the rule in
  place a local build agrees with the CI build on **all 28 members, byte for
  byte**, with the same member order, sizes and compression. The digests still
  differ, by the zip header's `create_system` byte (3 = Unix on CI, 0 =
  Windows), so **byte-identity across operating systems is not reachable this
  way**. The remaining item is therefore not a line of configuration but a
  change of practice: **test the CI-built artifact itself**, by taking the
  wheel from the build that publishes it, rather than rebuilding the same
  source locally and comparing digests that cannot match.
- **The epoch-1 control gate as a shipped safeguard**, and the **FFN-ratio
  router**. Both specced below.

### sal-torch-pro: the commercial extension

**Already measured and shipping:**

- **FFN neuron pruning** (`sal_pro.mlp`): **validated on ImageNet-1k**, three
  seeds, full validation split (exp18, exp26; 97.2 GPU-hours). This is the
  component that carries the compression: 25% of neurons costs 0.63pp against
  3.17pp for 50% of heads at comparable size. **Speedups, with the two sources
  separated**: slicing alone at batch 32 is **1.15× / 1.19× / 1.36×** at
  25 / 33 / 50% of neurons (exp26, ImageNet-1k, MI250X eager). Adding
  `torch.compile --max-autotune` on top reaches 1.28× / 1.33× / 1.50×
  (exp16, ImageNet-100): **those are pruning × compiler, not pruning**, and
  an earlier revision of this roadmap quoted them as if the pruning had earned
  them. The dense model compiles to 1.12× on its own, which is the reference
  any pruning speedup has to be read against.
- **`torch.compile` and ONNX export** (`sal_pro.deploy`): **ONNX export
  validated** (exp22), compiled inference benchmarked (exp16). The compiled dense
  model is 1.12× at batch 32, which is the reference any pruning speedup has to
  be read against.
- **QAT**, compliance reports, and fleet monitoring.

**Planned:**

- **`edit_impact_bound()`**: given a proposed weight edit, bound how far it can
  move the model's behaviour before the edit is applied. Intended as the
  pre-flight check for compression and patching decisions.
- **`compare_weights()`**: a structural diff between two checkpoints, reporting
  what changed where rather than a scalar distance. The natural companion to
  `DriftMonitor`, which measures the same thing over a training run.
- **`DeployPipeline`**: scan → route → compress → recover → optimize → export →
  benchmark. The customer provides a model ID and a target device; the pipeline
  produces a `.onnx`, `.engine`, or `.xml` file with a benchmark report.
- **`FleetMonitor`**: track which compressed model version is deployed on which
  device, with structural verification of the compressed artifact.
- **Pro-only features**, license-gated: `DeployPipeline`,
  `FleetMonitor`, multi-target export, batch optimization.

Scope note: `edit_impact_bound()` and `compare_weights()` are named here as
deliverables; **their precise semantics are deliberately left unfixed** until a
real use case asks for them. Both are shaped by what the caller needs to decide
 (what counts as "behaviour", which bound is useful, what granularity a diff
should report), and specifying that in the abstract tends to produce an API that
fits nobody. They move from planned to specified when a concrete request arrives.

### v1.0.0: Stable and production-ready

- **API frozen** with semantic-versioning guarantees.
- **Published benchmarks** across model families, compression methods, and
  deployment targets (PyTorch, ONNX Runtime, TensorRT, OpenVINO), with
  reproduction scripts, no claim in the README without a script behind it.
- **Compliance reporting** for regulated deployments: a signed, auditable record
  of what was compressed, by how much, what the structural impact was, and
  which deployment artifact was produced.
- Broad architecture coverage validated on real models, not just detected.

---

## How to contribute

This is a commercial package under BSL 1.1: free for research and evaluation,
licensed for commercial production. Development happens in the open.

- **Request a feature or report a bug** →
  [GitHub Issues](https://github.com/zeekmartin/sal-torch/issues)
- **Tell us your architecture doesn't work** → open an issue with the model ID.
  Architecture support is demand-driven; the registry grows from these reports.
- **Tell us how you compress** → the v0.4.0 scope above came directly from a
  community poll. Roadmap priorities follow what people actually run.
- **Benchmark disagreements welcome.** If SAL underperforms on your workload, an
  issue with a reproduction is the most useful thing you can send us.

The full evidence trail is published above: the two runs where SAL lost, the
LoRA configuration we now advise against, and the v0.4.0 INT4 claim the
five-seed run failed to reproduce. Results land here first, favourable or not,
and corrections stay next to what they correct.

Built by [Cognitive Engineering](https://cognitive-engineering.dev) in Switzerland.
