# Changelog

## [Unreleased]

### Known limitation: slicing verification at reduced precision

**A correct slice can be refused when the model is loaded in bfloat16 or
float16, and the refusal used to blame the architecture.** `slice_heads()`
compares the sliced model against the equivalent masked model when you pass
`verify_input`, and refuses beyond `atol + rtol * max|reference|`. At reduced
precision, rounding accumulated across a deep decoder can exceed that
threshold on its own.

Measured on a 7B grouped-query decoder, 28 layers, on one MI250X GCD: the
same slice of the same model read **exactly 0.0** against its masked
reference in float64 and **0.0** in float32, and **0.85 against a 2.09e-04
threshold** in bfloat16, with the head bookkeeping verified correct by both
full-precision arms and by a wrong-group control that refused at 41418x
threshold or more. The threshold itself is unchanged and no verification
logic changed in this entry.

**What changed is the message.** When the reference computed in bfloat16 or
float16, the refusal now names that precision, says that rounding alone can
produce it on a slice that is correct, and tells the caller to verify the
same slice with the model loaded in float32, to compare in float64
themselves, or to slice without passing `verify_input` — and points at the
head bookkeeping only as the case where it **also** fails in float32. The
full-precision message is unchanged.

**What is NOT decided**: what verification should do for a reduced-precision
load. Widening the threshold by dtype would weaken the check exactly where
a real fault is hardest to see, and the project has no measured floor for
bfloat16 slicing deviation to widen it against (cardinal rule 13). Choosing
that behaviour, against its own registered measurement, is a next-release
item. Until then, **verify a bfloat16 or float16 model by loading it in
float32**; a refusal in that precision does not mean the slice is wrong, and
a pass there does not bound the deviation a bfloat16 deployment will see.

## [0.8.1]: tagged 2026-12-16

A patch release with one defect behind it and the rest of the v0.8.1 items
that were already declared.

> **Correction, 2026-12-21: 0.8.1 also shipped `sal.kv_groups`; earlier notes
> said otherwise.** This section, and the v0.8.1 section of `ROADMAP.md`, said
> the release was cut from the `v0.8.0` tag rather than from `main`, so that a
> patch would ship no new public surface.
>
> **The cut was as described; a later merge widened it.** `release-0.8.1` was
> cut from `v0.8.0` — its merge base with that tag is the tag's own commit —
> and the first wheel built from the branch, at `8e26f87`, genuinely carried
> no `sal/kv_groups.py`. Then `3479849`, "Merge branch 'main' into
> release-0.8.1", brought `main` onto the release branch, and with it
> `021bd61`, the commit that adds that module. The wheel was rebuilt
> afterwards from `22a8864`. Since `pyproject.toml` declares
> `packages = ["sal"]`, the rebuild ships the module, and the `v0.8.1` tag,
> `release-0.8.1` and `main` now share one tree.
>
> So no statement here was wrong when it was written, and the release still
> ends up carrying surface the statement rules out. **What failed is that
> merging `main` into a release branch is exactly the thing "cut from the tag,
> not from main" exists to prevent, and nothing checked the branch again
> afterwards.** The `release-*` CI practice is about where a branch starts; it
> says nothing about what is merged into it later.
>
> `sal.kv_groups` is therefore **released public surface as of 0.8.1**, not of
> some later version. It stays: this project does not quietly unship
> something a user may already be importing.
>
> **What the module is, and where the boundary sits.** `sal.kv_groups`
> *measures and plans*: `head_counts`, `kv_group_map`, `KVGroupMap.plan` and
> `nearest_aligned` report which key/value head serves which query head,
> whether a proposed selection falls on whole groups, and the nearest
> selection that does. It removes nothing. Group-aware *slicing* is not in
> this package and is not planned for it. `slice_heads()` still refuses
> grouped-query attention, and that refusal is correct.
>
> No figure, threshold or measurement in this file changes, and the sentence
> this note supersedes is quoted above so the correction can be audited.

That is the house practice `.github/workflows/ci.yml` records from v0.7.1, and
it runs on `release-*` for exactly this.

- **New public module: `sal.kv_groups`** — the query-to-KV-group mapping, for
  grouped-query architectures. `head_counts(model_or_config)` reads the query
  and key/value head counts; `kv_group_map(model_or_config)` returns a
  `KVGroupMap` whose `plan(keep_q_heads)` reports whether a selection falls on
  whole KV groups and `nearest_aligned(keep_q_heads)` reports the nearest
  selection that does. **It measures and plans; it removes nothing.**
  Group-aware slicing is not in this package. `slice_heads()` continues to
  refuse grouped-query models, and its error now points here for the planning
  half.

  Listed late: this module shipped in 0.8.1 and was described in this file as
  deliberately absent from it. See the correction note above.

- **An internal operations document was in this repository and in the
  published 0.8.0 sdist.** `SAL_LICENSE_OPERATIONS.md`, 447 lines titled
  "Internal Operations Guide", carried the licence tiers with prices
  including the Enterprise figure this project's public `docs/licensing.md`
  deliberately states as "Contact us", the Ed25519 private-key custody
  procedure, the licence id convention, the delivery and renewal procedures,
  and the licence registry's path on a private machine. **No key material was
  ever in it or anywhere in a published artifact**: no key file, no `.lic`,
  and the signing tool is not in this repository.

  It is **removed** from the repository, and `/SAL_LICENSE_OPERATIONS.md` is
  excluded from the sdist beside `/CLAUDE.md` so that a restore under the same
  name cannot republish it. Measured on the published
  `sal_torch-0.8.0.tar.gz`, downloaded from PyPI and listed: both that file
  and `CLAUDE.md` were in it. Git history is **not** rewritten, so the
  document remains in this repository's history, as the v3 ablation notes do.

  **The boundary test now scans every tracked file, the root included**, for
  private paths and non-public sibling names, and refuses any document whose
  own opening heading marks it internal. The check that existed read the
  `repr` of one record returned by one function, which cannot see a file at
  all: the files at the repository root were the ones nothing was looking at.
  Its needles are assembled from fragments so the scanner's own source is not
  its first hit, because a detector that exempts itself exempts the file most
  likely to be edited by whoever adds a pattern to it.

  **On its first run the scan found one more file**, which an ad-hoc search of
  the same tree had reported clean: `experiments/run_sparse_equivalence.py`
  carried a POSIX home-directory prefix, in the redaction that strips exactly
  that from recorded output. It is assembled from fragments now, for the same
  reason as the detector's own needles, and the redaction is unchanged. The
  ad-hoc search had missed it because the shell it ran in rewrites arguments
  that look like POSIX paths before a native binary sees them, so two of its
  six patterns were never searched for. That is the argument for a test that
  executes over bytes rather than a scan somebody runs by hand: the test ran
  the same check and found the file in its first minute.

- **Slicing verification refused a correctly sliced float32 model.** The
  relative term of the verification threshold was `1e-5` at every precision,
  and for float32 that is about a factor of three too tight. Measured on LUMI
  (job 24517283), SmolLM2-1.7B, 8 of 32 query heads removed from every one of
  24 layers, three input batches:
  - at **float64 the sliced model and the masked reference agree EXACTLY**:
    max abs deviation **0.0**, bit-identical, on 3/3 batches. Slicing and
    masking are the same arithmetic in a different order, so this is what
    correct bookkeeping looks like;
  - at **float32** the worst deviation is **7.4887e-04 at a reference scale of
    23.053**, i.e. **3.2e-5 relative** (the other two batches read 7.0095e-05
    and 8.821e-05).

  The shipped threshold for that model was `1e-5 + 1e-5*23.053 = 2.4053e-04`,
  **below the deviation a correct slicer produces**, so `CompressionPipeline`
  raised `SlicingError` on a sound model. It passes `verify_input`
  unconditionally and has no way to turn it off, so the whole
  prune-and-slice path was blocked for float32 decoders of this size.

  **Only float32 was measured. bfloat16 and float16 were not, and may still
  raise exactly as float32 did**: their mantissas are shorter, so the
  accumulation drift is larger, and nothing was measured to bound it.

  `rtol` now defaults to the **measured** figure for the model's precision:
  `1e-5` at float64, unchanged and still strict, and `1e-4` otherwise, a
  margin of about **3** on the measured worst case. A bookkeeping fault moves
  outputs by O(0.1) relative, three orders of magnitude further out, and a
  test asserts that ten times the measured deviation still raises. An
  explicit `rtol` is honoured, including a tighter one.

  The deviation grows with the depth and the width of the reductions, which
  this does not model; a depth- and width-aware form is a 0.9.0 item.
- **`slice_heads()` could not slice a llama-family model at all.** The fix.
  Llama-style attention reshapes the attention output using an attribute that
  records the full attention width, and the retargeting step rewrote the head
  count without rewriting it, so the sliced model raised on its first forward:
  `RuntimeError: shape '[1, 6, 32]' is invalid for input of size 96`, measured
  on a Qwen2 module of 8 heads sliced to 4. This hit multi-head attention too,
  so every llama-family MHA decoder was affected, not only grouped-query ones,
  which were refused for a different reason and so hid it. Whether an attribute
  means the attention width is now **measured** against `old_n * head_dim`
  rather than read off its name, and a test asserts an attribute that happens
  to carry another value is left alone.
- **Line endings: `*.py` and `*.md` keep LF.** Declared as a v0.8.1 item in
  `ROADMAP.md`. A Windows checkout smudged to CRLF and then differed from
  what CI builds for the same code: 21 of the v0.8.0 wheel's 28 members, in
  line endings only. With the rules in place every member is byte-identical.
  It does not make the archives identical and is not claimed to: the zip
  header's `create_system` byte records the building OS.
- **`CLAUDE.md` is no longer in the sdist.** It is the agent-instruction file
  for this repository and nothing in a published artifact reads it. Measured
  on the published `sal_torch-0.8.0.tar.gz`: it was in there.
- **`publish.yml` can build without publishing.** `workflow_dispatch` plus an
  uploaded `dist/*` artifact, with `twine upload` guarded to tag refs, so the
  release acceptance can run against the wheel CI builds instead of a local
  rebuild. This is the remaining half of the line-ending item, which
  `ROADMAP.md` describes as a change of practice rather than a line of
  configuration.
- **`scripts/verify_published_wheel.py` no longer accuses the wheel of a
  breach its own probe caused.**

## [0.8.0]: released 2026-12-01

**The theme is one sentence: the package can now do what the papers say it
does.** Every item below is something this project measured and published
that the shipped package could not do, could not do correctly, or described
wrongly. The nominal v0.8.0 theme was edge-deployment export; that is
deferred, because a release whose own headline figures are unreachable from
its API is not ready to be exported anywhere.

The gap that framed the scope: **the two largest findings this project
publishes are feed-forward rows, and the package had no FFN neuron pruning at
all.** `CompressionPipeline.compress()` reached attention heads and
quantization only, so the cells behind "FFN neurons are the cheaper structure"
and "Wanda beats magnitude on FFN neurons" were produced by research drivers
and could not be reproduced from the package by anyone.

### Migrating from v0.7.1: two things will change under you

**1. `recover()` has no default learning rate. Pass one.**

```python
# v0.7.1 and earlier: this ran at lr=5e-5, whatever the model was
pipe.recover(train, domain="...", epochs=2)

# v0.8.0: say which rate, or name the recipe it comes from
pipe.recover(train, domain="...", epochs=2, lr=1e-5)
pipe.recover(train, domain="...", epochs=2, recipe="vision_archived")
pipe.recover(train, domain="...", tokens=2_000_000,
             recipe="decoder_1_over_width")
```

`recipe="vision_archived"` **is the old default**: a flat 5.0e-5 on the
backbone with the head at 20x, which is the archived ViT recipe and the
value every call used to inherit. If you want your v0.7.1 behaviour back
unchanged, that is the one line to add.

`recipe="decoder_1_over_width"` computes the rate from the model's own
hidden size instead, anchored at **1.0e-5 at hidden 1536** and scaled by
`1536 / hidden`. The record then carries the rate, the rule, the width and
**whether a probe ever validated the rule at that width**, which is `False`
above hidden 3584.

Omit both and you get an error that names what each recipe would have given
**for your model**, so the value can be read off the message rather than
looked up.

**2. `quantize(backend="auto")` no longer makes the model smaller.**

```python
# v0.7.1: without bitsandbytes this fell through to torch.ao dynamic INT8,
#         which shrinks the model and costs +2.8469 nats on a decoder
small = quantize(model, method="int8")

# v0.8.0: `auto` is bitsandbytes, else a SIMULATED round trip that rounds
#         the weights in place. Same shapes, same bytes, +0.0045 nats.
small = quantize(model, method="int8")

# the backend that really shrinks it, by name, with the cost in its log line
small = quantize(model, method="int8", backend="torch_ao")
```

Check `model._sal_quantization["simulated"]` and `["size_change_mb"]` rather
than inferring a saving from the call. If your code asserts that
`quantize()` reduces `model_size_mb`, that assertion now needs
`backend="torch_ao"` or `backend="bitsandbytes"`.

Nothing else in the public API changes shape. `measure_latency()` still
returns one float; `latency_detail()` is the same measurement with its count
and spread beside it.

### Breaking

- **`recover()` and `recover_model()` have no default learning rate.** It was
  `5e-5`, the archived **vision** backbone rate, applied to every model at
  every scale. On a 7B decoder that rate, with the shipped
  `max_grad_norm=1.0` and the shipped `warmup_cosine` schedule, drove a
  recovery whose evaluation loss went from **2.19 to 6.79 nats** mid-run and
  only partly came back; the same recipe at 1e-5 trained normally. It was also
  silent in a way the other knobs are not: a caller who passed no `lr`
  inherited a rate five times the measured one while `max_grad_norm`,
  `schedule` and `warmup_ratio` all inherited correctly, so the run looked
  compliant in every record it wrote.

  Pass `lr=` explicitly, or name a measured recipe:

  - `recipe="decoder_1_over_width"` computes it from the model's own hidden
    size, anchored at **1.0e-5 at hidden 1536**, the only width in that family
    a probe validated, and scaled by `1536 / hidden`. The two rates it
    produces at larger widths are the two that ran:
    **4.285714285714286e-06** at hidden 3584 and **3.75e-06** at hidden 4096.
    The record carries `lr_probed_at_this_width`, which is `False` for the
    second of those, because it was DECLARED from the rule and never probed,
    and the run warns as well as records.
  - `recipe="vision_archived"` is the flat **5.0e-5** with the head at 20x,
    the recipe every published vision recovery figure was measured under.

  **The two do not meet**: at hidden 768 the decoder rule gives 2.0e-5 and the
  vision recipe gives 5.0e-5, so no single curve passes through both. That is
  why the default was removed rather than retuned. Omit both and the error
  names what each would have given **for this model**, so the value can be
  read off the message. A default that is wrong at one scale and silent at
  every scale is worse than no default.

- **`GRADIENT_NORM_BOUND` is `1e10`, was `1e4`.** The bound now sits in the
  gap between the two measured populations rather than beside one edge of it:
  every gradient norm observed on a run that **verifiably learned** (an
  evaluation loss after training lower than before, by a pre-registered
  margin) is at or below **7 993**, and every one observed on a run that
  learned nothing is at or above **6.93e14**. Eleven orders of magnitude, with
  nothing in between.

  The old value came from healthy maxima of 498.7 and 610.4 measured on a
  **dense 1.5B decoder over fifteen steps**, which is not the
  pruned-large-model case. Measured since: a 1.5B decoder at 50% of heads
  masked peaks at **3 496.7**, a factor of 2.9 below the old bound, and a 7B
  decoder at 25 to 50% of FFN neurons masked peaks at **6 283 to 7 993** while
  recovering 4.2 to 9.2 nats. Two thirds of one such sweep were refused.

  Three regions now, and they are different because the evidence is
  different: past the bound recovery **raises**; between 7 993 and the bound
  nothing has been observed in either direction, so recovery **reports and
  continues** and the record carries the count and the offending steps; a
  **non-finite** norm is an unconditional stop at any bound. Replacing one
  premature stop with another would not have helped the user whose large
  pruned model recovers fine.

- **`quantize(backend="auto")` no longer falls through to `torch.ao`.**
  Dynamic INT8 was "always available with torch", so the documented call
  resolved to it on any machine without bitsandbytes, which is most of them.
  Measured on a 1.5B decoder it costs **+2.8469 nats and +150.84 perplexity**
  against **+0.0045** for the new simulated group-128 INT8 on the same model
  and the same split: a default several hundred times worse than its sibling
  on the model class this package is positioned for. `backend="torch_ao"`
  still runs, still shrinks the model, and now logs that figure when it does.

- **A report no longer says "1.0x smaller" about a model nothing was removed
  from.** `size_ratio` reading 1.0 for a masked model was not wrong; printing
  it as a compression was. `CompressionReport.summary` now takes its size
  sentence from `size_claim`, which refuses one when every stage masked.

### Added

- **FFN neuron selection: `sal.prune_ffn_neurons`**, with
  `select_ffn_neurons`, `mask_ffn_neurons`, `ffn_blocks` and `ffn_report`, and
  `compress(ffn=0.25, ffn_criterion="wanda")` on the pipeline.

  `criterion="wanda"` is the default and the reason is measured. Loss cost
  against the matched dense control at 25% of FFN neurons, three seeds each:

  | model | Wanda | magnitude | difference |
  |---|---|---|---|
  | 1.5B decoder | +0.2126 nats | +0.9097 nats | 0.6971 |
  | 7B decoder | +0.1763 nats | +0.6426 nats | 0.4663 |
  | a second 7B decoder | +0.1275 nats | +0.4116 nats | 0.2841 |

  Wanda is cheaper on all three, and the margin **narrows** with scale rather
  than widening. Read that trend with care: the three models were recovered at
  three different learning rates by the 1/width rule above, so part of the
  narrowing could be the rate.

  On a ViT the ordering between magnitude and **random** runs the other way
  and inverts under recovery: magnitude costs 0.869pp where random costs
  1.397pp after two epochs (7 seeds, disjoint ranges), but random is 1.91pp
  **better** one-shot, so a one-shot benchmark picks the wrong default.
  `criterion="random"` ships as the control arm that measurement needs.
  Nothing here claims one criterion covers both structures: for attention
  heads random beats magnitude by 1.174pp at 50%, and for FFN neurons
  magnitude beats random.

  **This path zeroes and does not slice, and it refuses to say otherwise.**
  Every record carries `removed=False`, `size_change_mb=0.0` and a speedup of
  "none by construction". A neuron is an output unit of the expansion and an
  input column of the contraction, and zeroing the contraction's column
  removes that neuron's contribution exactly, because the contraction's output
  is `sum_j W[:, j] * h_j`; the tensors keep their shapes and a dense kernel
  does the same arithmetic. `params_zeroed_notional` is what physically
  removing those neurons **would** take out, counted over the contraction and
  every expansion feeding it, and it is named notional for the whole of its
  life. **Size and speed gains need physical slicing, which is part of the
  commercial extension and not of this package.** What is here is the quality
  measurement, which is what the published figures are.

  Block discovery is **shape-based**, not name-templated: one or more Linear
  layers that widen the hidden size and exactly one that narrows it back. A
  gated block with two expansions feeding one contraction is one block, and
  both expansions are reported, because slicing means slicing all three
  tensors together.

- **A simulated group-wise quantization backend, `backend="simulated"`**, so
  `method="int4"` has a backend outside CUDA plus bitsandbytes for the first
  time. Until now `available_backends("int4")` returned an empty list wherever
  NF4 was unavailable, `torch.ao` had no int4 path, and the documented example
  `quantize(model, method="int4")` raised **on the hardware every INT4 figure
  this project publishes was measured on**.

  `group_size=128` by default, the group GPTQ, AWQ and the llama.cpp Q4 family
  use. It is not a refinement: INT4 costs **+0.2247 nats at group 128**
  against **+0.5539 per output channel** on a 1.5B decoder, which is the
  difference between a usable 4-bit model and an unusable one.
  `group_size=None` is one group per row and is **bit-identical** to the
  per-channel round-trip the earlier published column used, asserted at
  `atol=0.0` rather than by inspection, so the two rows differ in one
  parameter and are a grouping comparison.

  It names itself a simulation in its own record: the weights are rounded onto
  the grid and dequantized straight back, so it measures the cost of the
  rounding, buys **no bytes and no speed**, and says so. It is also
  round-to-nearest with **no calibration**, so read these costs as an upper
  bound on the damage a bit width does rather than as the best available at
  that width. `fake_quantize_weight_grouped()` and `group_report()` are public;
  the report counts the scales the format would store, which is the real cost
  of grouping.

  **Its INT4 cost is lower than this project's published INT4 column, and
  the two are not comparable.** The column was produced by a helper whose
  eligibility test skips only modules named `classifier`, so on a decoder it
  quantized `lm_head` as well, and on a model with tied embeddings that
  rounds the embedding too. `sal.quantize`'s `DEFAULT_SKIP` protects the
  output projection, which is standard practice and the thing that would
  otherwise dominate the loss, so **v0.8.0 rounds strictly fewer weights and
  pays strictly less for it**.

  Measured on Qwen2.5-1.5B, three seeds, against the matched dense control
  that received the same recovery, in the v0.8.0 acceptance test:

  | what was rounded | INT4 group-128 cost |
  |---|---|
  | the shipped default, output projection protected | **+0.1463 nats** (sd 0.0101) |
  | the published column's set, `lm_head` included | **+0.2247 nats** (sd 0.0027) |

  The second figure reproduces the published **+0.2247** exactly, which is
  what identifies the difference as the skip list and nothing else. **The
  shipped default is kept**: protecting the output projection is the right
  default and the cheaper one. What follows is that **a v0.8.0 INT4 number
  must not be compared against this project's pre-v0.8.0 INT4 column**, in
  either direction, because the two measure different sets of weights. Pass
  `skip=("classifier",)` to reproduce the old column deliberately.

- **`CompressionPipeline.matched_control()`**, and `recover(control_run=True)`.
  The pipeline can now train the matched dense control that every pruning cost
  in this project is measured against, **through the same `recover_model` the
  arm goes through**, so both halves of one cost come from one code path.
  `recover()` used to refuse an uncompressed model outright while
  `recover(control=...)` accepted a control, which meant a user following the
  documented convention had to leave the pipeline to produce half the
  comparison. The refusal now names the way through. An unmatched budget is
  still refused: `CONTROL_CONVENTION` compares at the same budget and the same
  seed, or it says the cost is not isolated.

- **`compress()` reaches `prune_unstructured` and `prune_2of4`**, through
  `unstructured=`, `two_of_four=`, `sparsity_method=` and `sparsity_scope=`.
  Both were public API, exported from `sal` and listed in `__all__`, and
  neither was drivable through the pipeline, so a measurement of either was
  not a measurement of the shipped pipeline. The 2:4 stage keeps its own
  label: its speedup is **unmeasurable on this hardware, which is not the same
  as none**, and that is not folded into the general "no speedup".

  `compress()` runs in one order: **FFN neurons, attention heads, unstructured
  or 2:4, then quantization.** Structure before weights and weights before
  precision, so each stage's cost is measured on the model the previous one
  produced. Calibration data defaults to the first few batches of the
  evaluation split, which is what the published Wanda rows calibrated on, and
  **the report says that it came from the evaluation split**. No label is
  involved and no gradient is taken, so it is not leakage in the supervised
  sense; a reader is entitled to know.

- **Masked against removed, per stage.** `Stage` carries `removed`,
  `params_zeroed_notional` and a `label` written by the stage that did the
  work. `CompressionReport` gains `removed_anything`, `masked_only`,
  `notional_params`, `size_claim`, `speed_claim` and `compression`, which
  holds each compression step's own record. The table has a column saying
  whether a row's parameters were removed or zeroed, which is the thing a
  reader of a `1.00x` ratio previously had to guess.

- **`CompressionPipeline.inference_benchmark(batch_sizes=...)`**, reported per
  batch size, because the pictures are entirely different. At batch 32 a
  ViT-B/16 reached 1.74x from pruning; **at batch 1 every arm read 1.00x**
  (8.09 to 8.37 ms against 8.16 dense), because the model there is
  kernel-launch bound. On a 1.5B decoder the same split shows up the other way
  round: GPU batch 1 is flat across every FFN shape while batch 32 falls by a
  third. Any latency claim from this project states its batch size, and a
  benchmark that reports one number cannot.

- **`sal.evaluation.latency_detail()`**, the same measurement as
  `measure_latency` with the count, the spread and the hardware. A MIOpen
  first step measured **58.4 s against a 1.913 s median**, a factor of thirty,
  so whether the warmup was discarded and how many observations the median
  rests on decide whether the number means anything. `measure_latency` still
  returns the median as one float, so no caller breaks. `device_name()`
  returns `None` when nothing answers, which reads as absent rather than as a
  guess.

- **The checkpointing contract, applied in full, and its silent failure
  caught.** `recover(grad_checkpointing=True)` applies **both** halves,
  non-reentrant checkpointing and `enable_input_require_grads()`, because they
  fail differently; a frozen-base model whose checkpointing was enabled
  without the second half is refused with the measurement. And whatever the
  caller enabled, the **first optimizer step** is checked: a gradient of
  exactly 0.0 across every trainable parameter raises. That is what **1220
  steps across two pilots** did quietly, reporting a loss curve that moved
  over a model that had not changed.

- **Eager attention is selected where SDPA is unsafe**, through
  `attention_policy="select_or_refuse"` (the default). On a ROCm accelerator
  under autocast with a non-eager implementation, recovery asks the model to
  switch, **re-reads the config, and refuses if the switch did not take** --
  that knob has moved more than once, so a setter that returns is not evidence
  that anything changed. The combination is measured to return **finite logits
  with corrupted gradients**: pre-clip norms of 7.7e13, 3.6e18 and `inf`
  inside forty steps against 15 to 140 under eager on the same batches, after
  which clipping scales every step by `1/inf = 0`. Because only the backward
  is affected, a forward-only check passes. "The config does not say" is
  treated as not-eager, because `from_pretrained` picks SDPA by default where
  it is available. `attention_policy="off"` proceeds and records that the
  caller said so.

- **A seed that does not reach data sampling is an error.**
  `check_seed_reaches_sampling()` compares this seed's visitation order
  against the next seed's and raises if they are byte-identical. **Indices
  only, never data**: on ImageNet-1k at batch 64 one epoch of batches is 770
  GB, and the point of the check is that it costs nothing. A measured campaign
  produced **55 bit-identical cells over ten seeds**, and the spread it
  reported was a spread of nothing. `shuffle=False` is recorded as a choice
  rather than as a defect, because that is how a published run that walked its
  data in order is reproduced.

- **`grad_norm_bound` is forwarded from `CompressionPipeline.recover()`.** The
  escape hatch existed on `recovery.recover_model()` and the documented path
  neither accepted nor forwarded it, so a user who met the stop through the
  pipeline had no supported way past it.

- **Chunking, where it changes nothing it computes.** `_evaluate(eval_chunk=)`
  bounds the rows per forward, weighting the per-piece loss by the tokens each
  piece scored; `prune_model(calib_chunk=)` and both pruning entry points
  bound the rows per calibration forward, which every pruner's running sum is
  indifferent to. Both are **opt-in and default to off**, so the default path
  is bit-for-bit what every published figure was measured with, and both are
  asserted equal at `atol=0.0` rather than approximately. An evaluation batch
  whose logits alone would dominate the device is now **named**: at batch 4,
  sequence 2048 and a 152 064-token vocabulary one fp32 copy of the logits is
  **4.64 GiB** and cross-entropy needs more than one.

- **Recovery refuses to clip a sharded model with the single-device helper.**
  Each rank holds only a slice of every gradient, so
  `torch.nn.utils.clip_grad_norm_` returns that slice's norm and each rank then
  scales its own slice by its own factor: the step is not clipped, it is scaled
  unevenly by how the parameters happened to be divided, and nothing raises. A
  model that exposes its own `clip_grad_norm_` is clipped through it, which
  reduces across devices first; otherwise the refusal says why and what to
  pass. **No published figure is affected**, because every one of them is
  single-device.

### Fixed

- **The default calibration path ran with gradients enabled.**
  `sparsity.prune_model` routed on `group_size`: the grouped helper carried
  `@torch.no_grad()` and the fall-through loop did not, and that loop is the
  default of both `prune_unstructured` and `prune_2of4`. So the calibration
  forward built the autograd graph and retained every activation of a pass
  whose result is thrown away. One decorator, and the test executes the path
  rather than reading it.

- **The lint covers `experiments/`, `scripts/` and `examples/`.** Previously
  `sal/` and `tests/` only, which are the two directories where almost nothing
  changes. **31 errors were sitting in the other three and all 31 are fixed,
  none configured**: 14 E741, 9 F401, 3 F601, 2 F541, 2 F841, 1 F821. Two
  worth naming. The three F601 were repeated keys in a record writer's
  payload, each one a value silently discarded; Python keeps the last, all
  three survivors were checked to be the correct value, and the earlier
  duplicates were removed so the emitted record stays byte-identical and **no
  published figure moves**. The F821 was a closure over a name its enclosing
  function later deletes, which resolved at run time by late binding, so it
  was fragility rather than a live `NameError`.

  The reason this was a release item rather than a cleanup: a red lint fails
  the CI job **before pytest**, so one lint error hides every test result
  behind it. A sibling project's CI stayed red for two days on two lint
  errors, and fixing them revealed two broken tests that had been invisible
  the whole time. A red lint is a run that tested nothing, not a run that
  found one problem.

### Not in this release, and why

- **TensorRT and OpenVINO export.** The nominal v0.8.0 theme, and the only
  items needing hardware this project has none of. Nothing measured depends
  on them.
- **GQA-aware head slicing at key/value-group granularity.** `slice_heads`
  refuses a grouped-query model and the refusal is **right**: removing query
  heads without whole KV groups would corrupt the query-to-group mapping and
  return a model that runs and is wrong. Since GQA is the norm in modern
  decoders, the only mode available there is masking, which changes neither
  size nor speed. What ships now is the honest **label** for that, which is
  the part that was misreporting; the capability is larger than the label fix
  and should not have blocked it.
- **Batch optimization** (padding overhead, fixed shapes, sequence
  bucketing). A v0.4.0 finding with no measurement since, and
  `inference_benchmark()` is the instrument that would say whether it is still
  true.
- **A behavioural identity check as a shipped feature.** Measured on three
  models and the conclusion holds: a 64-anchor argmax rate is blind to the
  mildest tamper on 3 of 3 models while two continuous statistics separate 3
  of 3. But **the threshold does not transfer**: the mildest tamper clears the
  floor by 113x on the smallest model and 8.4x on the largest. A shipped check
  needs a per-model calibration step, which is a design question rather than a
  port.
- **A shipped epoch-1 control gate**, and the FFN-ratio router. Both still
  specced in `ROADMAP.md`.

## [0.7.1] - 2026-11-22

**A safety patch, and nothing else.** One behaviour changes: `recover()` now
stops on an absurd gradient instead of clipping it away. No new API, no new
claim, no figure revised.

### Why

A compression campaign ran two fine-tuning arms for 1221 steps each with
pre-clip gradient norms between 1e14 and 1e15 -- every single step past any
sane bound -- inside this package's `recover()`. Both finished. Both returned
a record with a loss curve that moved. Neither model had learned: the control
arm's accuracy after 10 million tokens of fine-tuning was 52.97% against the
untrained model's 53.23%.

With `max_grad_norm=1.0` the clip divided every parameter's step by about
2e-16, which is the quiet failure this patch exists to stop: a run that
completes, a record that looks populated, and a model that is unchanged.
`recover()` already recorded `grad_norm_max` and nothing read it, and it
already raised on a non-finite **loss**, which a finite loss with an exploded
gradient sails straight past.

### Changed

- `recover()` raises `RecoveryError` on the **first** step whose pre-clip
  gradient norm is non-finite or past `GRADIENT_NORM_BOUND = 1e4`. On the
  first step, not on a summary at the end: a guard that reports afterwards
  has already spent the budget it was meant to protect. The message names the
  attention implementation, the autocast dtype and the model type -- none of
  which is obvious at the call site, since `attn_implementation` is usually
  whatever `from_pretrained` chose -- and quotes the measured comparison, so
  the reader knows what to change.
- It fires with `max_grad_norm=None` too. That is the configuration in which
  an explosion moves the weights instead of freezing them, and a guard that
  only worked when clipping is on would miss it.
- `grad_norm_bound=` is a parameter with that default, so a caller whose
  model genuinely has gradients this large can proceed knowingly.
- The returned record now carries the attention implementation, so a result
  says what it ran under and not only what it measured.

### The bound is measured, not chosen

A probe ran the same 15 steps on the same batches under four
attention/precision combinations on Qwen2.5-1.5B, on AMD MI250X:

| attention | precision | pre-clip max | median | loss over 15 steps |
|---|---|---|---|---|
| SDPA | bf16 autocast | **6.93e14** | 1.53e14 | 11.81 -> **12.74** |
| eager | bf16 autocast | **498.7** | 38.1 | 11.72 -> **7.12** |
| SDPA | fp32 | **610.4** | 33.4 | 11.85 -> **6.21** |

Either change removes it, so it is the **interaction** of SDPA with bfloat16
autocast and not either one alone. Healthy observations now span 46.81 to
992.6 across six archived decoder recoveries under the same bf16 autocast,
plus the 498.7 and 610.4 above. 1e4 is ten times above the worst of them and
ten orders of magnitude below the failure, and a test asserts every archived
maximum still clears it: a bound that retroactively condemned healthy
published work would be the wrong bound.

The failure is **model-dependent**. OPT-1.3B is healthy at the same precision
and attention, every archived loss curve falls, and **no figure this project
has published is affected.**

### Added

- A known-issues entry in the README with the numbers and the workaround for
  anyone on a release before this one.
- Twelve tests, every one of which executes the loop rather than asserting
  that a line of source is present.

### Not in this release

The unstructured and 2:4 pruners are **not** here. They are written and
tested, and they wait for their reproduction gate against the archived cells
before they ship, in v0.8.0. This tag is cut from a maintenance branch for
that reason: a safety patch should carry the safety fix and no new surface.

**On `main` they are present**, merged in `ca3be8d` and exported from
`sal.__all__`, and the tagged tree deliberately is not `main`: v0.7.1 was cut
from `fcbf733`, before that merge, so that a safety patch carries the safety
fix and no ungated surface. Anything you find in `sal/sparsity.py` here is
therefore ahead of what PyPI 0.7.1 installs.


## [0.7.0]: 2026-11-21

**The release that made the published numbers into product claims.** Until
now every accuracy this project publishes came from the research scripts, not
from `CompressionPipeline`, which is how a missing recovery stage survived two
releases. v0.7.0 ships the stage, ships DropHead as a callable mode, and then
runs the shipped pipeline against cells the project had already published, on
six bands written down before the runs.

**Five of six bands reproduced. One did not, and it is named here rather than
smoothed.**

| band | cell | measured | verdict |
|---|---|---|---|
| G1-paper / G1-default | ViT-B/16, 50% of heads, random, 2 epochs | 78.814%, seeds 78.718 / 78.672 / 79.052, cost -2.740pp | **PASS** |
| G2-paper / G2-default | ViT-B/16, 50% of heads, magnitude, 2 epochs | 77.611%, seeds 77.510 / 77.616 / 77.708, cost -3.943pp | **PASS** |
| G3-default | OPT-1.3B, 50% of heads, 32M C4 tokens, shipped defaults | mean 21.867 perplexity | **PASS** |
| G3-paper | the same cell, archived recipe | mean 21.996, seeds 21.498 / 21.896 / 22.596 | **FAIL** |

G3-paper reproduces the archived mean (22.013) and the matched pruning cost
(+6.75 against +6.73) and misses two of three per-seed windows, one low and
one high. Those windows carried a tolerance of 0.10 perplexity that had been
**declared rather than measured**. Re-running the original script unchanged at
the failing seed put the same-seed floor at **0.3093**, three times the
declared figure: the pipeline reads 21.498, the original script reads 21.574,
and both sit below the single archived value of 21.883. The failing seed
deviates by 0.385, which exceeds 0.3093, so the rule pre-registered before any
of this landed records the band **FAILED**. No band was widened and no rule
was rewritten. The tag is an explicit owner decision that names the failure.

**What this means for a reader of these numbers.** The decoder perplexities
are reproducible to about 0.3, not 0.1. The vision accuracies are reproducible
to 0.040-0.170pp, measured over four same-seed control pairs. Differences
smaller than that are noise, including differences this changelog quotes.

### Withdrawn
- **"The clean-accuracy cost of SAL is 0.3 to 1.5pp."** Published from
  ImageNet-100. Measured on ImageNet-1k across three seeds, SAL's clean
  accuracy reads 71.53 / 67.57 / 61.61%, a spread of **9.92pp**, against
  DropHead's 77.60 / 77.32 / 77.71%. A method whose accuracy moves ten points
  with the training seed cannot carry a sub-2pp cost claim. The monotone
  dose-response the figure travelled with (+6.2 to +20.8pp over
  `prune_fraction` 0.1 to 0.5) stands as an ImageNet-100 measurement and is
  marked as superseded where ImageNet-1k covers the same cell.
- **"Train at the ratio you intend to deploy at", as a recommendation.** It
  was a dose-response reading, and training-time head masking is no longer the
  recommended path at all: it is the branch taken only when no post-pruning
  fine-tune is possible. The `prune_fraction=0.50` default stands for callers
  on that branch. Removed from the quickstart.
- **The v0.5.0 pipeline table as a result.** One T4, one model, one seed, no
  control arm and no recovery pass. It is relabelled in the README as a
  demonstration of the API and is not a measurement of anything.
- **"Pruning 33% of heads is free."** Withdrawn in v0.6.1 against its own
  dense row and restated here: the comparison was an arm against itself, and
  against the dense checkpoint trained for the same five epochs the same cell
  reads -2.75pp. Every remaining "free" framing on the README is either gone
  or now says what it is free of.
- **The `+2.45pp` GPT-2 Medium figure is not withdrawn** and now carries its
  scope at every occurrence: one model, one binary task (SST-2, 355M), five
  seeds, **no recovery pass**, superseded by ImageNet-1k where the cells
  overlap.

### Changed
- **`recover()`'s `head_lr_multiplier` default is 20.0, not 10.0.** The recipe
  every published vision recovery figure was measured under runs the classifier
  at `LR_HEAD` 1e-3 against `LR_BACKBONE` 5e-5, which is a factor of 20. The
  default shipped as 10 on the strength of a write-up sentence that said "10x
  on the classifier"; the release gate caught it, as part of a 0.15 to 0.26pp
  deficit against the archived cell on 3 of 3 seeds. The default is now the
  module constant `ARCHIVED_HEAD_LR_MULTIPLIER`, and a test recomputes it from
  the harness constants rather than asserting a literal, so a drift on either
  side fails. Pass `head_lr_multiplier=10.0` to keep the old behaviour.
- **The README now states the full vision recovery recipe**, including the one
  element `recover()` deliberately does not provide: the archived figures were
  measured with a random horizontal flip (p=0.5) in the training data
  pipeline. `recover()` does not augment, because the same stage recovers
  decoders on token windows. Leaving the flip out costs 0.15 to 0.26pp on
  ViT-B/16 at 50% of heads, measured on 6 runs.

### Added
- **`CompressionPipeline.recover()`, the repair stage, v0.7.0 item 1.** It sits
  between `compress()` and `validate()` and raises if called before
  `compress()`. Defaults, each measured rather than chosen: `epochs=2` for
  vision models and encoders, `tokens=` instead for decoders (the two are
  mutually exclusive, and passing both or neither raises),
  `max_grad_norm=1.0`, `schedule="warmup_cosine"` with `warmup_ratio=0.05`,
  and `preserve_sparsity=True`. The gradient norm and the full loss curve are
  recorded every step, with `max_rise_above_running_min` and the step it peaked
  at, because the first and last of a curve that rises in the middle and comes
  most of the way back look unremarkable. Sources, public data archive
  DOI 10.5281/zenodo.24391200: at 50% of attention heads a ViT-B/16 on
  ImageNet-1k reads 9.56% one-shot and 77.642% after two epochs against a dense
  control trained for the same two epochs.
- **`domain=` is required on `recover()`,** with no default. A recovery corpus
  from outside the evaluation domain can cost more than the pruning it repairs:
  on OPT-1.3B, 32M tokens of C4 made the *unpruned* model worse on raw
  WikiText-2 by 0.6398 perplexity, and at 6.7B the recovered arm ended worse
  than its own one-shot model on 3 of 3 seeds. `domain="generic"` is accepted
  and warns with that result; there is no silent default.
- **A domain guard.** With a `RecoveryControl` supplied, a recovery whose dense
  control moved against the evaluation metric by at least the arm's one-shot
  damage is flagged `domain_shift_dominates` and warns that the honest output
  is the one-shot model.
- **Mask-preserving recovery.** A user-supplied or captured zero pattern is
  defended by a gradient hook and re-applied once at the end, and the drift is
  measured *before* that re-apply so the re-apply cannot hide a failure.
  `mask_preserved=False` **raises**: measured drift across 24 of 24 archived
  recovery runs was exactly 0.0, so a violation is a defect and not a
  tolerance. On a structurally sliced model there is no mask and the flag is a
  no-op.
- **`sal.RecoveryControl`,** the dense model trained for the same budget with
  nothing pruned, with `matches()` over epochs or tokens. The report fields
  computed from it (`pruning_cost_pp`, `fine_tuning_gain_pp`,
  `budget_matched`) are v0.7.0 item 2 and are not in this entry.
- **`sal.recover_model()`** for use outside the pipeline, and
  `CompressionReport.recovery`, which carries the whole record into
  `to_dict()` and `save()`.
- **`strict_recovery=True`** on the pipeline makes `validate()` refuse to score
  an unrecovered compressed model at all. Not the default: a user who wants the
  one-shot number should be able to ask for it.
- **Matched-control reporting on `CompressionReport` (v0.7.0 item 2).**
  `RecoveryControl` goes in, and three separately named quantities come out:
  `fine_tuning_gain` (control minus pretrained, what the budget bought with
  nothing pruned), `pruning_cost` (arm minus control, what the compression
  cost) and `budget_matched`. **`pruning_cost` is emitted only when the
  budgets match**, over epochs or over tokens; otherwise the field is absent
  and `cost_statement` names the control that is missing. Without a control
  the report gives the level and one sentence saying the cost is not isolated,
  and prints **no delta against the pretrained checkpoint at all**: a 5-epoch
  arm scored against a 2-epoch control was wrong by 0.97 to 1.12pp on three
  headline cells of this project's own campaign, and the mistake survived in
  committed data. `pruning_cost_pp` and `fine_tuning_gain_pp` exist for an
  accuracy metric; for perplexity read the unit-bearing fields, where the
  sign convention is the campaign's own (negative is worse for accuracy,
  positive is worse for perplexity).
- **A load-time precision check (v0.7.0 item 5).**
  `sal.check_load_precision(model, state_dict)` raises when a load would lose
  precision, and `sal.model_precision(model)` reports what the model is in.
  OPT's config carries `torch_dtype: float16`, so `from_config` builds
  half-precision parameters and `load_state_dict` narrows an fp32 checkpoint
  without a word; the 6.7B zero-shot pass of this campaign ran that way and
  had to be re-run in float32. "Narrower" counts mantissa bits as well as
  width, so float16 to bfloat16 is caught too. `CompressionPipeline` runs the
  check at construction, warns rather than raises there, and records the
  dtypes on the report and in the `original` stage, so every report states the
  precision its numbers were produced at.
- **`mask_mode="drophead"` on `SALConfig` and `HeadMasker` (v0.7.0 item 3).**
  DropHead was recommended throughout this documentation and was not callable
  from the package. It now is: the full quota is drawn fresh every step and
  nothing is held, through the same pre-hook and the same per-head slicing as
  SAL, so a comparison between the two is a comparison of methods and not of
  implementations. `"accumulate"` stays the default and `SALConfig.auto()`
  does not choose, because the two are different methods with different
  scopes. Tested against `ResampleMasker` in
  `scripts/run_sal_qat_prototype.py`, the masker the published DropHead cells
  were trained with: identical seeds, identical masks, step for step, at three
  seeds and three quotas. `stats()` reports the mode and the resample count.

- **The release gate's six bands, pre-registered in code**
  (`experiments/v070_gate_bands.py`), with the runners that drive the shipped
  pipeline against them: `experiments/gate_v070_vit.py` here for the two
  vision run sets, and the decoder cell in the research repository. Each cell
  runs twice: paper mode reproduces the archived recipe and is scored
  two-sided, default mode asks the shipped defaults to be no worse and is
  scored one-sided. A two-sided band fails a result that is *better* than the
  archive, on purpose, because paper mode is a reproduction. The vision
  family's two modes are the same configuration, since the archived vision
  recipe already clips at 1.0 and warms up over 5% of the steps before
  decaying; the recipe change bites only on the decoder. Both runners have a
  `--micro` mode that reaches every stage on a synthetic model on CPU in
  seconds (cardinal rule 8) and write each stage's JSON as it completes
  (rule 10). 32 tests on the bands, each feeding the archived values through
  the criterion and then a value outside it, so a band that cannot fail is
  caught before a GPU-hour is spent on it.
- **`amp_dtype` on `recover()` and `eval_autocast` on `CompressionPipeline`.**
  Every recovery in the campaign ran under bfloat16 autocast and every score
  under float16 autocast, which are different and were both written up as
  "autocast bfloat16" until the pre-report audit. `recover()` had no autocast
  at all and the pipeline scored in whatever context the caller happened to be
  in, so a gate could not score the way the archive scored. Both are now
  explicit, recorded in the result and in the precision record, and off on CPU
  whatever is asked for, because CPU autocast is a third dtype policy.
  `sal.recovery.autocast_for()` is the choice as a function, so the
  accelerator branch is testable without an accelerator.

### Changed
- **`recover()` resolves its budget through one function.** `epochs=2` as a
  plain default collided with `tokens=`: a decoder caller was refused for
  "passing both" and had to write `epochs=None` to say what the token budget
  already said. A sentinel now tells a default from a choice, so unset means
  the measured two epochs, `tokens=` alone means token mode, and giving both
  explicitly is still refused. Found by the gate's own micro-test, which is
  what rule 8 is for.
- **`domain=` is required by `recover_model()` as well as by the pipeline
  stage.** The enforcement was in the wrapper only, so a caller driving the
  loop directly, as the gate does, could recover on a corpus nobody had to
  name. One check, in the function that consumes the data.
- **`accuracy_floor` is no longer applied to an unrecovered compressed model at
  `compress()` time.** It is held, logged as held, and applied by `validate()`
  if `recover()` never runs. This is a behaviour change and it is the point of
  the release: the floor used to fire at 9.56% on a model two epochs of
  recovery would have put at 77.6%, and the error text offered only a smaller
  `prune_ratio`. The text now says to recover first, and keeps the
  smaller-ratio suggestion for after recovery, where the remaining damage
  really is the ratio.
- Strings that said the pipeline has no recovery stage, in the module docstring
  and in two `probe()` routing branches, now describe the stage that exists.
  The wider figure audit of `sal/*.py` is v0.7.0 item 4 and is not done here.

## [0.6.1]: 2026-11-01

A documentation and routing release: no change to the mechanism, the defaults or
any trained artifact. Everything here comes from two LUMI campaigns (a
six-architecture routing sweep and an FFN-pruning grid), with the trail in
`results/lumi_v060/PHASE2{G,H}.md`.

### Added
- **`CompressionPipeline.probe()` and `ProbeSummary`: the router.** Two
  evaluation sweeps and no training: it removes half the heads at random,
  uniformly per layer, measures what that costs, and returns one of
  `sal_aligned` / `drophead` / `skip_heads` with the measured evidence for each
  band. Thresholds are 30pp and 10pp of accuracy lost (`FRAGILE_DROP_PP`,
  `ROBUST_DROP_PP`). The model is handed back exactly as it was found, training
  mode included.
- **Six-architecture routing table in the README** (DeiT-small, ViT-B/16,
  BERT-base, DINOv2-large, I-JEPA ViT-H/14, phi-2), sorted by probe drop. SAL's
  lead over DropHead on an identical head set tracks the probe almost
  monotonically: +31.0pp at a 94pp drop down to +0.1pp at 4pp.
- **A `sal-torch-pro` section in the README**, listing what the commercial
  extension adds (MLP neuron pruning, `torch.compile`/ONNX, QAT, compliance
  reports, fleet monitoring) and stating explicitly that everything else
  documented in the README needs nothing but this package.
- **README section comparing FFN-neuron pruning with head pruning**, now with
  measured latency. At an identical 71.7M parameters on ViT-B/16, 25% of neurons
  costs 3.1pp against 10.2-12.2pp for 50% of heads. The matching batch-32
  speedups are **1.28x** at 25% of neurons (855 img/s), **1.33x** at 33% (889)
  and **1.50x** at 50% (1004), against 1.12x for the compiled dense model. At
  batch 1 slicing measures 0.98x and 0.93x and the speedup is the compiler's
  (2.2x at any size), the same two regimes the head results run into.

### Changed
- **The fragility index is no longer a router, in the code or the docs.** It was
  the original hypothesis and six architectures refuted it in both directions:
  BERT-base has a higher FI than ViT-B/16 (0.094 vs 0.066) and loses 5pp where
  ViT-B/16 loses 62, while DINOv2-large has an FI 25x lower than DeiT-small and
  collapses to chance on the same task and class count. Parameter count does not
  order it either. `ScanSummary.recommendation` now labels FI "diagnostic only"
  and points at `probe()`; the "robust/fragile attention graph" verdict is gone.
  FI keeps its reporting, certification, `FIMonitor` and `classify_layers()`
  uses, which this result does not touch.
- **The default recommendation is no longer "use DropHead".** It is "probe
  first, then route": see `When to use SAL`.

Defaults are unchanged: `prune_fraction` stays `0.50` and `uniform_per_layer`
stays `True`.

## [0.6.0]: 2026-10-31

Two shipped defaults change, and a second method joins SAL. Everything here was
measured on LUMI (AMD MI250X / ROCm 6.2), ~85 GPU-hours, with the full trail in
`results/lumi_v060/PHASE1.md` and `PHASE2{,A,B,C,D,E,F}.md`.

### Changed: breaking
- **`SALConfig.prune_fraction` is now `0.50`** (was `0.33`). The dose-response
  is monotone: sweeping the training ratio over {0.1 … 0.5}, the gain at 50%
  pruning + INT4 rises +6.2 → +9.0 → +12.7 → +16.6 → +20.8pp, and the best cells
  are the ones where the training ratio matches the deployment ratio. 0.33 left
  most of the effect unused against a 50% target.
- **`SALConfig.uniform_per_layer` is new and defaults to `True`.** Head selection
  now takes an equal quota from every layer instead of sampling the whole model.
  This is what makes the set of heads SAL trained without a valid
  `slice_heads()` argument: previously it was not uniform per layer (measured
  `[8,4,5,7,3,7,4,7,5,8,7,7]`), so the accuracy SAL retained could only be had
  by masking, which removes no weight and no matmul. Selection stays uniformly
  random *within* each layer, and the quota is held at every point along the
  accumulation ramp rather than only at the end. Pass `uniform_per_layer=False`
  for the pre-0.6.0 global draw.
- **`num_heads_to_prune` snaps to a multiple of the layer count** when
  `uniform_per_layer` is on, because an equal quota is otherwise unreachable:
  0.33 of a 12×12 model is 47 heads, which no constraint on the draw can split
  evenly. `SALConfig.effective_prune_fraction` reports what was actually
  requested of the model.

### Added
- **`SALConfig.effective_prune_fraction`**: the fraction actually pruned, which
  the uniform constraint may round.
- **`HeadMasker.pruned_heads()` / `pruned_heads_by_layer()`**: the set of heads
  the model was trained to operate without. Save it with the checkpoint: the
  adaptation is specific to *those* heads, and without the list the advantage is
  unrecoverable.
- **`SALTrainer` returns `pruned_heads`** in its history, from both the
  supervised and the custom-step loops.
- **Control arms in `scripts/run_sal_qat_prototype.py`** (opt-in via
  `--variants`): `drophead`, `nonaccum`, `progressive`, `fi_drophead`, plus QAT
  pairs. `drophead` is the one that matters: see below.
- **Experiments**: `exp12_aligned_pruning.py` (aligned vs random head sets, with
  sliced cells under `--uniform-per-layer`), `exp13_crossarch_drophead.py`
  (DINOv2-base and GPT-2 Medium), `exp15_ijepa_aligned.py` (I-JEPA ViT-H/14),
  `diag_gpt2_nan.py`.

### Measured
- **DropHead (per-step resampled head dropout) is the strong general method.**
  At 50% pruning + INT4 on ViT-B/16 / ImageNet-100, 10 seeds, 20 shared head
  selections: **+41.20pp** over a standard fine-tune at mask_ratio 0.3 (CI
  [+40.44, +41.96]) and **+49.77pp** at 0.5 (CI [+48.68, +50.86]), both 10/10
  seeds. It holds across architectures: DINOv2-base +64.9pp at 33% and +58.6pp
  at 50% (3/3 seeds), GPT-2 Medium +1.3pp and +4.3pp (3/3).
- **SAL specialises.** Scored on the head set it trained without, SAL beats
  DropHead by **+2.02pp on 10/10 seeds** (identical set, mask_ratio 0.5) and by
  **+1.36pp after real slicing** at 16.5% fewer parameters (85.9M → 71.7M, CI
  [+0.53, +2.18], 8/10). Masked and sliced accuracy agree to **±0.01pp over 10
  seeds**. On an *arbitrary* set of the same size SAL is **27.6pp behind**
  DropHead: the price of specialisation. So: SAL when you control and record
  the head set, DropHead when you do not.
- **The control that distinguishes adaptation from selection.** A model trained
  without any masking does *not* find SAL's head set easy: its aligned-vs-random
  difference is −3.09pp and −5.14pp with intervals spanning zero (4/10 and 2/10
  seeds). The set is not made of unimportant heads.
- **Structured selection still loses.** A fragility-weighted training draw
  (fragile heads at 2× the base rate, resilient at 0.5×, same expected rate)
  loses to a plain uniform draw by **−5.02pp and −4.77pp on 0/10 seeds**, with
  ±0.4pp intervals. FI remains a diagnostic and does not select heads. A ramped
  ratio is the weakest arm everywhere, which makes the mechanism legible: total
  exposure to the perturbation is what matters.
- **The headline SAL+QAT figure is +14.5pp ± 4.3**, not the +22pp published from
  three seeds (15 seeds, 20 head selections, 95% CI [+12.4, +16.7], 15/15), and
  QAT adds +2.4pp ± 0.9 (15/15). Three head selections per cell is too few to
  publish from: sd 11.07 → 4.28 on the same checkpoints.
- **ROCm reproduces NVIDIA** on the published structural scans (I-JEPA ViT-H/14
  FI = 0.003975 against 0.0040, same 1/4/27 layer split).

### Fixed
- **GPT-2 needs `attn_implementation="eager"` on ROCm.** Under SDPA it returns
  finite logits and corrupted gradients: grad norms of 7.7e13, 3.6e18 and `inf`
  within 40 steps against 15–140 under eager, so `clip_grad_norm_` scales by
  `1/inf = 0`, nothing is learned and the loss goes NaN. Only the backward pass
  is affected, so a forward-only check passes.
- **Experiments write their measurements before anything that presents them**,
  and a non-finite loss now raises instead of yielding a majority-class accuracy.
- **`summary_table()` named its arms instead of counting them**: a run with
  four control variants produced three deltas and walked into `deltas["sal"]`.

### Docs
- **Measured speedups replace the "not a measured speedup" caveat.** Slicing 50%
  of ViT-B/16's heads gives **1.20x** at batch 32 in eager and **1.37x** with
  `torch.compile max-autotune` on top (936 img/s against 761, +23%); sliced-50 in
  eager already beats the dense model compiled. At batch 1 slicing gives nothing
  (0.96x) because the shape is launch-bound, while compiling alone gives
  **2.16x** via `reduce-overhead`. So: batched inference slices *and* compiles,
  single requests compile and slice only for the memory.
- **README rewritten around the complete picture**: both methods, the two
  deployment regimes, the full comparison table masked and sliced, the
  cross-architecture results, an explicit note that FI does not select heads,
  and four additions to *What is not established*, that SAL's edge does **not**
  survive INT4 on top of slicing (+0.49pp, CI [−0.39, +1.37], 6/10), that 16.5%
  fewer parameters is not a measured speedup (v0.5.1 measured 1.1× GPU), that
  the aligned/sliced path has been measured on one architecture only, and that
  DropHead is ahead by 27.6pp whenever the head set is not yours to choose.
- **`CLAUDE.md`**: LUMI operational notes, MIOpen kernel cache, the GPT-2/SDPA
  trap, gating a batch with a small non-smoke run rather than a smoke.

## [0.5.1]: 2026-09-17

SAL stops being supervised-only, and the self-supervised benchmark behind it has
now been run: I-JEPA ViT-H/14 at three seeds, DINOv2 ViT-L/14 at one.

### Added
- **Loss-agnostic `SALTrainer`**: see `train_step=` below. Backward
  compatible: `train_step=None` keeps the existing cross-entropy loop.
- **`run_jepa_sal.py` flags**: `--slice` (score physically sliced models next to
  the masked ones, each checked against its masked twin), `--prune-ratios`,
  `--model` (any ViT-family encoder, e.g. `facebook/dinov2-large`), alongside the
  existing `--smoke`, `--control`, `--seed`, `--resume`.
- **`scripts/aggregate_jepa_multiseed.py`**: mean ± sample std and paired
  SAL-vs-control wins across seeds.
- **`SALTrainer(train_step=...)`**: a custom training step callback, signature
  `(model, batch, optimizer, mask_module) -> loss`. The loop keeps the prune
  schedule (it calls `masker.step()` before every callback and leaves masking
  on); the callback owns forward, loss, backward, clipping, optimizer and
  scheduler. `gradient_accumulation_steps` and `max_grad_norm` are deliberately
  not applied in custom mode: a custom objective may accumulate differently.
- **`HeadMasker.apply_mask()` / `remove_mask()` / `unmasked()`**: suspend and
  resume, as distinct from the existing `activate()` / `deactivate()`.
  `deactivate()` refills the masks with ones and discards the accumulated pruned
  set, which is exactly wrong for a callback that needs one unperturbed forward
  pass mid-step.
- **`sal.evaluation`**: `linear_probe`, `knn_accuracy`, `cka_similarity`,
  `representation_similarity`, `measure_latency`, `count_params`,
  `extract_features`, `compression_report`. torch + numpy only.
- **`sal.visualization`**: attention and per-head feature maps, original vs
  compressed side by side, and grouped bars across benchmark arms. matplotlib
  only.
- **Architecture support for `ijepa` and `dinov2`.** Module finding already
  worked through the fallback patterns, but `SALConfig.auto()` goes through
  `detect_architecture()`, which refused both.
- **`examples/jepa_sal.py`** and **`scripts/modal_jepa_sal.py`**: the I-JEPA
  compression benchmark. `--smoke` runs the example end to end on CPU.
- **`scripts/run_jepa_sal.py`**: the same experiment with no cloud SDK, for any
  GPU box over SSH. Auto-detects VRAM to pick a batch size, turns on gradient
  checkpointing below 48GB, checkpoints every epoch and resumes from one, and
  drops every artefact (metrics, scans, figures, safetensors weights) into one
  directory to `scp` back. `--control` trains the no-SAL arm.
- **`scripts/setup_runpod.sh`**: prepares a fresh machine and verifies GPU,
  sal-torch, the I-JEPA checkpoint and the dataset *before* the paid run starts.
  It does not install torch: cloud images ship a build matched to their CUDA
  driver, and replacing it is how a working machine stops working.

### Fixed
- **`SALTrainer` reported nonsense in `masker_stats`.** It read `.stats` after
  `masker.remove()`, which clears the mask tensors, so every run reported zero
  active heads, i.e. "100% of heads pruned", whatever `prune_fraction` was.
  Present in the supervised path since v0.5.0. Stats are now snapshotted before
  the hooks come off.
- **`get_qkv_projections()` missed DINOv2's Q/K/V**, which sit one level deeper
  than either searched path, so head-level weight slicing could not see them.
- **`slice_heads()` on ViT-family encoders** (I-JEPA, DINOv2 under transformers
  4.x). Head bookkeeping under `.attention` was not retargeted, and
  `verify_input` failed on models that return `last_hidden_state` instead of
  `logits`. Sliced I-JEPA outputs now match the masked model exactly.

### Benchmark results: I-JEPA ViT-H/14 (631M), ImageNet-100
Five epochs per arm on one A100; SAL trained at `mask_ratio=0.3` against a
control trained identically without head masking. Results in `data/results/`.

**Three seeds (42/123/456): SAL wins 35 of 36 paired comparisons.**

| setting | SAL | control | delta | SAL ahead |
|---|---|---|---|---|
| random-33% probe | 76.8% | 76.4% | +0.4pp | 3/3 |
| random-33% kNN | 71.2% | 70.0% | +1.2pp | 3/3 |
| random-50% probe | 64.3% | 62.9% | +1.4pp | 3/3 |
| random-50% kNN | 47.5% | 45.6% | +1.9pp | 3/3 |
| magnitude-50% probe | 65.8% | 64.8% | +0.9pp | 2/3 |

The gains are small (several are sub-1pp), and consistent in direction rather
than large. The cross-seed std is often wider than the gap, because a seed
changes the data subset and pruning draw for both arms alike; the paired win
count is the relevant test. No cost on the unpruned model (probe 83.2% vs
83.1%). Summary: `jepa_sal_multiseed_summary.json`.

**`slice_heads()` real speedup** (seed 42, batch 1, 224px, A100 / 12 CPU threads):

| heads removed | params | GPU | CPU |
|---|---|---|---|
| 0% | 631M | 28.7ms | 582ms |
| 31% (5/16 per layer) | 565M | 27.8ms (1.03×) | 518ms (1.12×) |
| 50% (8/16) | 526M | 26.1ms (1.10×) | 487ms (1.20×) |
| 69% (11/16) | 486M | 25.0ms (1.15×) | ~460ms (~1.3×)¹ |

¹ Separate run, against its own 594ms baseline.

Modest by construction: head removal shrinks only Q/K/V/O, attention is about a
third of a ViT-H block's parameters, and the residual width is unchanged.
Magnitude-sliced quality equals magnitude-masked quality exactly.

**70% pruning: no effect.** SAL ≈ control within ±1.6pp with mixed signs, both
when SAL trained at `mask_ratio=0.3` and at `0.7`. The measured range for SAL on
I-JEPA is 33–50% head pruning.

**Cross-architecture, DINOv2 ViT-L/14 (304M), seed 42 only:** SAL wins 13 of
18. DINOv2 is far more fragile to head removal than I-JEPA, at 50% both arms
collapse and SAL does not help. Where the pruned model survives, the gains are
larger: 33% per-layer-random sliced, +3.0pp probe (84.0% vs 81.0%) and +6.9pp
kNN (75.4% vs 68.5%). Magnitude selection is a poor choice on DINOv2 (33%:
probe 36%). Single seed; not a validated claim.

### Notes on the benchmark, before anyone quotes it
- **There is no I-JEPA ViT-B/16.** Meta released I-JEPA at ViT-H/14 and ViT-g/16
  only. The scripts default to `facebook/ijepa_vith14_1k` (632M), which needs an
  A100 rather than the A10G originally scoped.
- **The training objective is I-JEPA-shaped, not I-JEPA**, no predictor
  network, no EMA target encoder. It predicts the clean-image representation
  from a patch-masked image. The first draft used the clean image on *both*
  sides, which makes the loss identically zero whenever head masking is off: the
  no-SAL control arm would have run its optimizer on a constant while logging as
  though it were training.
- **Selection differs between masked and sliced `random` rows.** The masker's
  `random` samples across the whole model; slicing needs the same count per
  layer, so sliced rows sample within each layer (`random-uniform`).
- **Post-hoc random heads are not the heads SAL trained without.** Their overlap
  with the training-time pruned set is at chance level, so SAL is not scored on
  heads it already learned to do without.
- **Seed coverage is uneven.** I-JEPA at 33/50% has three seeds; the slicing,
  70% and DINOv2 results are one seed each.


## 0.5.0 (2026-08-12): CompressionPipeline, and five seeds instead of one

Turns the v0.4.0 recipe into one object, makes the savings real, and finally
puts a number on how much of the v0.4.0 result was the seed.

- **`slice_heads()`**: physically removes attention heads from the weights.
  Masking makes a head *behave* as if it were gone; slicing makes the model
  smaller. Narrows Q/K/V by rows and the output projection by the matching
  columns, updates head bookkeeping, and returns a model that runs with no
  hooks and without sal-torch installed. Handles separate and fused Q/K/V and
  both `nn.Linear` and GPT-2 `Conv1D`. Refuses uneven per-layer removal and
  grouped-query attention rather than producing a subtly wrong model.
- **`quantize()` / `quantize_info()`**: one call over bitsandbytes (LLM.int8(),
  NF4) and `torch.ao` (dynamic INT8), with backend auto-selection, GPT-2
  `Conv1D` conversion, and the output head never quantized.
- **`CompressionPipeline`**: scan → sal_train → compress → validate → export,
  measuring size and accuracy at every stage. **Refuses LoRA/QLoRA models**
  with an explanation, warns below 100M parameters, and supports an
  `accuracy_floor` that stops the run rather than returning a small broken
  model. `export()` reloads what it wrote and reports whether the round trip
  actually held.
- Compression waterfall and per-stage quality charts in `sal.visualize`.
- **`compress()` gains `strategy=`, defaulting to `"random"`** (`random` /
  `magnitude` / `fi_guided`). Measured on GPT-2 Medium at a matched 120-head
  budget, `random` retains 99.3% of accuracy against `magnitude`'s 96.3%
  (standard) and 93.7% (SAL-trained): better for both arms, so the default is
  not SAL-specific. `fi_guided` retains ~84% and is not recommended at this
  budget. The earlier `magnitude` default was responsible for most of the
  v0.5.0 compression regression.
- `sal_train()` now clips gradients (1.0 by default), matching `SALTrainer`.
  Silencing a third of the heads makes gradients spikier than ordinary
  fine-tuning; unclipped, GPT-2 Medium scored 0.7676 where clipped it scores
  0.8965.
- Validated end to end on GPT-2 Medium / SST-2: 1419MB → 347MB (4.1x), export
  reloads at exactly the measured accuracy.
- **Five-seed validation** (`scripts/modal_multiseed_validation.py`, results in
  `scripts/multiseed_results.json`). GPT-2 Medium / SST-2, full fine-tuning,
  seeds 42/123/456/789/1337, scored on the complete 872-example validation
  split instead of a 512 subset. Every prior SAL-vs-standard number in this
  project was a single seed; this replaces them.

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

  **Holds:** SAL wins 5 of 6 compressed variants at no cost to clean accuracy
  (+0.57pp), and the effect is largest and most reliable under **head pruning**
, +2.45pp at 33% on every seed, +2.06pp at 50%. Both combined recipes hold.

  **Does not hold:** *`int4` alone does not replicate*, 3/5 seeds and +0.21pp,
  inside the run-to-run spread. The v0.4.0 "wins all seven variants including
  INT4" was one seed. The Pareto claim softens with it: `SAL/int4` averages
  0.9023 at 361.9MB against the uncompressed standard model's 0.9005 at
  1419.3MB, which is **equal accuracy at a quarter of the size**, not higher.
  Both README and ROADMAP have been corrected.

  Caveat on the `int8` rows: this run uses `torch.ao` dynamic INT8 (CPU) where
  v0.4.0 used bitsandbytes LLM.int8() on CUDA, so those rows are a different
  measurement rather than a replication. INT4 is bitsandbytes NF4 in both. The
  eval-time head choice is seeded independently of the training seed, so SAL is
  not scored on the heads it trained against; both arms of a seed lose the same
  heads.

  Offered as an observation, not a claim: the SAL arm has the smaller standard
  deviation on 6 of the 7 variants.
- 157 unit tests pass on CPU (was 110), plus 8 integration tests skipped by
  default.

## 0.4.0 (2026-07-29): Robustness suite, full fine-tuning validation

Models that prove their resilience.

- **`RobustnessTest` / `RobustnessReport`**: run a model through INT8, INT4,
  head pruning, and inference-time FFN neuron dropout, and report baseline /
  after / delta / survived per method plus an aggregate `robustness_score`.
  INT4 uses bitsandbytes NF4 when available and falls back to a simulated
  per-channel INT4 round-trip otherwise.
- **`robustness_compare()`**: head-to-head resilience of a SAL-trained model
  against a standard one, scored against each model's own clean baseline.
- Robustness bar chart, retention radar, and comparison PDF in `sal.visualize`.
- New `[quant]` extra (bitsandbytes) for real 4-bit quantization.
- Validated over four runs (single seed each; see `ROADMAP.md` for the full
  trail, losses included): **SAL requires full fine-tuning.** Fully fine-tuned,
  a SAL-trained GPT-2 Medium wins all seven compression variants including
  INT4, and `SAL/int4` beats the *uncompressed* standard model at a quarter of
  the size. Under LoRA r=16 the identical setup loses four of six variants and
  costs 3.1 points of clean accuracy: the adapters are too small to absorb
  what the head masking removes. LoRA/QLoRA is now documented as not
  recommended.
- `HeadMasker` masks follow the model's device and dtype, so SAL works on
  half-precision models. It previously raised on the first forward pass of any
  bf16/fp16 model.
- `StructuralGuard.release()` no longer takes a `model` argument: the gradient
  hooks live on the parameter tensors, so releasing them needs no model
  reference. Call `guard.release()` instead of `guard.release(model)`.
- `SALTrainer` and `ScanResult` are now exported from the `sal` namespace.
- Dropped unused dependencies: `scipy` (core) and `peft` (the `hf` extra).
- 110 unit tests pass on CPU (was 83).

**Headline result.** Fully fine-tuned on GPT-2 Medium / SST-2, SAL wins all
seven compression variants (INT8, INT4, head pruning at 33% and 50%, and both
combined recipes), at no cost to clean accuracy (+0.39pp). `SAL/int4` scores
0.8926 at 361.9MB against the *uncompressed* standard model's 0.8848 at
1419.3MB: higher accuracy at a quarter of the size, and the only point on the
accuracy-vs-size frontier.

> **Partly superseded by v0.5.0.** The five-seed run reproduces the pruning and
> combined wins and the zero clean-accuracy cost, but **not** the INT4-alone
> win (3/5 seeds, +0.21pp) and not the Pareto claim as stated: across seeds
> `SAL/int4` matches rather than beats the uncompressed standard model. The
> paragraph above is left as written because it is what one seed showed.

**Known limitation.** Under LoRA/QLoRA the identical setup loses. SAL works by
letting the model reorganize around silenced heads, and adapters freeze the
weights that would do the reorganizing. Not recommended: see the "When to use
SAL" table in the README.

## 0.3.0 (2026-06-27)

Continual learning without replay buffers.

- **`StructuralGuard`**: protects critical attention heads during fine-tuning on
  a new task by zeroing their gradients with backward hooks. Protection is at
  head-level granularity (some heads in a layer can be frozen while others keep
  learning), driven by the plasticity absorption map plus a per-head redundancy
  score. Composes with SAL and serializes to JSON.
- **`StructuralGuardCallback`**: applies the guard over a HuggingFace `Trainer`
  run and stores the resulting drift report.
- **`DriftMonitor` / `DriftReport` / `StructuralSnapshot`**, measure structural
  forgetting after any fine-tuning: `forgetting_score`, FI delta, per-layer CKA
  retention, `protected_integrity`, and layer classification changes. Snapshots
  are keyed, so drift can be tracked across many sequential tasks.
- Guard and drift PDF reports in `sal.visualize`.
- `arch_support.get_qkv_projections()` for head-level Q/K/V/O weight slicing
  (separate and fused layouts).
- 83 CPU unit tests. Validated guarded-vs-unguarded on a Modal T4
  (DistilBERT SST-2 → MNLI).

## 0.2.0 (2026-06-26)

Know your model before you touch it.

- **`PlasticityScanner` / `PlasticityMap` / `Recommendation`**: three-axis
  absorption map (routing entropy, inter-layer CKA, intra-layer MI proxy) that
  labels each layer `ELASTIC`, `SATURATED`, or `HUB`, and turns it into concrete
  prune / never-touch head lists.
- **`sal.compare()`**: benchmark SAL against post-hoc `magnitude` and
  `random_posthoc` baselines at a matched compression level, with a plugin
  registry for custom methods.
- **Visual reports** (`sal-torch[reports]`): one-page PDFs for FI scans,
  plasticity maps, and method comparisons.
- Ed25519 offline license tooling and embedded production public key.

## 0.1.0-dev (2026-06-25)

- Initial scaffold
- Core SAL: HeadMasker, SALConfig, SALCallback, SALTrainer
- FI: activation graph extraction, Fragility Index, layer classification
- FIScanner: one-shot structural analysis
- Architecture auto-detection: 12 architectures
- License system: Ed25519 offline verification
