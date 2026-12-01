"""Repair a compressed model, and show what the repair did.

Recovery is where the accuracy in post-hoc pruning comes from. At 50% of
attention heads a ViT-B/16 on ImageNet-1k reads 9.56% one-shot and 77.642%
after two epochs against a dense control trained for the same two epochs, so a
pipeline that prunes and scores without repairing reports a number 68 points
below what the method delivers.

Three things in this module are not conveniences:

* **The gradient norm is clipped by default, and logged every step.** The
  research harness that produced the decoder cells ran an unclipped AdamW under
  a one-cycle schedule whose learning rate was still climbing through the first
  tenth of the run, and under it recovery diverged on the most damaged arm on
  every seed. The result files carried only the first and last loss, and the
  first and last of a curve that rises in the middle and comes most of the way
  back look unremarkable, so the diagnosis had to be reconstructed from job
  logs. A stage that cannot show its own instability is not reporting.

* **The warmup does not ramp the learning rate while the model is at its most
  damaged.** ``schedule="warmup_cosine"`` with ``warmup_ratio=0.05`` is the
  measured vision recipe, not a new guess.

* **A mask is enforced, and a violation raises.** An ordinary fine-tune fills
  the zeros of an unstructured or 2:4 model back in, and the model stops being
  sparse while still carrying the label. Measured drift was exactly 0.0 on
  24 of 24 recovery runs, so the invariant is achievable and a violation means
  something is wrong.

``schedule="one_cycle"`` and ``max_grad_norm=None`` exist so that a published
cell can be reproduced through this code exactly as it was measured. They are
not recommended settings.
"""
from __future__ import annotations

import contextlib
import logging
import math
from dataclasses import dataclass
from typing import Optional

import torch

logger = logging.getLogger(__name__)

#: Parameter-name prefixes treated as the freshly initialised output head, which
#: the measured recipe trains at a higher learning rate than the backbone.
HEAD_PREFIXES = ("classifier", "head", "lm_head", "score", "fc")

SCHEDULES = ("warmup_cosine", "one_cycle")

#: Accepted values of ``domain`` that mean "not the target domain". Spelled out
#: rather than implied by a default, because the choice of recovery corpus is
#: the difference between repairing damage and measuring a domain shift.
GENERIC_DOMAIN = "generic"


class _Unset:
    """Tells "the caller said 2" apart from "nobody said anything"."""

    def __repr__(self):
        return "<unset>"


UNSET = _Unset()


# ----------------------------------------------------- the recovery rate
#: The two measured recovery recipes, and the widths each was measured at.
#: There is no third, and there is no default: see :func:`resolve_lr`.
#:
#: ``"decoder_1_over_width"``
#:     Anchored at **hidden 1536, lr 1.0e-5**, the only rate in this family
#:     a probe validated, and scaled by ``1536 / hidden``. The two rates it
#:     produces at larger widths are the two that ran: **4.285714285714286e-06**
#:     at hidden 3584 and **3.75e-06** at hidden 4096. The first was chosen
#:     post-hoc from two probe cells; the second was DECLARED from this rule
#:     and never probed, and :func:`resolve_lr` says so when it returns it.
#: ``"vision_archived"``
#:     A flat **5.0e-5** on the backbone with the head at
#:     :data:`ARCHIVED_HEAD_LR_MULTIPLIER`, which is
#:     ``run_sal_qat_prototype.make_optimizer``'s ``LR_BACKBONE`` and
#:     ``LR_HEAD``, and the recipe every published vision recovery figure in
#:     this project was measured under.
#:
#: **The two do not meet.** At hidden 768 the decoder rule gives 2.0e-5 and
#: the vision recipe gives 5.0e-5, so no single curve passes through both and
#: pretending otherwise is how a 7B recovery came to run at five times its
#: measured rate. Which family a model belongs to is a fact about the
#: TRAINING RECIPE, not about the architecture -- whether the output head is
#: freshly initialised, what corpus the data comes from -- so the caller
#: names it and the package does not guess.
LR_RECIPES = ("decoder_1_over_width", "vision_archived")

#: The probe-validated anchor of the decoder rule.
DECODER_LR_ANCHOR_HIDDEN = 1536
DECODER_LR_ANCHOR = 1.0e-5

#: Widths at which a rate in the decoder family was validated by a probe
#: rather than derived. 3584 was chosen post-hoc from jobs that probed it;
#: 1536 is the anchor. 4096 is deliberately absent.
DECODER_LR_PROBED_WIDTHS = (1536, 3584)

#: The archived vision backbone rate.
VISION_LR = 5.0e-5

#: What 5e-5 did where it was not measured. Quoted in the error that replaced
#: the default, because a caller who has to supply a value is entitled to the
#: measurement that took the old one away.
LR_DEFAULT_REMOVED = (
    "recover() has no default learning rate any more, and that is the fix "
    "rather than an omission. It defaulted to lr=5e-5, the archived VISION "
    "backbone rate, for every model at every scale. On a 7B decoder that "
    "rate -- with the shipped max_grad_norm=1.0 and the shipped "
    "warmup_cosine schedule -- drove a recovery whose evaluation loss went "
    "from 2.19 to 6.79 nats mid-run and only partly came back, where the "
    "same recipe at 1e-5 trained normally. It was also silent in a way the "
    "other knobs are not: a caller who passed no lr inherited a rate five "
    "times the measured one while max_grad_norm, schedule and warmup_ratio "
    "all inherited correctly, so the run looked compliant in every record "
    "it wrote. A default that is wrong at one scale and silent at every "
    "scale is worse than no default.")


def model_hidden_size(model):
    """The model's hidden width, read off its config, or ``None``.

    Read rather than inferred from a parameter shape: a width inferred from
    whichever tensor happens to come first is a different quantity on a
    gated FFN, on a GQA attention block and on a tied embedding, and the
    learning-rate rule is anchored to the one the config calls hidden.
    """
    cfg = getattr(model, "config", None)
    for attr in ("hidden_size", "n_embd", "d_model", "dim"):
        v = getattr(cfg, attr, None)
        if isinstance(v, int) and v > 0:
            return v
    return None


def decoder_lr(hidden: int) -> float:
    """The measured 1/width rate for a decoder of this hidden size."""
    return DECODER_LR_ANCHOR * DECODER_LR_ANCHOR_HIDDEN / float(hidden)


def resolve_lr(model, lr, recipe) -> dict:
    """``{"lr": ..., "recipe": ..., "why": ..., "probed": ...}``, or raise.

    Three ways in, and all three are recorded:

    * an explicit ``lr`` is used as given, with ``recipe`` recorded if one
      was also named and the two compared in the record so a reader can see
      an override as an override;
    * ``recipe="decoder_1_over_width"`` computes the rate from the model's
      own width, and **refuses** if the width cannot be read, because a rule
      that silently falls back to a constant is the defect this replaced;
    * ``recipe="vision_archived"`` returns the archived 5.0e-5.

    Neither given: raises, and the message carries what each recipe would
    have produced for THIS model, so the caller can read the value off it
    instead of going to look for it.
    """
    if recipe is not None and recipe not in LR_RECIPES:
        raise ValueError(
            "recipe must be one of %s or None, got %r. These are the two "
            "recovery recipes this project has measured; a third would be a "
            "third claim about what trains a compressed model."
            % (LR_RECIPES, recipe))

    hidden = model_hidden_size(model)
    if lr is not None and not isinstance(lr, _Unset):
        out = {"lr": float(lr), "recipe": recipe, "source": "caller",
               "hidden_size": hidden, "probed": None,
               "why": "supplied by the caller"}
        if recipe == "decoder_1_over_width" and hidden:
            out["recipe_would_have_given"] = decoder_lr(hidden)
        elif recipe == "vision_archived":
            out["recipe_would_have_given"] = VISION_LR
        return out

    if recipe == "vision_archived":
        return {"lr": VISION_LR, "recipe": recipe, "source": "recipe",
                "hidden_size": hidden, "probed": True,
                "why": ("the archived vision backbone rate, "
                        "run_sal_qat_prototype.make_optimizer's LR_BACKBONE, "
                        "with the head at %gx" % ARCHIVED_HEAD_LR_MULTIPLIER)}

    if recipe == "decoder_1_over_width":
        if not hidden:
            raise RecoveryError(
                "recipe='decoder_1_over_width' needs the model's hidden "
                "size and this model's config does not report one (looked "
                "for hidden_size, n_embd, d_model, dim). The rule is "
                "lr = %g * %d / hidden, anchored at the only width a probe "
                "validated. Pass lr= explicitly rather than have the rule "
                "fall back to a constant, which is exactly the silence this "
                "replaced." % (DECODER_LR_ANCHOR, DECODER_LR_ANCHOR_HIDDEN))
        probed = hidden in DECODER_LR_PROBED_WIDTHS
        why = ("the measured 1/width rule: %g at hidden %d, scaled to "
               "hidden %d" % (DECODER_LR_ANCHOR, DECODER_LR_ANCHOR_HIDDEN,
                              hidden))
        if not probed:
            why += (". DECLARED from the rule and NOT validated by a probe "
                    "at this width: the only probed widths are %s"
                    % (DECODER_LR_PROBED_WIDTHS,))
        return {"lr": decoder_lr(hidden), "recipe": recipe,
                "source": "recipe", "hidden_size": hidden,
                "probed": probed, "why": why}

    lines = [LR_DEFAULT_REMOVED, "",
             "Pass lr= explicitly, or name a measured recipe:"]
    if hidden:
        lines.append("  recipe='decoder_1_over_width'  ->  lr=%.17g   "
                     "(%g * %d / %d)"
                     % (decoder_lr(hidden), DECODER_LR_ANCHOR,
                        DECODER_LR_ANCHOR_HIDDEN, hidden))
        if hidden not in DECODER_LR_PROBED_WIDTHS:
            lines.append("      declared from the rule, NOT probed at this "
                         "width; probed widths are %s"
                         % (DECODER_LR_PROBED_WIDTHS,))
    else:
        lines.append("  recipe='decoder_1_over_width'  ->  needs a hidden "
                     "size, which this model's config does not report")
    lines.append("  recipe='vision_archived'      ->  lr=%g   (the archived "
                 "ViT recipe, head at %gx)"
                 % (VISION_LR, ARCHIVED_HEAD_LR_MULTIPLIER))
    raise RecoveryError(chr(10).join(lines))

#: exp29 measured the curve and it peaks here: 5 epochs is below 2 on 3/3
#: seeds in FP and INT4, and two epochs is 39% of the cost of five. It is a
#: measured default and not an optimum, and the dense control's own curve peaks
#: at 1, so the two do not share a knee.
DEFAULT_EPOCHS = 2

#: Measured on OPT-1.3B: 32M tokens of C4 make the UNPRUNED model worse on raw
#: WikiText-2 by 0.6398 perplexity (pretrained 14.6240 against a dense control
#: of 15.3260 / 15.3536 / 15.1120 over three seeds). At 6.7B the same corpus
#: costs the dense control +1.0748 while 50% unstructured pruning costs +1.1987
#: one-shot, so the recovered arm ends worse than its own one-shot model on 3 of
#: 3 seeds. Public data archive, DOI 10.5281/zenodo.24391200.
GENERIC_DOMAIN_WARNING = (
    "recover(domain='generic'): the recovery corpus is not the domain the model "
    "is evaluated on. Measured consequence: on OPT-1.3B, 32M tokens of C4 made "
    "the UNPRUNED model worse on raw WikiText-2 by 0.6398 perplexity, and at "
    "6.7B the same corpus cost the dense control more than 50% unstructured "
    "pruning cost it one-shot, so the recovered arm ended worse than its own "
    "one-shot model on 3 of 3 seeds. Pass a control to have this checked for "
    "your run rather than assumed.")


class RecoveryError(Exception):
    """Raised when a recovery run cannot be reported honestly."""


@dataclass
class RecoveryControl:
    """The dense model trained for the SAME budget, with nothing pruned.

    A cost is only a pruning cost when it is taken against this. A delta
    against the pretrained checkpoint is the sum of two effects, and reporting
    it as a cost is how a model that pruning damaged gets reported as improved.
    """
    accuracy: float
    epochs: Optional[int] = None
    tokens: Optional[int] = None
    seeds: int = 1
    metric: str = "accuracy"

    @property
    def budget(self) -> tuple:
        return ("epochs", self.epochs) if self.tokens is None else ("tokens", self.tokens)

    def matches(self, epochs: Optional[int], tokens: Optional[int]) -> bool:
        """True only when the control was trained on the arm's own budget."""
        if self.tokens is not None or tokens is not None:
            return self.tokens is not None and tokens is not None and self.tokens == tokens
        return self.epochs is not None and epochs is not None and self.epochs == epochs


# ------------------------------------------------------------------ statistics
def resolve_budget(epochs, tokens) -> tuple:
    """``(epochs, tokens)`` with exactly one of them set.

    Unset with no token budget is the measured two epochs. Unset with one is
    token mode. Both given is refused, because then nothing says which one the
    schedule was built from, and the schedule is the whole difference between
    a two-epoch recovery and the first two epochs of a longer one.
    """
    if tokens is not None:
        if epochs is not UNSET and epochs is not None:
            raise ValueError(
                "recover() takes exactly one budget: epochs= for vision "
                "models and encoders, tokens= for decoders. Both were given "
                "(epochs=%r, tokens=%r), which leaves it undefined which one "
                "the schedule was built from." % (epochs, tokens))
        return None, tokens
    if epochs is UNSET:
        return DEFAULT_EPOCHS, None
    if epochs is None:
        raise ValueError(
            "recover() takes exactly one budget and got neither: pass epochs= "
            "for a vision model or an encoder, or tokens= for a decoder.")
    return epochs, None


def max_rise_above_running_min(curve) -> tuple:
    """The largest rise above the running minimum, and the step it peaked at.

    This is the statistic that separates a run that blew up and came back from
    one that merely tracked a hard batch: the endpoints of both look alike.
    Returns ``(rise, step)``, with ``(0.0, None)`` for a curve that never rises.
    """
    best_rise, best_step, running = 0.0, None, None
    for i, v in enumerate(curve):
        v = float(v)
        if running is None or v < running:
            running = v
        rise = v - running
        if rise > best_rise:
            best_rise, best_step = rise, i
    return best_rise, best_step


# ----------------------------------------------------------------------- masks
def capture_sparsity_masks(model, params=None) -> dict:
    """``{parameter name: bool tensor}`` of the currently non-zero weights.

    Only 2-D weights with a zero anywhere are captured: a dense model has no
    mask, which is why ``preserve_sparsity=True`` is a no-op on a structurally
    sliced model rather than an error.
    """
    masks = {}
    for name, p in model.named_parameters():
        if params is not None and name not in params:
            continue
        if p.dim() < 2:
            continue
        nz = p.data != 0
        if bool(nz.all()):
            continue
        masks[name] = nz.clone()
    return masks


def _mask_stats(model, masks: dict) -> dict:
    """Zero fractions over the masked parameters, and the escaped-zero count."""
    total = zeros = escaped = 0
    for name, p in model.named_parameters():
        m = masks.get(name)
        if m is None:
            continue
        total += m.numel()
        zeros += int((p.data == 0).sum())
        escaped += int((p.data[~m] != 0).sum())
    return {"n_masked_params": len(masks), "n_weights": total,
            "zero_fraction": (zeros / total) if total else 0.0,
            "escaped_zeros": escaped}


# ------------------------------------------------------------------- schedules
def _warmup_cosine(total_steps: int, warmup_ratio: float):
    warmup = max(1, int(warmup_ratio * total_steps))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    return factor, warmup


#: The harness's OneCycleLR settings, which the published decoder cells ran:
#: start at ``max_lr / 25``, cosine up to ``max_lr`` over ``pct_start`` of the
#: run, cosine down to ``max_lr / 25 / 1e4``.
ONE_CYCLE_DIV_FACTOR = 25.0
ONE_CYCLE_FINAL_DIV_FACTOR = 1e4


def _cos_anneal(start: float, end: float, pct: float) -> float:
    """torch's ``OneCycleLR._annealing_cos``, including its lack of clamping."""
    return end + (start - end) / 2 * (math.cos(math.pi * pct) + 1)


def _one_cycle(total_steps: int, pct_start: float):
    """``OneCycleLR``'s schedule as a factor over ``max_lr``.

    Reproduced rather than delegated for one reason: ``OneCycleLR`` divides by
    zero whenever ``pct_start * total_steps`` is exactly 1, which a unit test
    on a tiny fixture hits immediately, and a schedule that cannot be exercised
    on the tiny fixture cannot be tested (cardinal rule 11). Everything else
    follows torch exactly, because **paper mode has to reproduce the schedule
    the archived numbers were measured under**: the up phase ends at the float
    ``pct_start * total_steps - 1``, the within-phase percentage is not
    clamped, and the anneal is torch's own. ``tests/test_recovery_schedules.py``
    steps the two side by side at the campaign's real step counts and requires
    agreement to 1e-12 relative.

    Returns ``(factor, peak_step)``.
    """
    low = 1.0 / ONE_CYCLE_DIV_FACTOR
    final = low / ONE_CYCLE_FINAL_DIV_FACTOR
    up_end = float(pct_start * total_steps) - 1.0
    down_end = float(total_steps - 1)

    def factor(step: int) -> float:
        step = float(step)
        if step <= up_end:
            # start_step is 0.0 in the up phase, so the span is up_end itself.
            pct = (step / up_end) if up_end else 1.0
            return _cos_anneal(low, 1.0, pct)
        span = down_end - up_end
        pct = ((step - up_end) / span) if span else 1.0
        return _cos_anneal(1.0, final, pct)

    return factor, max(0, int(up_end))


#: The classifier's learning rate, as a multiple of the backbone's, in the
#: recipe every published vision recovery figure was measured under:
#: ``run_sal_qat_prototype.make_optimizer`` runs ``LR_HEAD`` 1e-3 against
#: ``LR_BACKBONE`` 5e-5. The default shipped as 10.0 for one release cycle on
#: the strength of a write-up that said "10x on the classifier", which the
#: release gate then caught: the archive is 20x, and a default traced to a
#: measurement has to match the measurement.
ARCHIVED_HEAD_LR_MULTIPLIER = 20.0


def _param_groups(model, lr: float, head_lr_multiplier: float) -> list:
    head, body = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (head if name.split(".")[0] in HEAD_PREFIXES else body).append(p)
    groups = [{"params": body, "lr": lr}]
    if head:
        groups.append({"params": head, "lr": lr * head_lr_multiplier})
    return groups


#: What the campaign's own runs used, and what a figure is comparable with.
ARCHIVED_AMP = "bfloat16 autocast on MI250X (scoring: float16 autocast)"


def bf16_supported(device_type: str) -> bool:
    """Does this device do bfloat16 autocast? Probed, never assumed."""
    if device_type == "cuda":
        try:
            return bool(torch.cuda.is_available()
                        and torch.cuda.is_bf16_supported())
        except (AssertionError, RuntimeError):      # no driver, no device
            return False
    return device_type == "cpu"     # torch has CPU bf16, see select_precision


def select_precision(device_type: str, requested=None, *, supports_bf16=None):
    """``(amp_dtype, needs_scaler, note)`` for this device and this request.

    ``requested`` is ``None`` for no autocast at all, ``"auto"`` to take the
    best this device has, or an explicit dtype, which is a **pin**:

    * a pin the device can honour is honoured;
    * a pin of bfloat16 on an accelerator without bfloat16 **raises**, because
      the only reason to pin it is to reproduce a published cell and a silent
      substitution would make the run something else;
    * a pin on a CPU falls back to fp32 with a note, since nobody reproduces a
      published accelerator figure on a CPU and CPU autocast is a third dtype
      policy rather than a cheaper version of the first two.

    ``supports_bf16`` overrides the probe, which is what makes every branch
    here testable on a machine with no accelerator at all.
    """
    probe = (bf16_supported(device_type) if supports_bf16 is None
             else bool(supports_bf16))
    if requested is None:
        return None, False, "fp32, no autocast"

    if isinstance(requested, str) and requested.lower() == "auto":
        if device_type == "cpu":
            return (None, False,
                    "fp32 on a CPU: CPU autocast is a different dtype policy "
                    "from the one the archived runs used (%s)" % ARCHIVED_AMP)
        if probe:
            return torch.bfloat16, False, "bfloat16 autocast, as the archive"
        return (torch.float16, True,
                "float16 autocast with a GradScaler: this device has no "
                "bfloat16, and the archived figures were measured under %s"
                % ARCHIVED_AMP)

    dtype = (getattr(torch, requested.replace("torch.", ""))
             if isinstance(requested, str) else requested)
    if device_type == "cpu":
        return (None, False,
                "fp32 on a CPU: %s was pinned, and CPU autocast is a "
                "different dtype policy from the archived %s"
                % (dtype, ARCHIVED_AMP))
    if dtype is torch.bfloat16 and not probe:
        raise RecoveryError(
            "bfloat16 autocast was pinned and %s does not support it. A pin "
            "is for reproducing a published cell, so it is refused rather "
            "than substituted: pass amp_dtype='auto' to take float16 with a "
            "GradScaler instead, and do not call the result a reproduction."
            % device_type)
    needs_scaler = dtype is torch.float16
    return (dtype, needs_scaler,
            "%s autocast%s, pinned" % (str(dtype).replace("torch.", ""),
                                       " with a GradScaler" if needs_scaler
                                       else ""))


#: The pre-clip gradient norm past which a recovery stops rather than clips.
#: Measured, not chosen: a probe on Qwen2.5-1.5B (job 23937845) ran the same
#: 15 steps on the same batches under four attention/precision combinations
#: and found healthy maxima of **498.7** (eager attention, bfloat16 autocast)
#: and **610.4** (SDPA, fp32), with medians of 38 and 33 -- the same band the
#: campaign's GPT-2 note quotes for eager, "15-140". The failing combination,
#: SDPA under bfloat16 autocast, reached **6.93e14** on every one of its 15
#: steps.
#:
#: So 1e4 sits about twenty times above the worst healthy observation and ten
#: orders of magnitude below the failure. A gradient in between is not a
#: large gradient, it is a different phenomenon: clipping it to 1.0 divides
#: every parameter's step by about 1e14, and the run reports a loss curve
#: that moves and a model that has not learned.
#: **The largest gradient norm observed on a run that verifiably learned**,
#: by a pre-registered margin (evaluation loss after training lower than
#: before). A 7B decoder with 25-50% of its FFN neurons masked peaks here
#: while recovering 4.2 to 9.2 nats; a 1.5B decoder with 50% of its heads
#: masked peaks at 3496.7. Both are ABOVE the 498.7 and 610.4 the old bound
#: of 1e4 was derived from, which were measured on a dense 1.5B decoder over
#: fifteen steps and do not cover the pruned-large-model case.
GRADIENT_NORM_OBSERVED_HEALTHY_MAX = 7.993e3

#: **The mildest gradient norm observed on a run that learned nothing.** The
#: B3 pilot's arms B and C each ran 1221 steps between 1e14 and 1e15 and both
#: reported a loss curve that moved over a model that had not changed; SDPA
#: under bfloat16 autocast on MI250X reached 6.93e14 on every one of its 15
#: steps.
GRADIENT_NORM_OBSERVED_EXPLOSION_MIN = 6.93e14

#: The stop, and it is placed in the gap rather than beside one edge of it.
#: The two measured populations are **eleven orders of magnitude apart** with
#: nothing in between, so a bound can have several orders of margin on each
#: side: 1e10 sits about **1.3e6 above** the worst healthy observation and
#: about **7e4 below** the mildest explosion. The old 1e4 had a factor of
#: twenty of margin on one side and ten orders on the other, which is why it
#: refused two thirds of one sweep of runs that would have succeeded.
#:
#: Past this, recovery raises. Between
#: :data:`GRADIENT_NORM_OBSERVED_HEALTHY_MAX` and here nothing has been
#: observed in either direction, so recovery **reports and continues**:
#: replacing one premature stop with another would not help the user whose
#: large pruned model recovers fine, and a silent pass would not help the one
#: whose does not. The non-finite case is separate and is an unconditional
#: stop at any bound.
GRADIENT_NORM_BOUND = 1.0e10

#: Logged once per run when a norm lands in the unobserved interval.
GRADIENT_NORM_UNOBSERVED = (
    "the gradient norm at step %d is %.4g. That is above the largest norm "
    "this project has observed on a run that verifiably learned (%.4g) and "
    "far below the mildest it has observed on a run that learned nothing "
    "(%.4g), so nothing is known about this interval in either direction. "
    "This is a REPORT and the run continues: a stop here would refuse runs "
    "that succeed, which is what the previous bound of 1e4 did. Read "
    "grad_norm_max and the loss curve in the result, and confirm the model "
    "learned rather than assuming it from the curve.")


def describe_attention(model) -> dict:
    """The model's attention implementation and type, for the message.

    A guard that says "your gradients exploded" without saying under which
    attention implementation sends the reader back to the experiment that
    produced it. Both facts are available, and neither is obvious at the call
    site: `attn_implementation` is usually chosen by `from_pretrained`'s
    default rather than by the caller.
    """
    cfg = getattr(model, "config", None)
    attn = (getattr(cfg, "_attn_implementation", None)
            or getattr(cfg, "attn_implementation", None)
            or "unknown (the model's config does not say)")
    return {"attn_implementation": attn,
            "model_type": getattr(cfg, "model_type", None)}


def check_gradient_norm(norm: float, step: int, model, amp_dtype,
                        bound: float = GRADIENT_NORM_BOUND,
                        healthy_max: float = GRADIENT_NORM_OBSERVED_HEALTHY_MAX,
                        on_unobserved=None) -> None:
    """Stop on the FIRST absurd pre-clip gradient norm.

    Not on a summary at the end. `recover_model` has always recorded
    `grad_norm_max` and nothing read it: the B3 pilot's arms B and C each ran
    1221 steps between 1e14 and 1e15, every step past this bound, and both
    reported a loss curve that moved and a model that had not changed -- arm
    B's accuracy after 10M tokens of fine-tuning was 52.97% against the
    untrained model's 53.23%. A guard that reports after the run has already
    spent the budget it was meant to protect.

    The non-finite case is separate and was never covered at all:
    `recover_model` raises on a non-finite LOSS, and a finite loss with an
    infinite gradient passes that check untouched.
    """
    finite = (norm == norm) and norm not in (float("inf"), float("-inf"))
    if finite and abs(norm) <= bound:
        if abs(norm) > healthy_max and on_unobserved is not None:
            # Reported, not raised. The interval between the worst healthy
            # observation and the bound is one nothing has been measured in,
            # and a stop there is a guess dressed as a guard.
            on_unobserved(step, float(norm))
        return

    info = describe_attention(model)
    if not finite:
        what = "is not finite"
        factor = "a very large factor"
    else:
        what = "is %.4g, past the %.4g bound" % (norm, bound)
        factor = "1/%.4g" % norm if norm else "a very large factor"

    nl = chr(10)
    lines = [
        "the gradient norm at step %d %s, BEFORE clipping." % (step, what),
        "Clipping it would scale every parameter's step by about %s, and the "
        "run would report a loss curve that moves and a model that has not "
        "learned." % factor,
        "attention implementation: %r; autocast: %s; model_type: %r."
        % (info["attn_implementation"], amp_dtype, info["model_type"]),
        "On AMD MI250X this is measured to happen with SDPA attention under "
        "bfloat16 autocast: the same model and the same batches reach 6.93e14 "
        "that way, against 498.7 with eager attention at the same precision "
        "and 610.4 with SDPA in fp32.",
        "Load the model with attn_implementation=\"eager\", or drop the "
        "autocast. Eager costs about 6 GiB more on a 1.5B model.",
        "The bound is %.4g and sits in the gap between the two measured "
        "populations: every norm observed on a run that verifiably learned "
        "is at or below %.4g, and every one observed on a run that learned "
        "nothing is at or above %.4g. A norm past the bound is on the wrong "
        "side of eleven orders of magnitude of empty space."
        % (bound, healthy_max, GRADIENT_NORM_OBSERVED_EXPLOSION_MIN),
        "If this model genuinely has gradients this large, pass a larger "
        "grad_norm_bound= knowingly. CompressionPipeline.recover() forwards "
        "it as of v0.8.0.",
    ]
    raise RecoveryError(nl.join(lines))

# ------------------------------------------------- the attention implementation
#: What ``attention_policy`` selects.
ATTENTION_POLICIES = ("select_or_refuse", "refuse", "off")

#: Attention implementations that are not eager and are therefore subject to
#: the measured failure. ``None`` and ``"unknown"`` are included because
#: `from_pretrained` picks SDPA by default where it is available, so "the
#: config does not say" is not "eager".
_NOT_EAGER = ("sdpa", "flash_attention_2", "unknown", None)


def on_rocm() -> bool:
    """Is this a ROCm build of torch? Probed, never assumed.

    The failure this guards is measured on AMD MI250X under ROCm 6.2. ViT
    and DINOv2 train correctly under SDPA on the same hardware and GPT-2 and
    Qwen2.5 do not, so the implementation is one term of the combination and
    the vendor is another; neither alone is the condition.
    """
    return bool(getattr(torch.version, "hip", None))


def unsafe_attention(info: dict, amp_dtype, device_type: str):
    """A one-line reason this combination is unsafe, or ``None``.

    The measured combination is **a non-eager attention implementation,
    under autocast, on a ROCm accelerator**. There it returns *finite
    logits* with corrupted gradients: norms of 7.7e13, 3.6e18 and inf inside
    the first forty steps against 15 to 140 under eager on the same batches,
    `clip_grad_norm_` then scaling every step by 1/inf = 0, and three arms
    that reported the SST-2 majority class with `losses [nan, nan]`. Because
    only the backward is affected, a forward-only check passes: masking was
    separately verified to move the logits by 4.2 with every head off.
    """
    attn = info.get("attn_implementation")
    short = str(attn).split(" ")[0] if attn is not None else None
    if short not in _NOT_EAGER and attn not in _NOT_EAGER:
        return None
    if amp_dtype is None or device_type == "cpu":
        return None
    if not on_rocm():
        return None
    return ("attn_implementation=%r under %s autocast on a ROCm "
            "accelerator. Measured on MI250X: finite logits with corrupted "
            "gradients, norms of 7.7e13 to inf against 15 to 140 under "
            "eager on the same batches, clip_grad_norm_ then scaling every "
            "step by 1/inf = 0, a loss that goes NaN, and three arms that "
            "reported the majority class. Only the backward is affected, so "
            "a forward-only check passes." % (attn, amp_dtype))


def ensure_safe_attention(model, amp_dtype, device_type: str,
                          policy: str = "select_or_refuse") -> dict:
    """Select eager where SDPA is unsafe, or refuse. Never claim either.

    ``"select_or_refuse"`` asks the model to switch, then **re-reads the
    config and refuses if the switch did not take**. Transformers has moved
    this knob more than once, so a call that returns without raising is not
    evidence that the implementation changed; reading it back is.

    ``"refuse"`` does not try to switch. ``"off"`` does not look, and is for
    a caller who knows the combination is safe on their hardware and wants
    it recorded that they said so.
    """
    if policy not in ATTENTION_POLICIES:
        raise ValueError("attention_policy must be one of %s, got %r"
                         % (ATTENTION_POLICIES, policy))
    info = describe_attention(model)
    rec = {"policy": policy, "as_loaded": info["attn_implementation"],
           "model_type": info["model_type"], "rocm": on_rocm(),
           "unsafe": None, "switched": False}
    if policy == "off":
        rec["note"] = ("not checked: attention_policy='off'. The caller "
                       "takes the combination on themselves")
        return rec

    why = unsafe_attention(info, amp_dtype, device_type)
    rec["unsafe"] = why
    if why is None:
        return rec

    if policy == "select_or_refuse":
        setter = getattr(model, "set_attn_implementation", None)
        if callable(setter):
            try:
                setter("eager")
            except Exception as e:                       # noqa: BLE001
                rec["switch_error"] = repr(e)
        else:
            cfg = getattr(model, "config", None)
            if cfg is not None:
                try:
                    cfg._attn_implementation = "eager"
                except Exception as e:                   # noqa: BLE001
                    rec["switch_error"] = repr(e)
        # Read it back. A setter that returned is not a switch that happened.
        after = describe_attention(model)
        rec["after"] = after["attn_implementation"]
        if str(after["attn_implementation"]).startswith("eager"):
            rec["switched"] = True
            logger.warning(
                "recovery selected attn_implementation='eager': %s Eager "
                "costs about 6 GiB more on a 1.5B model.", why)
            return rec

    raise RecoveryError(chr(10).join([
        "this model cannot be recovered safely as loaded: " + str(why),
        ("The package tried to select eager and the model's config still "
         "reads %r, so the switch is not claimed."
         % (rec.get("after", info["attn_implementation"]),)
         if policy == "select_or_refuse" else
         "attention_policy='refuse', so no switch was attempted."),
        "Load the model with attn_implementation=\"eager\", or drop the "
        "autocast (amp_dtype=None). Eager costs about 6 GiB more on a 1.5B "
        "model, which is the price of a gradient that is the gradient.",
        "Pass attention_policy='off' to proceed knowingly; it is recorded.",
    ]))


# ----------------------------------------------------- the clip, and sharding
def sharded(model) -> dict:
    """Whether this model's parameters live on more than one device.

    Two shapes are detected, because two eras of PyTorch produce them: an
    ``FSDP``-wrapped module, which carries its own ``clip_grad_norm_``, and a
    module whose parameters are ``DTensor``s, which is what the per-parameter
    APIs produce. Both make ``torch.nn.utils.clip_grad_norm_`` wrong in the
    same way.
    """
    out = {"sharded": False, "how": None, "has_module_clip": False}
    if model is None:
        return out
    if callable(getattr(model, "clip_grad_norm_", None)):
        out.update(sharded=True, how="the module exposes clip_grad_norm_, "
                                     "which is what FSDP does",
                   has_module_clip=True)
        return out
    try:
        from torch.distributed.tensor import DTensor
    except Exception:                                    # noqa: BLE001
        DTensor = None
    if DTensor is not None:
        for p in model.parameters():
            if isinstance(p, DTensor) or isinstance(getattr(p, "data", None),
                                                    DTensor):
                out.update(sharded=True,
                           how="at least one parameter is a DTensor")
                return out
    return out


SHARDED_CLIP_REFUSAL = (
    "this model's parameters are sharded across devices (%s) and recovery "
    "will not clip them with the single-device helper. Each rank holds only "
    "a slice of every gradient, so torch.nn.utils.clip_grad_norm_ computes "
    "that slice's norm rather than the model's, and each rank then scales "
    "its own slice by its own factor: the resulting step is not clipped, it "
    "is scaled unevenly by how the parameters happened to be divided. "
    "Nothing raises and the reported norm looks reasonable, which is why "
    "this refuses instead. No published figure in this project is affected, "
    "because every one of them is single-device. Pass max_grad_norm=None to "
    "run unclipped, or wrap the model in something that exposes "
    "clip_grad_norm_ so the norm is reduced across devices first.")


def clip_for(model, params, max_grad_norm) -> float:
    """Clip, by the method that is correct for how this model is laid out."""
    bound = max_grad_norm if max_grad_norm else float("inf")
    sh = sharded(model)
    if not sh["sharded"]:
        return float(torch.nn.utils.clip_grad_norm_(params, bound))
    if sh["has_module_clip"]:
        # The model's own method reduces the norm across devices first,
        # which is what PyTorch's sharded wrapper documents and says to
        # prefer under any sharded strategy.
        return float(model.clip_grad_norm_(bound))
    if max_grad_norm:
        raise RecoveryError(SHARDED_CLIP_REFUSAL % (sh["how"],))
    # Unclipped was asked for, so there is nothing to get wrong; the norm is
    # still measured, and a DTensor norm reduces across the mesh itself.
    return float(torch.nn.utils.clip_grad_norm_(params, float("inf")))


def backward_and_clip(loss, params, max_grad_norm, optimizer, scaler=None,
                      model=None):
    """One backward, one clip, one step, in the order that keeps the log true.

    With a scaler the gradients must be **unscaled before** they are clipped
    or measured, or the logged norm is the loss scale rather than the
    gradient. Returns the norm before clipping, which is what the result
    records.

    ``model`` is how the clip knows whether the parameters are sharded. It
    is optional so that an existing caller keeps working, and a caller that
    omits it gets the single-device clip, which is correct for a
    single-device model and is every model this project has measured.
    """
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    norm = clip_for(model, params, max_grad_norm)
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
    return float(norm)


# ------------------------------------------- M9: the checkpointing contract
CHECKPOINTING_SILENT_FAILURE = (
    "after the first optimizer step every trainable parameter's gradient is "
    "exactly 0.0, so this run would train nothing and report a loss curve "
    "that moves. Measured: 1220 steps across two pilots did exactly that. "
    "The usual cause is gradient checkpointing on a model whose base is "
    "frozen: the checkpointed block's input does not require grad, so the "
    "recomputed graph is detached and no gradient reaches the parameters "
    "behind it. The two halves of the contract are non-reentrant "
    "checkpointing (gradient_checkpointing_enable(gradient_checkpointing_"
    "kwargs={'use_reentrant': False})) and enable_input_require_grads(), "
    "and recover(grad_checkpointing=True) applies both. If you enabled "
    "checkpointing yourself, apply both or let recover() do it.")


def prepare_gradient_checkpointing(model) -> dict:
    """Enable checkpointing with BOTH halves of its contract, and say so.

    The second half is the one callers miss, and missing it is silent: with
    a frozen base and reentrant checkpointing the gradient is exactly 0.0
    and the loss curve still moves, because the loss is computed from a
    forward that works.
    """
    rec = {"requested": True, "checkpointing_enabled": False,
           "use_reentrant": False, "input_require_grads": False}
    enable = getattr(model, "gradient_checkpointing_enable", None)
    if not callable(enable):
        raise RecoveryError(
            "recover(grad_checkpointing=True) needs a model with "
            "gradient_checkpointing_enable(), which is what transformers "
            "models have. This model has none, so checkpointing cannot be "
            "turned on and is not silently skipped.")
    try:
        enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        # An older signature. Reentrant checkpointing is the half that makes
        # the failure silent, so it is reported rather than accepted.
        enable()
        rec["use_reentrant"] = None
        rec["note"] = ("this model's gradient_checkpointing_enable() does "
                       "not take gradient_checkpointing_kwargs, so whether "
                       "the reentrant path is in use is not known from here")
    rec["checkpointing_enabled"] = True
    frozen = any(not p.requires_grad for p in model.parameters())
    req = getattr(model, "enable_input_require_grads", None)
    if callable(req):
        req()
        rec["input_require_grads"] = True
    elif frozen:
        raise RecoveryError(
            "this model has frozen parameters and gradient checkpointing "
            "was asked for, but it has no enable_input_require_grads(). "
            "Without it the checkpointed block's input does not require "
            "grad, the recomputed graph is detached, and the run trains "
            "nothing while reporting a loss curve that moves. " +
            CHECKPOINTING_SILENT_FAILURE)
    rec["frozen_parameters_present"] = frozen
    return rec


def check_gradients_reach_parameters(params, step: int) -> None:
    """Raise when nothing got a gradient. Called once, after the first step.

    Cheap -- one pass over the gradients that already exist -- and it is the
    only check that can tell "the loss moved" from "the model learned".
    """
    seen = False
    for p in params:
        g = p.grad
        if g is None:
            continue
        seen = True
        if float(g.detach().abs().sum()) != 0.0:
            return
    if not seen:
        raise RecoveryError(
            "after the optimizer step at step %d not one trainable "
            "parameter has a gradient at all. " % step
            + CHECKPOINTING_SILENT_FAILURE)
    raise RecoveryError("at step %d: " % step + CHECKPOINTING_SILENT_FAILURE)


def autocast_for(device_type: str, amp_dtype):
    """The autocast context a run should use, or a null one.

    Off on CPU whatever is asked for: the archived runs autocast on an
    accelerator, and CPU autocast is a different dtype policy, so honouring
    the flag there would quietly measure a third thing. Returned rather than
    entered inline so that the choice is testable without the accelerator.
    """
    if amp_dtype is None or device_type == "cpu":
        return contextlib.nullcontext()
    if isinstance(amp_dtype, str):
        amp_dtype = getattr(torch, amp_dtype.replace("torch.", ""))
    return torch.autocast(device_type, dtype=amp_dtype)


def _is_indexable(dataset) -> bool:
    """Can a pass be taken in an arbitrary order without materialising it?"""
    if isinstance(dataset, torch.Tensor):
        return False
    try:
        return (hasattr(dataset, "__getitem__") and len(dataset) > 0
                and hasattr(dataset, "__iter__"))
    except TypeError:
        return False


def passes(dataset, batch_size: int, shuffle, seed: int) -> tuple:
    """``(pass factory, label)``: how each epoch walks the data, and in what order.

    The factory takes the epoch number, so every epoch gets its own
    permutation from the same base seed: a single permutation reused for two
    epochs is one epoch's order twice, which is not what shuffling means.
    """
    from sal.fi import _iter_data

    if not shuffle:
        return (lambda epoch=0: _iter_data(dataset, batch_size)), "off"

    if _is_indexable(dataset):
        def factory(epoch=0):
            g = torch.Generator().manual_seed(int(seed) + int(epoch))
            order = torch.randperm(len(dataset), generator=g).tolist()
            return (dataset[i] for i in order)
        return factory, "seeded permutation of the batches"

    if not hasattr(dataset, "__iter__"):
        def factory(epoch=0):
            from torch.utils.data import DataLoader
            g = torch.Generator().manual_seed(int(seed) + int(epoch))
            return iter(DataLoader(dataset, batch_size=batch_size,
                                   shuffle=True, generator=g))
        return factory, "seeded DataLoader shuffle of the samples"

    # Only iterable: shuffling it here would mean holding a pass in memory,
    # which is the thing that OOM-killed the first real recovery. The order
    # is the dataset's own, and the record says so instead of implying that
    # this stage shuffled it.
    return (lambda epoch=0: _iter_data(dataset, batch_size)), "dataset's own"


SEED_DEAD = (
    "seed=%d and seed=%d produce the BYTE-IDENTICAL visitation order over "
    "this dataset of %d item(s), so the seed does not reach data sampling "
    "and every 'seed' of this run is the same run. Measured: one campaign "
    "produced 55 bit-identical cells over ten seeds this way, and the "
    "spread it reported was a spread of nothing. A sampler is ignoring its "
    "generator. Pass shuffle=False if a fixed order is what you want, which "
    "is recorded as such and is how a published run that walked its data "
    "in order is reproduced.")

#: A dataset of fewer than two items has no order to vary, so two seeds walk
#: it identically for a reason that is **arithmetic rather than a defect**.
#: Reported, not raised: accusing a sampler of ignoring its generator when
#: the real cause is that there is one batch is a guard that cries wolf, and
#: the first thing a user does with one of those is turn it off. The first
#: version of this check did exactly that, and four tests of unrelated
#: behaviour began failing with a sampler accusation.
SEED_NOTHING_TO_VARY = (
    "the dataset has %d item(s), so there is no order to vary and every "
    "seed walks it identically. That is arithmetic, not a sampler ignoring "
    "its generator, so it is recorded rather than raised. Every 'seed' of a "
    "sweep over this dataset is nevertheless the same run as far as the "
    "data order goes.")


def sampling_order_digest(dataset, shuffle, seed):
    """SHA-256 of the first epoch's visitation order, or ``None``.

    Indices only, never data: on ImageNet-1k at batch 64 a single epoch of
    batches is 770 GB, and the point of this check is that it costs nothing.
    ``None`` means the order does not depend on the seed **by construction**
    -- ``shuffle=False``, or a dataset that is only iterable -- which is a
    different thing from a seed that was supposed to reach sampling and did
    not, and the record keeps them apart.
    """
    import hashlib

    if not shuffle:
        return None
    g = torch.Generator().manual_seed(int(seed))
    if _is_indexable(dataset):
        order = torch.randperm(len(dataset), generator=g).tolist()
    elif not hasattr(dataset, "__iter__"):
        from torch.utils.data import RandomSampler
        order = list(RandomSampler(dataset, generator=g))
    else:
        return None
    return hashlib.sha256(repr(order).encode("utf-8")).hexdigest()


def check_seed_reaches_sampling(dataset, shuffle, seed) -> dict:
    """Raise when two seeds walk the data identically. Free, and it executes.

    Compared against ``seed + 1`` rather than against a stored digest,
    because what is being asserted is that the seed is a live input to this
    dataset and this sampler, here, now.
    """
    here = sampling_order_digest(dataset, shuffle, seed)
    if here is None:
        return {"order_digest": None, "seed_reaches_sampling": None,
                "why": ("the visitation order does not depend on the seed by "
                        "construction: shuffle is off, or the dataset is "
                        "only iterable and keeps its own order")}
    try:
        n = len(dataset)
    except TypeError:
        n = None
    if n is not None and n < 2:
        return {"order_digest": here, "seed_reaches_sampling": False,
                "items": n, "why": SEED_NOTHING_TO_VARY % (n,)}
    other = sampling_order_digest(dataset, shuffle, int(seed) + 1)
    if here == other:
        raise RecoveryError(SEED_DEAD % (int(seed), int(seed) + 1,
                                         n if n is not None else -1))
    return {"order_digest": here, "seed_reaches_sampling": True,
            "items": n,
            "why": "seed=%d and seed=%d walk the data differently"
                   % (int(seed), int(seed) + 1)}


def _steps_per_epoch(dataset, batch_size, fresh) -> tuple:
    """``(batches per epoch, the first batch)``, without keeping the rest.

    The schedule needs the total step count before the first step, so the
    length has to be known up front. A dataset that knows its own length says
    so; one that does not is walked once by a loop that keeps only the first
    batch, which costs a pass over the data and no memory.

    What is never done here is ``list()``. It was, and it is harmless on the
    tiny fixture where a dataset is already a list of four dicts: on
    ImageNet-1k at batch 64 each batch is 38.5 MB, so one epoch is 770 GB, and
    the first real recovery was OOM-killed at 62.7 GB of a 60 GB limit
    fourteen minutes in, after probe and the one-shot score had already run.
    """
    n = None
    try:
        n = len(dataset)
    except TypeError:
        pass
    first = next(iter(fresh()), None)
    if first is None:
        return 0, None
    if n is not None:
        # An iterable OF BATCHES reports its batch count; a dataset of samples
        # reports samples, and _iter_data wraps those in a DataLoader.
        if isinstance(first, dict) or isinstance(first, (list, tuple)):
            yields_batches = not isinstance(dataset, torch.Tensor)
        else:
            yields_batches = False
        if yields_batches and hasattr(dataset, "__iter__"):
            return n, first
        return max(1, math.ceil(n / batch_size)), first
    count = 0
    for _ in fresh():
        count += 1
    return count, first


def _tokens_in(batch) -> int:
    if isinstance(batch, dict):
        for key in ("input_ids", "pixel_values", "inputs_embeds"):
            if key in batch:
                return int(batch[key].numel() if key == "input_ids"
                           else batch[key].shape[0])
        first = next(iter(batch.values()))
        return int(first.shape[0])
    return int(batch.shape[0])


# ------------------------------------------------------------------- the stage
def recover_model(model, train_dataset, *,
                  domain: str,
                  epochs=UNSET,
                  tokens: Optional[int] = None,
                  lr: Optional[float] = None,
                  recipe: Optional[str] = None,
                  head_lr_multiplier: float = ARCHIVED_HEAD_LR_MULTIPLIER,
                  weight_decay: float = 0.05,
                  batch_size: int = 8,
                  max_grad_norm: Optional[float] = 1.0,
                  grad_norm_bound: float = GRADIENT_NORM_BOUND,
                  schedule: str = "warmup_cosine",
                  warmup_ratio: float = 0.05,
                  max_lr: Optional[float] = None,
                  pct_start: float = 0.10,
                  preserve_sparsity: bool = True,
                  masks: Optional[dict] = None,
                  enforce_masks: bool = True,
                  amp_dtype=None,
                  attention_policy: str = "select_or_refuse",
                  grad_checkpointing: bool = False,
                  check_seed: bool = True,
                  shuffle: bool = True,
                  seed: int = 0,
                  device=None,
                  optimizer=None) -> dict:
    """Fine-tune a compressed model and return everything the run measured.

    ``domain`` is required and has no default: it names the domain the
    recovery data comes from and is recorded with the result. A corpus from
    outside the evaluation domain can cost more than the pruning it repairs,
    so there is no silent default. Pass ``"generic"`` to proceed knowingly,
    which warns with the measured reason.

    ``epochs`` and ``tokens`` are mutually exclusive: a decoder's budget is a
    token count, and epochs over a corpus shard is not a unit that transfers
    between scales.

    ``head_lr_multiplier`` is **20.0**, the archived vision recipe's ratio of
    ``LR_HEAD`` to ``LR_BACKBONE``, and it applies to parameters whose top
    level name is one of :data:`HEAD_PREFIXES`. A model with tied embeddings
    has no such parameter and gets one group: OPT's ``lm_head`` is its
    embedding, so ``named_parameters()`` never yields it and the decoder cells
    train at a single rate, which is also what their archived recipe did.

    ``shuffle`` is **on by default** and reshuffles every epoch from
    ``seed + epoch``, because a recovery that walks its data in one fixed
    order is a different run from one that does not, and the measured vision
    recipe shuffles. Nothing is materialised to do it: an indexable dataset is
    visited through a seeded permutation, a torch ``Dataset`` gets a
    ``DataLoader`` with its own generator, and a dataset that is only iterable
    keeps its own order, which the result records as ``order`` rather than
    leaving the caller to assume. Pass ``shuffle=False`` to reproduce a
    published run that went through its data in order, as the decoder cells
    did.

    ``amp_dtype`` is ``None`` for no autocast, ``"auto"`` to take the best
    precision the device has, or an explicit dtype, which is a pin. Every
    recovery in the campaign ran under **bfloat16** autocast and every score
    under **float16** autocast, which are different and were both written up
    as "autocast bfloat16" until the pre-report audit, so ``"auto"`` prefers
    bfloat16 and falls back to float16 with a GradScaler where the device has
    no bfloat16, or to fp32 on a CPU. Whatever runs is warned about in one
    line and recorded in the result, because a run at a different precision
    from the archived one is not comparable with it. A pinned bfloat16 on an
    accelerator without bfloat16 raises rather than substituting: see
    :func:`select_precision`.

    ``lr`` has **no default**, and that is the v0.8.0 fix rather than an
    omission: it defaulted to ``5e-5``, the archived *vision* backbone rate,
    for every model at every scale, and on a 7B decoder that rate drove a
    recovery from 2.19 to 6.79 nats mid-run where the same recipe at 1e-5
    trained normally. Pass ``lr=`` or name a measured ``recipe=``:
    ``"decoder_1_over_width"`` computes it from this model's own width
    (1.0e-5 at hidden 1536, the only width a probe validated, scaled by
    ``1536/hidden``) and ``"vision_archived"`` is the flat 5.0e-5 with the
    head at 20x. Omit both and the error names what each would have given
    for this model. Whichever route is taken, the rate, the recipe, the
    width and **whether a probe validated it at that width** go into the
    record.

    ``grad_norm_bound`` is **1e10** as of v0.8.0 and was 1e4. The two
    measured populations are eleven orders of magnitude apart, so the bound
    sits in the gap: past it recovery raises, between the worst healthy
    observation (7993) and it recovery **reports and continues**, and a
    non-finite norm is an unconditional stop at any bound. The old value had
    a factor of twenty of margin on one side and refused two thirds of one
    sweep of runs that would have succeeded.

    ``attention_policy`` is ``"select_or_refuse"``: on a ROCm accelerator
    under autocast with a non-eager attention implementation, recovery asks
    the model to switch to eager, **re-reads the config, and refuses if the
    switch did not take**. That combination is measured to return finite
    logits with corrupted gradients, so a forward-only check passes and the
    run reports the majority class. ``"off"`` proceeds and records that the
    caller said so.

    ``grad_checkpointing=True`` applies **both** halves of the contract --
    non-reentrant checkpointing and ``enable_input_require_grads()`` -- and
    whatever the caller enabled, the first optimizer step is checked for a
    gradient that is exactly zero everywhere, which is what 1220 steps
    across two pilots silently did.

    ``check_seed`` compares this seed's visitation order against the next
    seed's, from indices alone, and raises if they are identical: a seed that
    does not reach data sampling makes every seed of a sweep the same run,
    and one campaign produced 55 bit-identical cells that way.

    ``masks`` may be supplied by the caller (``{parameter name: bool tensor}``
    of the weights to keep non-zero); if it is ``None`` and
    ``preserve_sparsity`` is set, the zero pattern of the model as handed in is
    captured and defended. ``enforce_masks=False`` runs without the gradient
    hook and still measures the drift, which is how the test that the invariant
    is actually enforced can fail honestly.
    """
    from sal.fi import _to_dev

    if not isinstance(domain, str) or not domain.strip():
        raise ValueError(
            "recover_model() needs domain=: a short string naming the domain "
            "the recovery data comes from, which is recorded with the result. "
            "There is no default, because a recovery corpus that does not "
            "match the evaluation domain can cost more than the pruning it "
            "repairs. Pass domain='generic' to proceed knowingly.")
    if domain.strip().lower() == GENERIC_DOMAIN:
        logger.warning(GENERIC_DOMAIN_WARNING)
    epochs, tokens = resolve_budget(epochs, tokens)
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
    if epochs is not None and epochs < 1:
        raise ValueError("epochs must be at least 1")
    if tokens is not None and tokens < 1:
        raise ValueError("tokens must be at least 1")

    lr_rec = resolve_lr(model, lr, recipe)
    lr = lr_rec["lr"]
    logger.info("recovery learning rate %.17g: %s", lr, lr_rec["why"])
    if lr_rec.get("probed") is False:
        logger.warning(
            "recovery learning rate %.17g is DECLARED from the measured "
            "1/width rule and was not validated by a probe at hidden %s. "
            "The probed widths are %s. The record says so.",
            lr, lr_rec["hidden_size"], DECODER_LR_PROBED_WIDTHS)

    device = device or next(model.parameters()).device
    torch.manual_seed(seed)
    seed_rec = (check_seed_reaches_sampling(train_dataset, shuffle, seed)
                if check_seed else
                {"order_digest": None, "seed_reaches_sampling": None,
                 "why": "not checked: check_seed=False"})
    fresh, order_label = passes(train_dataset, batch_size, shuffle, seed)
    steps_per_epoch, first = _steps_per_epoch(train_dataset, batch_size, fresh)
    if not steps_per_epoch:
        raise ValueError("recover() got an empty training dataset")

    if tokens is None:
        total_steps = max(1, steps_per_epoch * epochs)
    else:
        per_batch = max(1, _tokens_in(_to_dev(first, device)))
        total_steps = max(1, math.ceil(tokens / per_batch))
    del first

    if preserve_sparsity and masks is None:
        masks = capture_sparsity_masks(model)
    masks = masks or {}
    by_name = dict(model.named_parameters())
    for name in masks:
        if name not in by_name:
            raise RecoveryError(f"mask names a parameter the model does not have: {name!r}")
    before = _mask_stats(model, masks)

    peak_lr = (max_lr or lr) if schedule == "one_cycle" else lr
    opt = optimizer or torch.optim.AdamW(
        _param_groups(model, peak_lr, head_lr_multiplier), weight_decay=weight_decay)
    if schedule == "one_cycle":
        factor, warmup_steps = _one_cycle(total_steps, pct_start)
    else:
        factor, warmup_steps = _warmup_cosine(total_steps, warmup_ratio)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)

    handles = []
    if masks and enforce_masks:
        for name, m in masks.items():
            p = by_name[name]
            handles.append(p.register_hook(lambda g, m=m: g * m))

    params = [p for p in model.parameters() if p.requires_grad]
    amp_requested = amp_dtype
    amp_dtype, needs_scaler, amp_note = select_precision(device.type, amp_dtype)
    if amp_requested is not None:
        # One line, naming what actually ran. A run that silently used a
        # different precision from the archived one is not comparable with it,
        # and nothing in the output would have said so.
        logger.warning("recovery precision: %s", amp_note)
    # Before the first forward, not after a diverged run: the combination
    # this refuses produces finite logits, so nothing later in the loop can
    # tell it apart from a model that is simply hard to train.
    attn_rec = ensure_safe_attention(model, amp_dtype, device.type,
                                     attention_policy)
    ckpt_rec = (prepare_gradient_checkpointing(model) if grad_checkpointing
                else {"requested": False})
    autocast = autocast_for(device.type, amp_dtype)
    scaler = (torch.amp.GradScaler(device.type) if needs_scaler else None)
    unobserved: list = []

    def _unobserved(st, nm):
        unobserved.append({"step": st, "grad_norm": nm})
        if len(unobserved) == 1:
            logger.warning(GRADIENT_NORM_UNOBSERVED, st, nm,
                           GRADIENT_NORM_OBSERVED_HEALTHY_MAX,
                           GRADIENT_NORM_OBSERVED_EXPLOSION_MIN)
    loss_curve: list = []
    grad_norms: list = []
    lr_curve: list = []
    epoch_losses: list = []
    tokens_seen = 0
    step = 0
    model.to(device).train()
    try:
        done = False
        while not done:
            running, n = 0.0, 0
            for batch in fresh(len(epoch_losses)):
                if step >= total_steps:
                    done = True
                    break
                batch = _to_dev(batch, device)
                tokens_seen += _tokens_in(batch)
                with autocast:
                    out = (model(**batch) if isinstance(batch, dict)
                           else model(batch))
                    loss = out.loss if hasattr(out, "loss") else out
                if loss is None:
                    raise RecoveryError(
                        "the model returned no loss for a recovery batch: the "
                        "batches must carry whatever the model needs to compute "
                        "one (labels, for most architectures)")
                if not torch.isfinite(loss):
                    raise RecoveryError(
                        f"non-finite loss at step {step}: {loss.item()}. A diverged "
                        "run still yields a number and writing it is worse than "
                        "stopping.")
                # clip_grad_norm_ returns the norm BEFORE clipping, so the
                # log is the real gradient and not the clipped one. With no
                # clipping asked for, an infinite bound measures without
                # scaling anything.
                lr_curve.append(float(opt.param_groups[0]["lr"]))
                norm = backward_and_clip(loss, params, max_grad_norm, opt,
                                         scaler, model=model)
                grad_norms.append(norm)
                # On the FIRST offending step, not on a summary at the end.
                check_gradient_norm(norm, step, model, amp_dtype,
                                    grad_norm_bound,
                                    on_unobserved=_unobserved)
                if step == 0:
                    # The one check that can tell "the loss moved" from "the
                    # model learned". Before zero_grad, which is the only
                    # moment the gradients exist to be looked at.
                    check_gradients_reach_parameters(params, step)
                opt.zero_grad(set_to_none=True)
                # Not after the final optimizer step. Both schedules are
                # unclamped past the planned end, exactly as torch's is, where
                # the cosine turns back upward; torch forbids the step outright
                # and this loop simply does not take it.
                if step < total_steps - 1:
                    sched.step()
                loss_curve.append(float(loss.detach()))
                running += loss_curve[-1]
                n += 1
                step += 1
            if n:
                epoch_losses.append(running / n)
            if epochs is not None and len(epoch_losses) >= epochs:
                done = True
            if step >= total_steps:
                done = True
    finally:
        for h in handles:
            h.remove()
        model.eval()

    # Measure BEFORE the re-apply. The re-apply would hide exactly the failure
    # this is here to catch: a run whose zeros were filled back in looks clean
    # once they are zeroed again, and the model would then be reported as
    # sparse-and-preserved on the strength of a repair rather than of the run.
    after = _mask_stats(model, masks)
    drift = before["zero_fraction"] - after["zero_fraction"]
    preserved = after["escaped_zeros"] == 0 and abs(drift) == 0.0
    # The re-apply itself is cheap and makes the invariant unconditional: weight
    # decay and momentum are already neutral at zero, but "already neutral" is a
    # property of the optimizer, and the invariant should not depend on which
    # optimizer the caller passed.
    with torch.no_grad():
        for name, m in masks.items():
            by_name[name].data.mul_(m)

    rise, rise_step = max_rise_above_running_min(loss_curve)
    record = {
        "domain": domain,
        "epochs": epochs, "tokens": tokens, "tokens_seen": tokens_seen,
        "steps": step, "total_steps_planned": total_steps,
        "batch_size": batch_size, "lr": lr,
        "lr_recipe": lr_rec["recipe"],
        "lr_source": lr_rec["source"],
        "lr_why": lr_rec["why"],
        "lr_probed_at_this_width": lr_rec["probed"],
        "hidden_size": lr_rec["hidden_size"],
        "shuffle": bool(shuffle), "order": order_label,
        "sampling": seed_rec,
        "head_lr_multiplier": head_lr_multiplier,
        "max_grad_norm": max_grad_norm,
        "grad_norm_bound": grad_norm_bound,
        "attention": describe_attention(model),
        "attention_check": attn_rec,
        "gradient_checkpointing": ckpt_rec,
        "sharded": sharded(model),
        "grad_norm_unobserved_steps": len(unobserved),
        "grad_norm_unobserved": unobserved[:16],
        "grad_norm_observed_healthy_max": GRADIENT_NORM_OBSERVED_HEALTHY_MAX,
        "amp_dtype": (None if amp_dtype is None else str(amp_dtype)),
        "amp_requested": (None if amp_requested is None else str(amp_requested)),
        "amp_note": amp_note,
        "grad_scaler": bool(needs_scaler),
        "schedule": schedule, "warmup_steps": warmup_steps,
        "peak_lr": peak_lr,
        "warmup_ratio": warmup_ratio if schedule == "warmup_cosine" else None,
        "pct_start": pct_start if schedule == "one_cycle" else None,
        "epoch_losses": epoch_losses,
        "loss_curve": loss_curve, "grad_norms": grad_norms, "lr_curve": lr_curve,
        "loss_first": loss_curve[0] if loss_curve else None,
        "loss_last": loss_curve[-1] if loss_curve else None,
        "loss_min": min(loss_curve) if loss_curve else None,
        "max_rise_above_running_min": rise,
        "max_rise_step": rise_step,
        "grad_norm_max": max(grad_norms) if grad_norms else None,
        "grad_norm_mean": (sum(grad_norms) / len(grad_norms)) if grad_norms else None,
        "preserve_sparsity": preserve_sparsity,
        "masks_enforced": bool(masks) and enforce_masks,
        "n_masked_params": len(masks),
        "zero_fraction_before": before["zero_fraction"],
        "zero_fraction_after": after["zero_fraction"],
        "escaped_zeros": after["escaped_zeros"],
        "sparsity_drift": drift,
        "mask_preserved": preserved if masks else None,
    }

    if masks and preserve_sparsity and not preserved:
        raise RecoveryError(
            f"recovery did not preserve the mask: sparsity_drift={drift:.6g}, "
            f"{after['escaped_zeros']} weight(s) that were zero are not any "
            "more. A model that reports itself sparse and is not is worse than "
            "one that failed. Measured drift across 24 of 24 archived recovery "
            "runs was exactly 0.0, so this is a defect and not a tolerance.")
    return record
