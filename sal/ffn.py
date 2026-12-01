"""FFN neuron selection: the cheaper structure, and the criterion that wins.

Head pruning is the small half of the compression and the expensive half per
unit of size removed. At the same two epochs of recovery and the same matched
control on ViT-B/16 / ImageNet-1k, **25% of FFN neurons cost 0.869pp at -16.4%
of parameters** (7 seeds, range -0.988 to -0.664) against **2.738pp for 50% of
heads at -16.5%** (3 seeds), so heads are about three times dearer per unit of
size. Until v0.8.0 this package shipped only the dearer one.

Which criterion
---------------

**On decoders, Wanda beats magnitude at FFN-25 on every model measured, and
not by a little.** Loss cost against the matched dense control, three seeds
each, 25% of FFN neurons:

=====================  ==============  ==================  ==========
model                  Wanda           magnitude           difference
=====================  ==============  ==================  ==========
Qwen2.5-1.5B           +0.2126 nats    +0.9097 nats        0.6971
Qwen2.5-7B             +0.1763 nats    +0.6426 nats        0.4663
Mistral-7B-v0.3        +0.1275 nats    +0.4116 nats        0.2841
=====================  ==============  ==================  ==========

So :data:`DEFAULT_CRITERION` is ``"wanda"``, and the margin narrows with
scale rather than widening. Read that trend with care: the three models were
recovered at three different learning rates, by a measured 1/width rule, so
part of the narrowing could be the rate rather than the scale.

**On a ViT the ordering between magnitude and RANDOM runs the other way, and
inverts under recovery.** Magnitude costs 0.869pp where random costs 1.397pp
after two epochs (7 seeds, disjoint ranges), but random is **1.91pp better
one-shot** and 0.528pp worse recovered, so a one-shot benchmark picks the
wrong default. ``criterion="random"`` ships as the control arm that
measurement needs, not as a recommendation.

Nothing here claims one criterion covers both structures. For attention heads
random beats magnitude by 1.174pp at 50% (``CompressionPipeline.select_heads``
documents that), and for FFN neurons magnitude beats random: one criterion
does not cover both, and this package stopped assuming it would.

Masked, not removed
-------------------

**This module zeroes neurons. It does not make the model smaller or faster,
and it refuses to say otherwise.** Every record it returns carries
``removed=False``, a size change of zero and a speedup of "none by
construction". A neuron is an output unit of the expansion and an input column
of the contraction; zeroing the contraction's column removes that neuron's
contribution exactly, because the contraction's output is
``sum_j W[:, j] * h_j``, but the tensors keep their shapes and a dense kernel
does exactly as much arithmetic as before.

``params_zeroed_notional`` is what physically removing those neurons *would*
take out, counted over both projections, and it is named ``notional`` for the
whole of its life precisely because this path does not take it out. **The size
and speed gains need physical slicing, which is part of the commercial
extension and not of this package.** What is here is the quality measurement:
what the compression costs, at a matched count, with an honest label.

Pair it with ``recover(..., preserve_sparsity=True)``, which is the default:
the zero pattern is captured, defended by a gradient hook and re-applied once
at the end, with the drift measured **before** the re-apply so the re-apply
cannot hide a failure. Measured drift was exactly 0.0 on 24 of 24 archived
recovery runs, so the invariant is achievable and a violation is a defect.

Attribution
-----------

The Wanda metric is :class:`sal.sparsity.WandaPruner`, this package's own
vendored implementation (Sun, Liu, Bair & Kolter, ICLR 2024; MIT, see
``THIRD_PARTY_LICENSES``), reused rather than written a second time. Two
implementations of "which weights does Wanda score" is how an arm ends up
pruning by one definition and reporting the other.
"""
from __future__ import annotations

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

__all__ = ["FFNError", "FFN_CRITERIA", "DEFAULT_CRITERION", "DEFAULT_RATIO",
           "ffn_blocks", "select_ffn_neurons", "mask_ffn_neurons",
           "prune_ffn_neurons", "ffn_report"]


class FFNError(Exception):
    """Raised when an FFN pruning request cannot be honoured honestly."""


#: What ``criterion`` selects. ``"random"`` is a control arm and is
#: deliberately in the public surface: the ViT result that magnitude beats
#: random by 0.528pp after recovery is only a result because random was run.
FFN_CRITERIA = ("wanda", "magnitude", "random")

#: Wanda, because it is cheaper on all three decoders measured and by
#: 0.6971, 0.4663 and 0.2841 nats respectively. See the module docstring.
DEFAULT_CRITERION = "wanda"

#: The ratio every published FFN figure in this project was measured at.
#: Not an optimum: 33% and 50% were measured too and cost more.
DEFAULT_RATIO = 0.25

#: The reduction that turns Wanda's weight-shaped score into one number per
#: neuron, and the reason it is taken on the CONTRACTION. Wanda's activation
#: term is indexed by the contraction's input, which IS the neuron, so a
#: neuron's own activation magnitude multiplies its outgoing weight norm.
#: Reduced off an expansion instead, the activation vector is the layer input
#: and is shared by every neuron in the layer, so the term degenerates into a
#: fixed per-input weighting and the criterion stops being Wanda.
_POOL = "L2 over the contraction's input column"


# ------------------------------------------------------------------ discovery
def _expand_contract_pairs(parent: nn.Module, prefix: str) -> list:
    """``[(expansion names, contraction name)]`` inside one parent module.

    Shape-based rather than name-templated, and the reason is that a name
    template is a claim about the model zoo. This campaign's own Wanda path
    was written for OPT, which names these ``fc1``/``fc2``; Qwen2.5 names them
    ``up_proj``/``gate_proj``/``down_proj``; the CPU test fixture holds a plain
    ``nn.Sequential`` whose children are ``0`` and ``2``. All three are the
    same structure, so the structure is what is matched: one or more children
    that widen to ``W`` and exactly one that narrows from ``W``.
    """
    expand, contract = {}, {}
    for name, child in parent.named_children():
        if not isinstance(child, nn.Linear):
            continue
        if child.out_features > child.in_features:
            expand.setdefault(child.out_features, []).append(name)
        elif child.out_features < child.in_features:
            contract.setdefault(child.in_features, []).append(name)

    out = []
    for width, exps in sorted(expand.items()):
        cons = contract.get(width) or []
        if len(cons) != 1:
            # Two contractions from one width is not a feed-forward block in
            # any architecture here, and guessing which one owns the neurons
            # would be a selection nobody declared.
            continue
        full = (lambda n: f"{prefix}.{n}" if prefix else n)
        out.append((sorted(full(e) for e in exps), full(cons[0])))
    return out


def ffn_blocks(model: nn.Module) -> list:
    """One entry per feed-forward block: ``(expansion names, contraction name)``.

    A neuron of an FFN is an **output unit of the expansion** and an **input
    column of the contraction**, and which of the two you name decides whether
    a mask is a neuron mask at all. Masking the contraction's *outputs* would
    mask hidden dimensions, which are not neurons and cannot be removed
    without changing the model.

    A gated FFN has TWO expansions feeding one contraction
    (``down_proj(silu(gate_proj(x)) * up_proj(x))``). Both are reported,
    because physically slicing the block means slicing all three tensors
    together, and :func:`ffn_report` counts the notional saving over all of
    them.

    Raises :class:`FFNError` when the model has no such block, rather than
    returning an empty list that a caller would read as "nothing to prune".
    """
    out = []
    for name, mod in model.named_modules():
        out.extend(_expand_contract_pairs(mod, name))
    if not out:
        raise FFNError(
            "no feed-forward block found in this model. A block is one or "
            "more Linear layers that widen the hidden size and exactly one "
            "that narrows it back; nothing here matches that shape, so "
            "there are no FFN neurons to select and this is reported "
            "rather than returning a report of zeros.")
    # Stable, and in model order, so a selection is reproducible and a record
    # can be read against the model.
    seen, uniq = set(), []
    for exps, con in out:
        if con in seen:
            continue
        seen.add(con)
        uniq.append((exps, con))
    return uniq


# ------------------------------------------------------------------- criteria
def _magnitude_scores(contraction: nn.Linear) -> torch.Tensor:
    """One score per neuron: the L2 norm of its outgoing weight column.

    Over ``dim=0``. Over ``dim=1`` it would rank output features, which are
    not neurons and cannot be removed without changing the model.
    """
    return contraction.weight.data.abs().float().norm(dim=0)


@torch.no_grad()
def _wanda_scores(model: nn.Module, contractions: dict, calib_batches,
                  device=None) -> dict:
    """``{name: per-neuron Wanda score}`` from one calibration pass.

    ``@torch.no_grad()`` on the function, not inside the loop: a calibration
    pass that builds an autograd graph holds every intermediate activation of
    the whole forward for nothing, which is the defect this package fixed in
    :mod:`sal.sparsity` in the same release.
    """
    from sal.sparsity import WandaPruner

    pruners = {n: WandaPruner(m) for n, m in contractions.items()}
    handles = []
    for name, mod in contractions.items():
        def hook(_m, inp, _out, _n=name):
            pruners[_n].add_batch(inp[0].detach())
        handles.append(mod.register_forward_hook(hook))

    dev = device
    if dev is None:
        dev = next((p.device for p in model.parameters()), None)
    was_training = model.training
    model.eval()
    n_seen = 0
    try:
        from sal.fi import _to_dev
        for batch in calib_batches:
            if dev is not None:
                batch = _to_dev(batch, dev)
            if isinstance(batch, dict):
                model(**{k: v for k, v in batch.items() if k != "labels"})
                n_seen += len(next(iter(batch.values())))
            else:
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                model(x)
                n_seen += len(x)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    if not n_seen:
        raise FFNError(
            "criterion='wanda' needs calibration data and the batches given "
            "were empty. Wanda scores |W| times the square root of the mean "
            "activation norm, so with no activations there is no score and "
            "the selection would silently fall back to magnitude.")

    out = {}
    for name in list(pruners):
        pr = pruners.pop(name)
        W = pr.layer.weight.data
        s = torch.abs(W).float() * torch.sqrt(pr.scaler_row.reshape(1, -1))
        # One number per INPUT COLUMN, which is what a neuron is when the
        # scored module is the contraction. Taken per name so the
        # weight-shaped fp32 matrix is freed before the next one is built: at
        # 7B a contraction is 3584 x 18944 fp32, 271 MiB, over 28 names.
        out[name] = s.norm(dim=0)
        del pr, W, s
    return {"scores": out, "calib_samples": n_seen}


def select_ffn_neurons(model: nn.Module, ratio: float = DEFAULT_RATIO, *,
                       criterion: str = DEFAULT_CRITERION,
                       calib_batches=None, device=None,
                       seed: int = 0) -> dict:
    """``{contraction name: neuron indices}`` to zero, at a matched count.

    The count is ``round(neurons * ratio)`` per block and is identical across
    all three criteria, so two criteria can be compared on quality alone.
    """
    if criterion not in FFN_CRITERIA:
        raise FFNError("criterion must be one of %s, got %r"
                       % (FFN_CRITERIA, criterion))
    if not 0.0 < ratio < 1.0:
        raise FFNError("ratio must be in (0, 1), got %r" % (ratio,))

    blocks = ffn_blocks(model)
    mods = dict(model.named_modules())
    contractions = {con: mods[con] for _exps, con in blocks}

    wanda = None
    if criterion == "wanda":
        if calib_batches is None:
            raise FFNError(
                "criterion='wanda' needs calib_batches=: Wanda's metric is "
                "|W| times the square root of the mean activation norm, so "
                "it cannot be computed from the weights alone. Pass a few "
                "batches from the evaluation split, which is what the "
                "published figures calibrated on, or ask for "
                "criterion='magnitude' knowingly.")
        wanda = _wanda_scores(model, contractions, calib_batches, device)

    rng = None
    if criterion == "random":
        import random as _random
        rng = _random.Random(seed)

    chosen = {}
    for con, mod in contractions.items():
        n = mod.in_features
        k = int(round(n * ratio))
        if k < 1:
            raise FFNError(
                "ratio=%r removes no neuron from a %d-neuron block; use a "
                "larger ratio." % (ratio, n))
        if k >= n:
            raise FFNError("ratio=%r would remove every neuron." % (ratio,))
        if criterion == "random":
            chosen[con] = sorted(rng.sample(range(n), k))
            continue
        score = (wanda["scores"][con] if criterion == "wanda"
                 else _magnitude_scores(mod))
        chosen[con] = sorted(int(i) for i in torch.argsort(score)[:k])
    out = {"selection": chosen, "criterion": criterion, "ratio": ratio,
           "pooled": _POOL}
    if wanda is not None:
        out["calib_samples"] = wanda["calib_samples"]
    return out


# ----------------------------------------------------------------- the masking
@torch.no_grad()
def mask_ffn_neurons(model: nn.Module, selection: dict) -> int:
    """Zero the selected neurons' contraction columns. Returns the count.

    Only the contraction is touched, and that is exact rather than a shortcut:
    the contraction's output is ``sum_j W[:, j] * h_j``, so a zeroed column
    removes that neuron's contribution entirely whatever the expansion or the
    gate produces. The expansion's rows are left alone deliberately, so that
    the weights this path zeroes are exactly the weights
    ``recover(preserve_sparsity=True)`` then defends, and the drift count is a
    count of this mask rather than of a wider one.
    """
    mods = dict(model.named_modules())
    total = 0
    for name, idx in selection.items():
        mod = mods.get(name)
        if mod is None:
            raise FFNError("selection names a module the model does not "
                           "have: %r" % (name,))
        ix = torch.as_tensor(list(idx), dtype=torch.long,
                             device=mod.weight.device)
        mod.weight.data[:, ix] = 0.0
        total += len(idx)
    return total


def _digest(idx) -> str:
    """SHA-256 of a neuron index list, so a record can carry the selection."""
    import hashlib
    return hashlib.sha256(
        repr(sorted(int(i) for i in idx)).encode("utf-8")).hexdigest()


def ffn_report(model: nn.Module, selection: dict) -> dict:
    """What the mask did, counted, and what it deliberately does not claim."""
    blocks = {con: exps for exps, con in ffn_blocks(model)}
    mods = dict(model.named_modules())
    zeroed = notional = 0
    per_block = {}
    for con, idx in selection.items():
        k = len(idx)
        cm = mods[con]
        # Actually zeroed: the contraction's columns, and nothing else.
        zeroed += k * cm.out_features
        # Notional: what slicing these neurons out would remove, over the
        # contraction AND every expansion feeding it, bias included. Named
        # notional for the whole of its life because this path does not
        # remove it.
        this = k * cm.out_features
        for e in blocks.get(con, []):
            em = mods[e]
            this += k * em.in_features + (k if em.bias is not None else 0)
        notional += this
        per_block[con] = {"neurons_masked": k,
                          "neurons_total": cm.in_features,
                          "params_zeroed": k * cm.out_features,
                          "params_zeroed_notional": this,
                          # The selected set itself, as a digest. The indices
                          # are thousands per block at 7B and have no place
                          # in a record, but WHICH neurons were chosen is the
                          # whole difference between two criteria, and a
                          # record that cannot tell them apart cannot show
                          # that a comparison happened. The atlas carries the
                          # same digest for the same reason.
                          "selection_sha256": _digest(idx)}
    total = sum(p.numel() for p in model.parameters())
    return {
        "blocks": len(selection),
        "neurons_masked": sum(len(v) for v in selection.values()),
        "params_zeroed": zeroed,
        "params_zeroed_notional": notional,
        "params_total": total,
        "notional_fraction": notional / max(total, 1),
        "per_block": per_block,
        "removed": False,
        "structure": "ffn_neurons",
        "applied": "zeroed, not sliced: the contraction's input columns are "
                   "set to zero, which removes the neuron's contribution "
                   "exactly. The tensors keep their shapes",
        "size_change_mb": 0.0,
        "speedup": "none by construction: the neurons are masked, not "
                   "removed, so a dense kernel does the same arithmetic. "
                   "Size and speed need physical slicing, which is part of "
                   "the commercial extension and not of this package",
        "params_zeroed_notional_is_notional": (
            "what slicing these neurons would remove, over the contraction "
            "and its expansions. This path removes none of it"),
        "pair_with": "recover(..., preserve_sparsity=True), which is the "
                     "default",
    }


def prune_ffn_neurons(model: nn.Module, calib_batches=None, *,
                      ratio: float = DEFAULT_RATIO,
                      criterion: str = DEFAULT_CRITERION,
                      device=None, seed: int = 0, log=print) -> dict:
    """Zero ``ratio`` of each FFN block's neurons, and report it honestly.

    ``criterion="wanda"`` by default, and the reason is measured: at 25% of
    FFN neurons Wanda costs +0.2126 nats against magnitude's +0.9097 on
    Qwen2.5-1.5B, +0.1763 against +0.6426 at 7B and +0.1275 against +0.4116
    on Mistral-7B-v0.3, all three against the matched dense control at the
    same budget and seed. It needs ``calib_batches``; ``"magnitude"`` does
    not and is one call cheaper, at the cost named above.

    **No size and no speed claim, by construction.** The returned record
    carries ``removed=False``, ``size_change_mb=0.0`` and a speedup of "none".
    What this measures is the quality cost of removing 25% of the FFN, which
    is the measurement the published figures are, and the saving it would buy
    is reported as ``params_zeroed_notional`` and never as a size.

    Sources, public data archive DOI 10.5281/zenodo.24391200:
    ``data/pro/results/EXP35_FFN_AT_2EP.md`` for the vision cell,
    ``data/pro/results/EXP26_MLP.md`` for the head comparison.
    """
    sel = select_ffn_neurons(model, ratio, criterion=criterion,
                             calib_batches=calib_batches, device=device,
                             seed=seed)
    n = mask_ffn_neurons(model, sel["selection"])
    rec = ffn_report(model, sel["selection"])
    rec.update({
        "api": "sal.prune_ffn_neurons",
        "criterion": criterion,
        "ratio_requested": ratio,
        "pooled": sel["pooled"],
        "seed": seed if criterion == "random" else None,
    })
    if "calib_samples" in sel:
        rec["calib_samples"] = sel["calib_samples"]
    log("  zeroed %d FFN neuron(s) over %d block(s) by %s; "
        "params_zeroed=%d, params_zeroed_notional=%d (NOT removed)"
        % (n, rec["blocks"], criterion, rec["params_zeroed"],
           rec["params_zeroed_notional"]))
    return rec
