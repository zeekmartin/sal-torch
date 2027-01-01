"""Head slicing — physically remove attention heads from the weights.

Masking a head with a forward hook makes it *behave* as if it were gone. It does
not make the model smaller: the weights are still there, the matmuls are still
full width, and the checkpoint is the same size on disk. Slicing is the step that
turns a measurement into a saving.

    from sal import slice_heads

    small = slice_heads(model, heads_to_remove=[(0, 3), (0, 7), (1, 2), ...])

The returned model:

  * has narrower Q/K/V projections (rows for removed heads are gone) and a
    narrower output projection (the matching input columns are gone),
  * carries updated head bookkeeping on every attention module and on
    ``config.num_attention_heads``,
  * runs **without any hooks and without sal-torch installed** — it is an
    ordinary model of its own architecture.

What it will not do
-------------------
**Uniform removal only.** Every layer must give up the same number of heads.
Architectures store one head count, and per-layer variation cannot survive a
``save_pretrained``/``from_pretrained`` round trip. A model that only works
in-memory is not a compressed model, so this raises instead.

**Multi-head attention only.** Under grouped-query attention the query heads are
tied to shared key/value heads, and removing query heads without removing whole
groups silently corrupts the mapping, returning a model that runs and is wrong.
So this raises instead. :func:`sal.kv_groups.kv_group_map` is the public part of
what a grouped-query slicer needs -- which key/value head serves which query
head, whether a proposed selection falls on whole groups, and what the nearest
aligned selections are -- and the contiguous ordering it relies on is measured
against a real attention module rather than taken from documentation. Head
*masking* works on grouped-query models here, and it is what the published head
rows measure; the slicing that turns such a selection into a physically smaller
checkpoint is not in this package and belongs to the commercial extension.

Round-tripping through ``save_pretrained``
------------------------------------------
The sliced model always runs standalone in memory. Whether it can be *reloaded*
from a config depends on the architecture: llama-style models that carry an
explicit ``head_dim`` rebuild correctly, while GPT-2 and BERT derive attention
width from ``hidden_size`` and will rebuild at full width. Use
:func:`verify_roundtrip` to find out for a given model rather than assuming, and
see :meth:`sal.pipeline.CompressionPipeline.export`, which checks for you.
"""
from __future__ import annotations

import copy
import logging
from typing import Optional

import torch
import torch.nn as nn

from sal import arch_support

logger = logging.getLogger(__name__)

# Attributes holding "how many heads does this module have".
_HEAD_COUNT_ATTRS = ("num_heads", "n_heads", "num_attention_heads", "n_head", "nh")
# Attributes holding "how wide is the concatenated per-head representation".
_ATTN_WIDTH_ATTRS = ("split_size", "all_head_size")


class SlicingError(Exception):
    """Raised when a model cannot be sliced safely."""


def _is_conv1d(mod) -> bool:
    """GPT-2-style Conv1D: weight is [in, out], the transpose of nn.Linear."""
    return type(mod).__name__ == "Conv1D"


def _row_index(heads, head_dim: int, offset: int = 0) -> list:
    """Flat weight indices covering ``heads``, each ``head_dim`` wide."""
    idx = []
    for h in heads:
        idx.extend(range(offset + h * head_dim, offset + (h + 1) * head_dim))
    return idx


def _slice_out(mod, keep_idx: list):
    """Keep only ``keep_idx`` along the module's OUTPUT dimension, in place."""
    index = torch.tensor(keep_idx, dtype=torch.long, device=mod.weight.device)
    if _is_conv1d(mod):                       # weight [in, out]
        mod.weight = nn.Parameter(mod.weight.data.index_select(1, index),
                                  requires_grad=mod.weight.requires_grad)
        mod.nf = len(keep_idx)
    else:                                     # nn.Linear weight [out, in]
        mod.weight = nn.Parameter(mod.weight.data.index_select(0, index),
                                  requires_grad=mod.weight.requires_grad)
        mod.out_features = len(keep_idx)
    if getattr(mod, "bias", None) is not None:
        mod.bias = nn.Parameter(mod.bias.data.index_select(0, index),
                                requires_grad=mod.bias.requires_grad)


def _slice_in(mod, keep_idx: list):
    """Keep only ``keep_idx`` along the module's INPUT dimension, in place.

    The bias is per output feature and mixes every head, so it is left alone.
    """
    index = torch.tensor(keep_idx, dtype=torch.long, device=mod.weight.device)
    if _is_conv1d(mod):                       # weight [in, out]
        mod.weight = nn.Parameter(mod.weight.data.index_select(0, index),
                                  requires_grad=mod.weight.requires_grad)
    else:                                     # nn.Linear weight [out, in]
        mod.weight = nn.Parameter(mod.weight.data.index_select(1, index),
                                  requires_grad=mod.weight.requires_grad)
        mod.in_features = len(keep_idx)


def _retarget(mod, old_n: int, new_n: int, head_dim: int):
    """Rewrite one module's head bookkeeping after slicing.

    Only attributes that already exist are touched, and only with their known
    meaning — head counts become ``new_n``, concatenated-width attributes become
    ``new_n * head_dim``. ``head_dim`` itself never changes: slicing removes
    whole heads, it does not reshape them.
    """
    for name in _HEAD_COUNT_ATTRS:
        if hasattr(mod, name) and isinstance(getattr(mod, name), int):
            setattr(mod, name, new_n)
    # Only meaningful for MHA; grouped-query models are rejected up front.
    if isinstance(getattr(mod, "num_key_value_heads", None), int):
        mod.num_key_value_heads = new_n
    if isinstance(getattr(mod, "num_key_value_groups", None), int):
        mod.num_key_value_groups = 1
    for name in _ATTN_WIDTH_ATTRS:
        if hasattr(mod, name) and isinstance(getattr(mod, name), int):
            setattr(mod, name, new_n * head_dim)
    # Some implementations keep the concatenated attention width in an
    # attribute whose name sounds like the residual width, and then use it to
    # reshape the attention output. DistilBERT's `dim` is one (it derives the
    # per-head width as `dim // n_heads`); the llama/Qwen/Mistral family's
    # `hidden_size` is the other --
    # ``attn_output.view(bsz, q_len, self.hidden_size)``. On those modules it
    # IS the attention width, and leaving it alone makes the sliced model
    # raise on its first forward rather than return a wrong number:
    #
    #     RuntimeError: shape '[1, 6, 32]' is invalid for input of size 96
    #
    # measured on a Qwen2 of 8 heads sliced to 4. The defect was invisible
    # for two releases because the unit fixture is GPT-2-like, which keeps
    # its width in `split_size`, and because grouped-query models -- the
    # whole llama family -- are refused before reaching here.
    #
    # Whether an attribute means the attention width is **measured, not read
    # off the name**: it must currently equal ``old_n * head_dim``. Where the
    # attention and residual widths coincided before slicing that is the only
    # consistent reading; where they did not, the attribute means something
    # else and is left alone.
    for name in ("dim", "hidden_size"):
        v = getattr(mod, name, None)
        if isinstance(v, int) and v == old_n * head_dim:
            setattr(mod, name, new_n * head_dim)


def _normalize(heads_to_remove) -> dict:
    by_layer: dict = {}
    for item in heads_to_remove:
        layer, head = int(item[0]), int(item[1])
        by_layer.setdefault(layer, set()).add(head)
    return {k: sorted(v) for k, v in by_layer.items()}


def _check_uniform(by_layer: dict, num_layers: int, num_heads: int) -> int:
    counts = [len(by_layer.get(i, [])) for i in range(num_layers)]
    unknown = [i for i in by_layer if i < 0 or i >= num_layers]
    if unknown:
        raise SlicingError(f"Layer index out of range: {unknown} (model has {num_layers} layers).")
    bad_heads = {i: [h for h in hs if h < 0 or h >= num_heads] for i, hs in by_layer.items()}
    bad_heads = {i: hs for i, hs in bad_heads.items() if hs}
    if bad_heads:
        raise SlicingError(f"Head index out of range: {bad_heads} "
                           f"(each layer has {num_heads} heads).")
    k = counts[0]
    if any(c != k for c in counts):
        per_layer = {i: c for i, c in enumerate(counts)}
        raise SlicingError(
            "Head slicing needs the same number of heads removed from every layer, "
            f"got {per_layer}. Architectures store a single head count, so uneven "
            "layers cannot be saved and reloaded. Balance the selection first — "
            "PlasticityScanner.recommend() ranks heads within a layer, so take the "
            "same number from each.")
    if k == 0:
        raise SlicingError("Nothing to remove.")
    if k >= num_heads:
        raise SlicingError(f"Cannot remove all {num_heads} heads from a layer.")
    return k


def slice_heads(model: nn.Module, heads_to_remove, verify_input=None,
                atol: float = 1e-5, rtol: float = None,
                inplace: bool = False) -> nn.Module:
    """Physically remove ``heads_to_remove`` from ``model``'s attention weights.

    ``heads_to_remove`` is an iterable of ``(layer, head)`` pairs. The same number
    must be removed from every layer — see the module docstring for why.

    Pass ``verify_input`` (a batch dict or tensor the model accepts) to check the
    sliced model against the equivalent masked model before returning; a mismatch
    beyond ``atol + rtol * max|reference|`` raises rather than handing back a
    quietly wrong model.

    ``rtol=None`` takes the measured default for the model's precision: 1e-5 at
    float64, where slicing and masking agree exactly, and 1e-4 otherwise, which
    is a margin of about three on the worst float32 deviation measured. Pass a
    value to override it, including a tighter one.

    Returns a new model unless ``inplace=True``.
    """
    by_layer = _normalize(heads_to_remove)
    attn_mods = arch_support.get_attention_modules(model)
    if not attn_mods:
        raise SlicingError("No attention modules found; cannot slice this model.")
    num_layers = len(attn_mods)

    from sal.fi import _infer_num_heads
    old_n = _infer_num_heads(model)
    k = _check_uniform(by_layer, num_layers, old_n)
    new_n = old_n - k

    cfg = getattr(model, "config", None)
    kv = getattr(cfg, "num_key_value_heads", None) if cfg is not None else None
    if kv is not None and kv != old_n:
        raise SlicingError(
            f"This model uses grouped-query attention ({old_n} query heads over {kv} "
            "key/value heads). Removing query heads without removing whole KV groups "
            "would corrupt the query-to-group mapping, so slicing refuses rather than "
            "producing a model that is subtly wrong. Head *masking* still works, and "
            "sal.kv_groups.kv_group_map(model).plan(keep) reports whether a given "
            "selection falls on whole groups at all; the slicing itself is not in "
            "this package and belongs to the commercial extension.")

    reference = None
    if verify_input is not None:
        reference = _masked_reference(model, by_layer, old_n, verify_input)

    target = model if inplace else copy.deepcopy(model)
    target_mods = arch_support.get_attention_modules(target)
    head_dim = None

    for li, attn in enumerate(target_mods):
        remove = by_layer.get(li, [])
        keep = [h for h in range(old_n) if h not in set(remove)]

        out_proj = arch_support.get_output_projection(attn)
        if out_proj is None:
            raise SlicingError(f"No attention output projection at layer {li}.")
        # Width of the concatenated per-head representation, read off the
        # projection that consumes it.
        in_width = (out_proj.weight.shape[0] if _is_conv1d(out_proj)
                    else out_proj.weight.shape[1])
        hd, rem = divmod(in_width, old_n)
        if rem:
            raise SlicingError(f"Layer {li}: attention width {in_width} is not divisible "
                               f"by {old_n} heads.")
        head_dim = hd if head_dim is None else head_dim
        if hd != head_dim:
            raise SlicingError("Layers disagree on head_dim; cannot slice uniformly.")

        _slice_in(out_proj, _row_index(keep, hd))

        qkv = arch_support.get_qkv_projections(attn)
        if qkv is None:
            raise SlicingError(f"Layer {li}: could not locate Q/K/V projections.")
        if qkv["mode"] == "separate":
            for key in ("q", "k", "v"):
                _slice_out(qkv[key], _row_index(keep, hd))
        else:
            fused = qkv["qkv"]
            out_dim = (fused.weight.shape[1] if _is_conv1d(fused) else fused.weight.shape[0])
            block, rem = divmod(out_dim, 3)
            if rem or block != old_n * hd:
                raise SlicingError(
                    f"Layer {li}: fused Q|K|V projection has width {out_dim}, which is not "
                    f"three equal blocks of {old_n * hd}. Fused layouts with unequal "
                    "Q/K/V widths are not supported.")
            keep_idx = []
            for b in range(3):
                keep_idx.extend(_row_index(keep, hd, offset=b * block))
            _slice_out(fused, keep_idx)

        _retarget(attn, old_n, new_n, hd)
        # BERT/ViT keep the bookkeeping one level down in `.self`; ViT-family
        # models such as I-JEPA and DINOv2 in `.attention`.
        for name in ("self", "attention"):
            sub = getattr(attn, name, None)
            if isinstance(sub, nn.Module) and sub is not attn:
                _retarget(sub, old_n, new_n, hd)

    # The *target's* config, not the source's — writing to `cfg` here would mutate
    # the caller's model even with inplace=False, and leave the copy unchanged.
    target_cfg = getattr(target, "config", None)
    if target_cfg is not None:
        try:
            target_cfg.num_attention_heads = new_n
            if getattr(target_cfg, "num_key_value_heads", None) is not None:
                target_cfg.num_key_value_heads = new_n
        except Exception as e:  # noqa: BLE001 — some configs are read-only namespaces
            logger.warning(f"Could not update config head count: {e}")

    logger.info(f"Sliced {k} head(s) from each of {num_layers} layers: "
                f"{old_n} -> {new_n} heads per layer.")

    if reference is not None:
        _verify_against(target, reference, verify_input, atol, rtol)
    return target


# ------------------------------------------------------------------ verification
def _masked_reference(model, by_layer: dict, num_heads: int, batch):
    """Output of ``model`` with the same heads zeroed by hook, for comparison."""
    projs = arch_support.get_output_projections(model)
    handles = []

    def make(heads):
        def hook(mod, inputs):
            x = inputs[0]
            width = x.shape[-1]
            hd = width // num_heads
            x = x.clone()
            for h in heads:
                x[..., h * hd:(h + 1) * hd] = 0
            return (x,) + tuple(inputs[1:])
        return hook

    try:
        for li, proj in enumerate(projs):
            heads = by_layer.get(li)
            if heads:
                handles.append(proj.register_forward_pre_hook(make(heads)))
        return _forward_logits(model, batch).detach().clone()
    finally:
        for h in handles:
            h.remove()


def _forward_logits(model, batch):
    # **The batch goes to the model's device, not the caller's.**
    #
    # Without this, a model on a GPU and a batch built on the CPU raise
    # "Expected all tensors to be on the same device, but found at least two
    # devices, cuda:0 and cpu" from the token embedding's index_select,
    # before any slicing code is reached. That is what a user gets from
    # `slice_heads(..., verify=...)` on a GPU model with a CPU dataset, which
    # is the ordinary case: a dataset is built on the CPU and the model is
    # moved to the accelerator.
    #
    # The rest of the package already did this. `pipeline._probe_batch` and
    # `robustness._evaluate` both call `_to_dev`; this function, reached from
    # `_masked_reference`, did not, so the verification half of slicing was
    # the one path that assumed the caller had matched devices. The CPU unit
    # suite cannot see the difference, because `.to("cpu")` on a CPU tensor
    # is a no-op, which is why it survived.
    from sal.fi import _to_dev
    batch = _to_dev(batch, next(model.parameters()).device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = model(**batch) if isinstance(batch, dict) else model(batch)
        if hasattr(out, "logits"):
            return out.logits
        # Encoders without a head (I-JEPA, DINOv2) expose hidden states only.
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state
        return out
    finally:
        model.train(was_training)


#: The relative term the verification uses when the caller does not name one,
#: **by dtype, and measured**.
#:
#: The old single default was 1e-5 for every precision, and it was wrong for
#: float32 by about a factor of three. Measured 2026-12-15 on LUMI, SmolLM2-1.7B,
#: 8 of 32 query heads removed from every one of 24 layers, three input batches:
#:
#: * at **float64 the sliced model and the masked reference agree EXACTLY**:
#:   max abs deviation **0.0**, bit-identical, on 3/3 batches. Slicing and
#:   masking are the same arithmetic in a different order, so this is what
#:   correct bookkeeping looks like and float64 stays strict.
#: * at **float32** the worst deviation over the same three batches is
#:   **7.4887e-04 at a reference scale of 23.053**, i.e. **3.2e-5 relative**.
#:   The other two batches read 7.0095e-05 and 8.821e-05.
#:
#: **Only float32 was measured. bfloat16 and float16 were not, and may still
#: raise exactly as float32 did**: their mantissas are shorter, so the
#: accumulation drift is larger, and nothing here was measured to bound it.
#:
#: 1e-4 is therefore a margin of about **3** on the measured worst case, and
#: the figure it replaces sat *below* that case: the shipped threshold for
#: that model was 1e-5 + 1e-5*23.053 = 2.4053e-04 against a deviation of
#: 7.4887e-04, so `CompressionPipeline` raised SlicingError on a correctly
#: sliced model. That is the defect this fixes, not a loosening for its own
#: sake.
#:
#: A bookkeeping fault is still caught with room to spare: mis-set head counts
#: reshape the tensor and move outputs by O(0.1) relative, three orders of
#: magnitude above this. The deviation grows with the depth and the width of
#: the reductions, which this does not yet model; a depth- and width-aware
#: form is a 0.9.0 item.
_DEFAULT_RTOL = {torch.float64: 1e-5}
_DEFAULT_RTOL_OTHER = 1e-4


def _default_rtol(dtype) -> float:
    """The measured relative term for ``dtype``.

    Used only when the caller passes no ``rtol``. An explicit value is always
    honoured, including a tighter one: a default that silently overrode a
    caller's own figure would be worse than the figure it replaces.
    """
    return _DEFAULT_RTOL.get(dtype, _DEFAULT_RTOL_OTHER)


def _verify_against(sliced, reference, batch, atol: float, rtol: float = None):
    """Compare against the masked reference with ``torch.allclose`` semantics.

    A purely absolute tolerance cannot work across model scales. Slicing narrows
    the reductions feeding every matmul (for GPT-2, 768 terms become 576), so the
    result differs from the masked model by float reassociation alone. A genuine
    bookkeeping bug is not subtle by comparison: mis-set head counts reshape the
    tensor and shift outputs by O(0.1) relative. Scaling the threshold by the
    reference magnitude separates the two; a flat absolute tolerance would just
    fail on every real model.

    ``rtol=None`` takes the measured default for the reference's dtype: see
    ``_DEFAULT_RTOL``. The reference's dtype is read **before** the comparison
    casts anything to float32, because the question is what precision the model
    computed in, not what precision the comparison runs in.
    """
    got = _forward_logits(sliced, batch)
    if got.shape != reference.shape:
        raise SlicingError(f"Sliced model output shape {tuple(got.shape)} != masked "
                           f"reference {tuple(reference.shape)}.")
    if rtol is None:
        rtol = _default_rtol(reference.dtype)
    diff = (got.float() - reference.float()).abs().max().item()
    scale = reference.float().abs().max().item()
    threshold = atol + rtol * scale
    if diff > threshold:
        # **At reduced precision, say so instead of blaming the architecture.**
        # Measured on a 7B decoder loaded in bfloat16: a slice that reads
        # exactly 0.0 against the same masked reference in float64 and in
        # float32 reads 0.85 against a 2.09e-04 threshold in bfloat16, which
        # is rounding accumulated over 28 layers and not head bookkeeping.
        # Telling that caller to report the model type sends a correct slice
        # and a working architecture to the issue tracker.
        if reference.dtype in (torch.bfloat16, torch.float16):
            raise SlicingError(
                f"Sliced model does not match the masked model (max abs diff {diff:.3g} > "
                f"{threshold:.3g}, reference scale {scale:.3g}). The model computed in "
                f"{reference.dtype}, and at reduced precision rounding alone can exceed "
                "this threshold on a slice that is correct: verify the same slice with "
                "the model loaded in float32, or compare in float64 yourself, or slice "
                "without passing verify_input. If it also fails in float32, the head "
                "bookkeeping for this architecture is probably not handled; please "
                "report the model type.")
        raise SlicingError(
            f"Sliced model does not match the masked model (max abs diff {diff:.3g} > "
            f"{threshold:.3g}, reference scale {scale:.3g}). The head bookkeeping for "
            "this architecture is probably not handled; please report the model type.")
    logger.info(f"Slicing verified against masked reference "
                f"(max abs diff {diff:.3g}, threshold {threshold:.3g}).")


def verify_slicing(model, sliced, heads_to_remove, batch, atol: float = 1e-5) -> float:
    """Max absolute difference between the sliced model and the masked original.

    Returns the difference rather than raising, so callers can report it.
    """
    by_layer = _normalize(heads_to_remove)
    from sal.fi import _infer_num_heads
    reference = _masked_reference(model, by_layer, _infer_num_heads(model), batch)
    got = _forward_logits(sliced, batch)
    return float((got.float() - reference.float()).abs().max().item())


def verify_roundtrip(sliced, batch, tmpdir: Optional[str] = None) -> bool:
    """Can this sliced model be saved and reloaded from its own config?

    Architectures that derive attention width from ``hidden_size`` (GPT-2, BERT)
    rebuild at full width and cannot round-trip; ones that carry an explicit
    ``head_dim`` can. Returns False rather than raising.
    """
    import tempfile

    if not hasattr(sliced, "save_pretrained"):
        return False
    with tempfile.TemporaryDirectory(dir=tmpdir) as d:
        try:
            sliced.save_pretrained(d)
            # The model's own class, not an Auto* guess at its head type.
            reloaded = type(sliced).from_pretrained(d)
        except Exception as e:  # noqa: BLE001 — the point of the check
            logger.info(f"Round-trip unavailable for this architecture: {e}")
            return False
        try:
            a = _forward_logits(sliced, batch)
            b = _forward_logits(reloaded, batch)
            return bool(a.shape == b.shape
                        and (a.float() - b.float()).abs().max().item() < 1e-4)
        except Exception as e:  # noqa: BLE001
            logger.info(f"Round-trip forward failed: {e}")
            return False


def head_savings(model, heads_removed_per_layer: int) -> dict:
    """Parameter count removed by slicing, before actually doing it."""
    from sal.fi import _infer_num_heads
    nh = _infer_num_heads(model)
    attn_mods = arch_support.get_attention_modules(model)
    total = sum(p.numel() for p in model.parameters())
    removed = 0
    for attn in attn_mods:
        out_proj = arch_support.get_output_projection(attn)
        if out_proj is None:
            continue
        width = (out_proj.weight.shape[0] if _is_conv1d(out_proj) else out_proj.weight.shape[1])
        hd = width // nh
        hidden = (out_proj.weight.shape[1] if _is_conv1d(out_proj) else out_proj.weight.shape[0])
        # Q, K, V lose rows (+bias); O loses columns.
        removed += heads_removed_per_layer * hd * (3 * hidden + hidden)
    return {"total_params": total, "removed_params": removed,
            "remaining_params": total - removed,
            "fraction_removed": removed / max(total, 1)}
