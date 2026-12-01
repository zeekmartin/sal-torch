"""Quantization wrapper — one call over the backends people actually deploy.

This is deliberately **not** a quantization engine. It is a thin, honest wrapper
over bitsandbytes and ``torch.ao`` so the rest of sal-torch can ask for "INT4"
without every caller re-deriving which backend is installed, which one works on
this device, and which modules to leave alone.

    from sal import quantize, quantize_info

    print(quantize_info(model))
    small = quantize(model, method="int4")

Two rules it enforces, because getting either wrong quietly ruins a measurement:

* **The output head is never quantized.** ``lm_head`` / ``score`` /
  ``classifier`` stay in full precision, matching what every serious
  quantization pipeline does. Quantizing the vocabulary projection costs far
  more accuracy than it saves bytes.
* **GPT-2-style ``Conv1D`` is converted to ``nn.Linear`` first.** Every backend
  matches on ``nn.Linear``, so without this a GPT-2 model would report
  quantization results for a model in which nothing was quantized — same size,
  same accuracy, and no error to tell you.

Backends, in the order ``"auto"`` tries them:

``bitsandbytes``
    LLM.int8() for ``int8`` and NF4 for ``int4``, both CUDA-only. This is the
    real deployment path; install with ``pip install sal-torch[quant]``.
``simulated``
    **Group-wise symmetric weight-only round-trip, available everywhere**, and
    the path every INT4 and INT8 figure this project publishes was measured
    through. ``int4`` and ``int8``, a scale per group of ``group_size``
    consecutive input weights, default **128**. It is a *simulation*: the
    weights are rounded onto the grid and immediately dequantized back, so
    what it measures is the cost of the rounding and nothing else. It buys no
    size and no speed, says so in its own record, and is the honest answer on
    a machine with no 4-bit kernel.

Not in ``"auto"``, and deliberately:

``torch_ao``
    Dynamic INT8 over ``nn.Linear``, CPU-only, no extra dependency. **It is
    not what ``"auto"`` falls back to any more, because on a decoder it is
    catastrophic**: measured on Qwen2.5-1.5B it costs **+2.8469 nats and
    +150.84 perplexity** against **+0.0045** for the simulated group-128 INT8
    on the same model and the same split. It was reachable from the documented
    call on any machine without bitsandbytes, which is most of them. It is
    still available by naming it, with that figure in the warning it logs, and
    it has no INT4 path at all.

Grouping, and why 128
---------------------

The groups run along the **input** dimension, which is the one a matmul
contracts and therefore the one every practical 4-bit format groups: GPTQ, AWQ
and the llama.cpp Q4 family all carry a scale per 128 consecutive input
weights. It is not a refinement. Measured on Qwen2.5-1.5B, INT4 costs
**+0.2247 nats at group 128** against **+0.5539 per output channel**, so the
grouping is the difference between a usable 4-bit model and an unusable one.

``group_size=None``, or any value at least as wide as the row, is one group per
row and is **bit-identical** to the per-channel round-trip the earlier
published column used; ``tests/test_quantize_grouped.py`` asserts that at
``atol=0.0`` rather than by inspection, so the two rows differ in one
parameter and are a grouping comparison.

And it is **round-to-nearest with no calibration**. GPTQ and AWQ fit the
rounding to activation statistics and should be expected to do better, which
is a reason to read these costs as an upper bound on the damage a given bit
width does rather than as the best available at that width.
"""
from __future__ import annotations

import copy
import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

METHODS = ("int8", "int4")
BACKENDS = ("auto", "bitsandbytes", "simulated", "torch_ao")

#: What ``"auto"`` tries, in order. ``torch_ao`` is **not** in it: see
#: :data:`DYNAMIC_INT8_WARNING`. A backend missing from this tuple is still
#: reachable by naming it, which is the difference between a default and a
#: capability.
AUTO_ORDER = ("bitsandbytes", "simulated")

#: The conventional group, and the one GPTQ, AWQ and the llama.cpp Q4 formats
#: default to. Named so a record can carry it and a reader can see it was not
#: chosen per call.
DEFAULT_GROUP_SIZE = 128

#: Logged whenever ``torch_ao`` runs, because the number is the whole reason
#: it left ``"auto"``.
DYNAMIC_INT8_WARNING = (
    "backend='torch_ao' is dynamic INT8 over nn.Linear, and on a decoder it "
    "is catastrophic: measured on Qwen2.5-1.5B it costs +2.8469 nats and "
    "+150.84 perplexity, against +0.0045 for the simulated group-128 INT8 on "
    "the same model and the same split. It is reachable because a caller may "
    "want the real dynamic-quantization kernel and the size reduction it "
    "brings, and it is no longer what backend='auto' falls back to. If what "
    "you wanted was a cheap INT8, pass backend='simulated'.")

# Output projections stay in full precision — standard practice, and the thing
# that would otherwise dominate the accuracy loss.
DEFAULT_SKIP = ("lm_head", "score", "classifier", "pre_classifier", "embed_out", "head")


class QuantizationError(Exception):
    """Raised when no backend can serve the requested method."""


def _skipped(name: str, skip) -> bool:
    """Is this dotted module path excluded from quantization?

    Matches on whole path components, not substrings: ``head`` must skip the
    module actually called ``head`` without also catching ``head_proj``, and
    ``classifier`` must catch ``classifier.dense``.
    """
    return bool(set(name.split(".")) & set(skip))


# ------------------------------------------------------------------ availability
def has_bitsandbytes() -> bool:
    try:
        import bitsandbytes  # noqa: F401
        return True
    except Exception:  # noqa: BLE001 — a broken install is the same as no install
        return False


def available_backends(method: str = "int8") -> list:
    """Backends that can serve ``method`` on this machine, best first.

    ``simulated`` is always in it, for both methods, which is the point of
    adding it: before v0.8.0 ``int4`` had no backend at all outside CUDA plus
    bitsandbytes, so the documented INT4 example raised on the hardware this
    project's own figures were measured on.

    ``torch_ao`` is listed last and is reported by
    :func:`auto_backends` as excluded rather than as unavailable: it can run,
    and ``"auto"`` declines to choose it. See :data:`DYNAMIC_INT8_WARNING`.
    """
    out = []
    if has_bitsandbytes() and torch.cuda.is_available():
        out.append("bitsandbytes")
    out.append("simulated")        # a round trip needs nothing but torch
    if method == "int8":
        out.append("torch_ao")     # CPU dynamic INT8 is always available with torch
    return out


def auto_backends(method: str = "int8") -> list:
    """What ``backend="auto"`` would try for ``method``, in order."""
    return [b for b in AUTO_ORDER if b in available_backends(method)]


# ------------------------------------------------------------------ module swaps
def _conv1d_to_linear(model, skip):
    """Rewrite GPT-2 ``Conv1D`` (weight ``[in, out]``) as an equivalent Linear."""
    try:
        from transformers.pytorch_utils import Conv1D
    except ImportError:
        return model

    def walk(parent, prefix):
        for name, child in list(parent.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, Conv1D):
                if _skipped(path, skip):
                    continue
                w = child.weight.data
                lin = nn.Linear(w.shape[0], w.shape[1], bias=child.bias is not None)
                lin.weight = nn.Parameter(w.t().contiguous(), requires_grad=False)
                if child.bias is not None:
                    lin.bias = nn.Parameter(child.bias.data.clone(), requires_grad=False)
                setattr(parent, name, lin.to(w.device, w.dtype))
            else:
                walk(child, path)

    walk(model, "")
    return model


def _swap_linears(model, make_new, skip) -> int:
    """Replace every eligible ``nn.Linear`` via ``make_new``. Returns the count."""
    n = 0

    def walk(parent, prefix):
        nonlocal n
        for name, child in list(parent.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                if _skipped(path, skip):
                    continue
                new = make_new(child)
                if new is not None:
                    setattr(parent, name, new)
                    n += 1
            else:
                walk(child, path)

    walk(model, "")
    return n


def _bnb_int8(model):
    import bitsandbytes as bnb

    def make(old):
        new = bnb.nn.Linear8bitLt(old.in_features, old.out_features,
                                  bias=old.bias is not None, has_fp16_weights=False,
                                  threshold=6.0)
        new.weight = bnb.nn.Int8Params(old.weight.data.clone(), requires_grad=False,
                                       has_fp16_weights=False)
        if old.bias is not None:
            new.bias = nn.Parameter(old.bias.data.clone(), requires_grad=False)
        return new

    return make


def _bnb_int4(model, compute_dtype):
    import bitsandbytes as bnb

    def make(old):
        new = bnb.nn.Linear4bit(old.in_features, old.out_features,
                                bias=old.bias is not None,
                                compute_dtype=compute_dtype, quant_type="nf4")
        new.weight = bnb.nn.Params4bit(data=old.weight.data.clone(),
                                       requires_grad=False, quant_type="nf4")
        if old.bias is not None:
            new.bias = nn.Parameter(old.bias.data.clone(), requires_grad=False)
        return new

    return make


# ----------------------------------------------- the simulated round trip
def _qrange(bits: int) -> tuple:
    """The symmetric signed integer range for ``bits``."""
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def _rtn(flat: torch.Tensor, qmin: int, qmax: int) -> torch.Tensor:
    """Symmetric round-to-nearest over the LAST dimension of ``flat``.

    ``scale = absmax / ((qmax - qmin) / 2)``, which is the same grid as
    torch.ao's ``per_channel_symmetric`` fake-quantizer and the same four
    lines the published PTQ columns were produced by. The zero-scale guard is
    not cosmetic: a weight row that is entirely zero, which is exactly what
    this package produces when it masks heads or FFN neurons, would otherwise
    divide by zero and come back as NaN.
    """
    scale = flat.abs().amax(dim=-1, keepdim=True) / ((qmax - qmin) / 2)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(flat / scale), qmin, qmax)
    return q * scale


def fake_quantize_weight_grouped(w: torch.Tensor, bits: int,
                                 group_size=DEFAULT_GROUP_SIZE
                                 ) -> torch.Tensor:
    """Per-output-channel, per-group symmetric quantize/dequantize.

    The groups run along the **input** dimension: a row of ``in_features``
    weights carries ``in_features / group_size`` scales instead of one.

    ``group_size=None``, or any value at least as large as the row, is one
    group per row and is **bit-identical** to the per-channel round-trip.

    A row whose length is not a multiple of ``group_size`` gives the
    remainder its own scale, which is what the reference formats do. It is
    also **counted** by :func:`group_report`, because a partial group is a
    slightly different format and a reader should not have to infer whether
    one occurred.
    """
    if bits not in (4, 8):
        raise QuantizationError(
            "the simulated round trip is defined here for 4 and 8 bits, "
            "which are the two widths this project has published. Got %r"
            % (bits,))
    qmin, qmax = _qrange(bits)
    out = w.shape[0]
    flat = w.reshape(out, -1)
    rest = flat.shape[1]
    if group_size is None or group_size >= rest:
        return _rtn(flat, qmin, qmax).reshape(w.shape)
    if group_size <= 0:
        raise QuantizationError(
            "group_size must be positive or None, got %r. None means one "
            "group per row, which is the per-channel row." % (group_size,))
    n_full = rest // group_size
    head = flat[:, :n_full * group_size].reshape(out, n_full, group_size)
    done = [_rtn(head, qmin, qmax).reshape(out, n_full * group_size)]
    if n_full * group_size != rest:
        # Its own scale rather than folded into the last full group, which
        # would quietly make that group wider than the format claims.
        done.append(_rtn(flat[:, n_full * group_size:], qmin, qmax))
    return torch.cat(done, dim=1).reshape(w.shape)


def group_report(model, group_size=DEFAULT_GROUP_SIZE, skip=DEFAULT_SKIP) -> dict:
    """What the grouping did, counted rather than assumed.

    Carries the scale count, because that is the real difference between a
    grouped format and a per-channel one and the thing a size claim would
    have to pay for: grouped stores ``out_features * in_features /
    group_size`` scales where per-channel stores ``out_features``.
    """
    layers = scales_grouped = scales_per_channel = 0
    weights = partial = 0
    widths = set()
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or _skipped(name, skip):
            continue
        out = mod.weight.shape[0]
        rest = mod.weight.numel() // out
        layers += 1
        weights += mod.weight.numel()
        widths.add(rest)
        scales_per_channel += out
        if group_size is None or group_size >= rest:
            scales_grouped += out
        else:
            n_full = rest // group_size
            extra = 1 if n_full * group_size != rest else 0
            scales_grouped += out * (n_full + extra)
            partial += extra
    return {
        "group_size": group_size,
        "layers_quantized": layers,
        "weights_quantized": weights,
        "in_features_seen": sorted(widths),
        "layers_with_a_partial_group": partial,
        "scales_grouped": scales_grouped,
        "scales_per_channel": scales_per_channel,
        "scale_overhead_ratio": round(scales_grouped
                                      / max(scales_per_channel, 1), 4),
        "grouped_along": ("the INPUT dimension, which is the one a matmul "
                          "contracts and the one GPTQ, AWQ and the "
                          "llama.cpp Q4 formats group"),
    }


def _simulated(model, method, group_size, skip, inplace):
    """Round every eligible Linear weight onto the grouped grid, in place."""
    bits = 4 if method == "int4" else 8
    target = model if inplace else copy.deepcopy(model)
    _conv1d_to_linear(target, skip)
    n = 0
    with torch.no_grad():
        for name, mod in target.named_modules():
            if not isinstance(mod, nn.Linear) or _skipped(name, skip):
                continue
            mod.weight.copy_(
                fake_quantize_weight_grouped(mod.weight.float(), bits,
                                             group_size).to(mod.weight.dtype))
            n += 1
    if n == 0:
        raise RuntimeError("no eligible nn.Linear layers found")
    return target, n


# --------------------------------------------------------------------- entrypoint
def quantize(model, method: str = "int8", backend: str = "auto", skip=DEFAULT_SKIP,
             compute_dtype=torch.float16, inplace: bool = False,
             group_size=DEFAULT_GROUP_SIZE):
    """Quantize ``model``'s linear layers. Returns a new model unless ``inplace``.

    ``method`` is ``"int8"`` or ``"int4"``. ``backend`` is ``"auto"``
    (bitsandbytes, then the simulated round trip), ``"bitsandbytes"``,
    ``"simulated"``, or ``"torch_ao"``.

    **``"auto"`` no longer falls back to ``torch_ao``.** Dynamic INT8 was
    "always available with torch", so the documented call resolved to it on
    any machine without bitsandbytes, and on a decoder it costs **+2.8469
    nats and +150.84 perplexity** against **+0.0045** for the simulated
    group-128 INT8 on the same model and the same split. ``torch_ao`` is
    still reachable by naming it, and logs that figure when it runs.

    ``group_size`` applies to the simulated backend and is **128** by
    default, the group every practical 4-bit format uses. ``None`` is one
    group per output channel, which is the earlier published INT4 column and
    costs **+0.5539 nats** where group 128 costs **+0.2247** on
    Qwen2.5-1.5B.

    The chosen backend is recorded on the returned model as
    ``model._sal_quantization`` so downstream reports can state what actually
    ran rather than what was requested. For the simulated backend that record
    also carries ``simulated=True`` and a size change of zero, because a
    round trip rounds the weights and keeps their dtype: it measures the cost
    of the rounding and buys no bytes.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got '{method}'")
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got '{backend}'")

    order = [backend] if backend != "auto" else list(AUTO_ORDER)
    errors = []
    for name in order:
        try:
            out = _apply(model, method, name, skip, compute_dtype, inplace,
                         group_size)
        except Exception as e:  # noqa: BLE001 — try the next backend, report if none work
            errors.append(f"{name}: {e}")
            if backend != "auto":
                raise QuantizationError(f"Backend '{name}' cannot do {method}: {e}") from e
            logger.info(f"Backend '{name}' unavailable for {method} ({e}); trying next.")
            continue
        return out

    raise QuantizationError(
        f"No backend available for {method}. Tried: {'; '.join(errors)}. "
        f"Install bitsandbytes for CUDA int4/int8 (pip install sal-torch[quant]); "
        f"backend='simulated' is a round trip that needs nothing but torch, "
        f"so this message means it FAILED rather than that it is missing.")


def _apply(model, method: str, backend: str, skip, compute_dtype, inplace: bool,
           group_size=DEFAULT_GROUP_SIZE):
    extra: dict = {}
    if backend == "bitsandbytes":
        if not has_bitsandbytes():
            raise RuntimeError("bitsandbytes is not installed")
        if not torch.cuda.is_available():
            raise RuntimeError("bitsandbytes quantization needs CUDA")
        target = model if inplace else copy.deepcopy(model)
        _conv1d_to_linear(target, skip)
        make = _bnb_int8(target) if method == "int8" else _bnb_int4(target, compute_dtype)
        n = _swap_linears(target, make, skip)
        if n == 0:
            raise RuntimeError("no eligible nn.Linear layers found")
        target = target.cuda()
        backend_name = "bitsandbytes-int8" if method == "int8" else "bitsandbytes-nf4"

    elif backend == "simulated":
        target, n = _simulated(model, method, group_size, skip, inplace)
        bits = 4 if method == "int4" else 8
        gr = group_report(target, group_size, skip)
        backend_name = ("simulated-int%d-group%s"
                        % (bits, "none" if group_size is None
                           else str(group_size)))
        extra = {
            "simulated": True,
            "group_size": group_size,
            "grouping": gr,
            "what_it_is": (
                "a symmetric round-to-nearest quantize/dequantize of the "
                "weights. What it measures is the cost of the rounding"),
            "size_change_mb": 0.0,
            "speedup": (
                "none by construction: the weights are rounded and kept in "
                "their own dtype, so the tensors have the same shapes and a "
                "dense kernel does the same arithmetic. A real %d-bit "
                "saving needs a packed format and a kernel that reads it"
                % bits),
            "calibration": (
                "none: round-to-nearest. GPTQ and AWQ fit the rounding to "
                "activation statistics and should do better, so read this "
                "as an upper bound on the damage %d bits do" % bits),
        }

    elif backend == "torch_ao":
        if method != "int8":
            raise RuntimeError("torch.ao dynamic quantization has no int4 path")
        logger.warning(DYNAMIC_INT8_WARNING)
        source = model if inplace else copy.deepcopy(model)
        target = source.cpu().float().eval()
        _conv1d_to_linear(target, skip)
        # Spec by module *name*, not by type: passing {nn.Linear} quantizes every
        # linear layer including the output head, silently ignoring `skip`.
        names = [n for n, m in target.named_modules()
                 if isinstance(m, nn.Linear) and not _skipped(n, skip)]
        if not names:
            raise RuntimeError("no eligible nn.Linear layers found")
        spec = {name: torch.ao.quantization.default_dynamic_qconfig for name in names}
        target = torch.ao.quantization.quantize_dynamic(target, spec, dtype=torch.qint8)
        n = len(names)
        backend_name = "torch-dynamic-int8"
        extra = {"simulated": False,
                 "measured_cost_on_a_decoder": DYNAMIC_INT8_WARNING}

    else:  # pragma: no cover - guarded by the caller
        raise RuntimeError(f"unknown backend '{backend}'")

    try:
        target._sal_quantization = {"method": method, "backend": backend_name,
                                    "layers_quantized": n, **extra}
    except Exception:  # noqa: BLE001 — some modules forbid attribute assignment
        pass
    logger.info(f"Quantized {n} linear layer(s) with {backend_name}.")
    return target


def model_size_mb(model) -> float:
    """Total tensor bytes in MB. Quantized parameters report packed storage."""
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    return total / 1e6


def quantize_info(model) -> dict:
    """What quantization would cost and save for this model, without running it.

    Sizes for the methods whose backends are unavailable are still reported —
    they are arithmetic, not measurements — but ``backends_available`` tells you
    which ones you can actually produce here.
    """
    original = model_size_mb(model)

    # Only linear weights get quantized; everything else keeps its dtype.
    skip = DEFAULT_SKIP
    quantizable_bytes = 0
    for name, mod in model.named_modules():
        is_linear = isinstance(mod, nn.Linear) or type(mod).__name__ == "Conv1D"
        if not is_linear or _skipped(name, skip):
            continue
        w = getattr(mod, "weight", None)
        if w is not None:
            quantizable_bytes += w.numel() * w.element_size()

    elem = next((p.element_size() for p in model.parameters()), 4)
    other = original - quantizable_bytes / 1e6
    return {
        "original_size_mb": round(original, 1),
        "int8_size_mb": round(other + (quantizable_bytes / elem) / 1e6, 1),
        "int4_size_mb": round(other + (quantizable_bytes / elem * 0.5) / 1e6, 1),
        "quantizable_mb": round(quantizable_bytes / 1e6, 1),
        "backends_available": available_backends("int8"),
        "int4_available": bool(available_backends("int4")),
        "auto_would_use": auto_backends("int8"),
        "auto_would_use_int4": auto_backends("int4"),
        "sizes_are_arithmetic": (
            "int8_size_mb and int4_size_mb are what a PACKED format would "
            "hold. backend='simulated' is a round trip and holds the "
            "original bytes, so it reaches neither figure and reports a "
            "size change of zero; backend='bitsandbytes' does"),
        "excluded_from_auto": {"torch_ao": DYNAMIC_INT8_WARNING},
    }
