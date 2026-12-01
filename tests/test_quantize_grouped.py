# -*- coding: utf-8 -*-
"""The simulated group-wise round trip, and what `backend="auto"` picks now.

Two release items meet here. One is that ``int4`` had no backend at all
outside CUDA plus bitsandbytes, so the documented example raised on the
hardware this project's own INT4 column was measured on. The other is that
``"auto"`` fell through to ``torch.ao`` dynamic INT8, which is "always
available with torch" and costs **+2.8469 nats** on a decoder against
**+0.0045** for the grouped simulation.

Cardinal rule 11: every test runs the path. The bit-identity claim is checked
against the formula recomputed here from the weights, not against a stored
number, so a failure says which side moved.
"""
from __future__ import annotations

import logging

import pytest
import torch
import torch.nn as nn

from sal.quantize import (AUTO_ORDER, DEFAULT_GROUP_SIZE,
                          DYNAMIC_INT8_WARNING, QuantizationError,
                          auto_backends, available_backends,
                          fake_quantize_weight_grouped, group_report,
                          has_bitsandbytes, model_size_mb, quantize,
                          quantize_info)

HAS_BNB = has_bitsandbytes()
HAS_CUDA = torch.cuda.is_available()
BNB = HAS_BNB and HAS_CUDA


def _published_per_channel(w: torch.Tensor, bits: int) -> torch.Tensor:
    """``run_sal_qat_prototype.fake_quantize_weight``, recomputed here.

    Five lines, restated rather than imported, because the script imports
    transformers and this assertion must RUN in a CI job that installs only
    ``[dev,reports,crypto]``. ``test_the_published_function_agrees_when_it_is
    _importable`` below does the import when it can, so the restatement is
    checked against the original rather than trusted.
    """
    qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    flat = w.reshape(w.shape[0], -1)
    scale = flat.abs().amax(dim=1, keepdim=True) / ((qmax - qmin) / 2)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(flat / scale), qmin, qmax)
    return (q * scale).reshape(w.shape)


# ------------------------------------------------------- the grid, bit for bit
@pytest.mark.parametrize("bits", [4, 8])
def test_one_group_per_row_is_bit_identical_to_the_published_column(bits):
    """``group_size=None`` must reproduce the per-channel row exactly.

    At ``atol=0.0``, not "close": the two atlas rows differ in one parameter
    and are therefore a grouping comparison. If they differed in the grid as
    well they would be comparing two things at once.
    """
    torch.manual_seed(1)
    w = torch.randn(32, 384)
    got = fake_quantize_weight_grouped(w, bits, group_size=None)
    want = _published_per_channel(w, bits)
    assert torch.equal(got, want)


@pytest.mark.parametrize("bits", [4, 8])
def test_a_group_as_wide_as_the_row_is_also_the_per_channel_row(bits):
    torch.manual_seed(2)
    w = torch.randn(8, 64)
    assert torch.equal(fake_quantize_weight_grouped(w, bits, 64),
                       _published_per_channel(w, bits))
    assert torch.equal(fake_quantize_weight_grouped(w, bits, 4096),
                       _published_per_channel(w, bits))


def test_the_published_function_agrees_when_it_is_importable():
    """The restatement above, checked against the original.

    Skipped where transformers is absent, so it is a SUPPLEMENT to the
    unconditional tests rather than the only coverage of the claim.
    """
    import importlib.util
    from pathlib import Path
    pytest.importorskip("transformers")
    script = (Path(__file__).resolve().parents[1] / "scripts"
              / "run_sal_qat_prototype.py")
    spec = importlib.util.spec_from_file_location("_rsqp", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(3)
    w = torch.randn(16, 128)
    for bits in (4, 8):
        assert torch.equal(_published_per_channel(w, bits),
                           mod.fake_quantize_weight(w, bits))


def test_grouping_at_128_is_closer_to_the_original_than_per_channel():
    """The reason group 128 is the default, measured here at small scale.

    The campaign's figure is the real one: INT4 costs +0.2247 nats at group
    128 against +0.5539 per output channel on Qwen2.5-1.5B. What this test
    can assert cheaply is the mechanism behind it, that a scale per 128
    weights tracks the row better than one scale for the whole row.
    """
    torch.manual_seed(4)
    w = torch.randn(16, 512)
    # A row with one large outlier is the case grouping exists for: the
    # outlier sets the scale for the whole row when there is only one.
    w[:, 0] *= 40.0
    err_g = (fake_quantize_weight_grouped(w, 4, 128) - w).abs().mean()
    err_c = (fake_quantize_weight_grouped(w, 4, None) - w).abs().mean()
    assert float(err_g) < float(err_c)


def test_a_partial_group_gets_its_own_scale_and_is_counted():
    """A row of 300 at group 128 is two full groups and a remainder of 44."""
    torch.manual_seed(5)
    w = torch.randn(4, 300)
    out = fake_quantize_weight_grouped(w, 4, 128)
    assert out.shape == w.shape
    # The remainder must not have been folded into the last full group, which
    # would make that group 172 wide and the format a different one. Checked
    # by scaling the remainder alone: if it shared the previous group's
    # scale, changing only the remainder would change nothing in it.
    w2 = w.clone()
    w2[:, 256:] *= 100.0
    out2 = fake_quantize_weight_grouped(w2, 4, 128)
    assert torch.equal(out[:, :256], out2[:, :256])
    assert not torch.equal(out[:, 256:], out2[:, 256:] / 100.0)


def test_an_all_zero_row_survives_rather_than_becoming_nan():
    """Exactly what this package produces when it masks heads or neurons."""
    w = torch.zeros(4, 256)
    w[1] = torch.randn(256)
    out = fake_quantize_weight_grouped(w, 4, 128)
    assert torch.isfinite(out).all()
    assert float(out[0].abs().sum()) == 0.0


def test_an_undefined_bit_width_is_refused():
    with pytest.raises(QuantizationError, match="4 and 8 bits"):
        fake_quantize_weight_grouped(torch.randn(2, 8), 3, 4)


def test_a_non_positive_group_size_is_refused():
    with pytest.raises(QuantizationError, match="group_size must be"):
        fake_quantize_weight_grouped(torch.randn(2, 256), 4, 0)


# -------------------------------------------------------------- group_report
def test_the_report_counts_the_scales_the_format_would_store(tiny_model):
    """The scale count is the real cost of grouping and the thing a size
    claim would have to pay for."""
    r = group_report(tiny_model, 128)
    assert r["group_size"] == 128
    assert r["layers_quantized"] > 0
    assert r["scales_grouped"] >= r["scales_per_channel"]
    assert r["scale_overhead_ratio"] >= 1.0
    assert "INPUT dimension" in r["grouped_along"]
    none = group_report(tiny_model, None)
    assert none["scales_grouped"] == none["scales_per_channel"]
    assert none["scale_overhead_ratio"] == 1.0


def test_the_report_excludes_the_output_head(tiny_model):
    """The head is never quantized, so it is never counted either."""
    r = group_report(tiny_model, 128)
    names = [n for n, m in tiny_model.named_modules()
             if isinstance(m, nn.Linear)]
    assert r["layers_quantized"] == len(names) - 1      # `head` is skipped


# ------------------------------------------------------------ what auto picks
def test_auto_never_offers_torch_ao():
    """M7. The whole item in one assertion."""
    assert "torch_ao" not in AUTO_ORDER
    assert "torch_ao" not in auto_backends("int8")
    assert "torch_ao" not in auto_backends("int4")


def test_auto_resolves_to_the_simulation_without_bitsandbytes(tiny_model):
    if BNB:
        pytest.skip("bitsandbytes is available, so auto takes it first")
    q = quantize(tiny_model, method="int8", backend="auto")
    assert q._sal_quantization["backend"] == "simulated-int8-group128"
    assert q._sal_quantization["simulated"] is True


def test_int4_now_has_a_backend_everywhere(tiny_model):
    """Before v0.8.0 this call raised on any machine without CUDA plus
    bitsandbytes, which is the hardware every published INT4 figure in this
    project was measured on."""
    assert available_backends("int4")
    q = quantize(tiny_model, method="int4")
    assert q._sal_quantization["method"] == "int4"
    with torch.no_grad():
        out = q(input_ids=torch.randint(0, 100, (2, 16)))
    assert torch.isfinite(out.logits).all()


def test_the_default_group_is_128(tiny_model):
    assert DEFAULT_GROUP_SIZE == 128
    q = quantize(tiny_model, method="int4", backend="simulated")
    assert q._sal_quantization["group_size"] == 128
    assert q._sal_quantization["backend"].endswith("group128")


def test_group_size_none_is_recorded_as_the_per_channel_row(tiny_model):
    q = quantize(tiny_model, method="int4", backend="simulated",
                 group_size=None)
    assert q._sal_quantization["backend"] == "simulated-int4-groupnone"
    assert q._sal_quantization["group_size"] is None


# ------------------------------------------------- the simulation's own label
def test_the_simulation_refuses_a_size_or_speed_claim(tiny_model):
    before = model_size_mb(tiny_model)
    q = quantize(tiny_model, method="int4", backend="simulated")
    rec = q._sal_quantization
    assert rec["simulated"] is True
    assert rec["size_change_mb"] == 0.0
    assert rec["speedup"].startswith("none by construction")
    assert "round-to-nearest" in rec["calibration"]
    # And the model really is the same size, which is what makes the label
    # true rather than decorative.
    assert abs(model_size_mb(q) - before) < 1e-9


def test_the_simulation_changes_the_weights_it_claims_to_round(tiny_model):
    q = quantize(tiny_model, method="int4", backend="simulated")
    a = tiny_model.transformer.h[0].attn.q_proj.weight
    b = q.transformer.h[0].attn.q_proj.weight
    assert not torch.equal(a, b)
    # 4 bits over a group of 128: at most 16 distinct magnitudes per group.
    row = b[0, :128]
    assert len(torch.unique(row)) <= 16


def test_the_simulation_leaves_the_original_untouched(tiny_model):
    w = tiny_model.transformer.h[0].attn.q_proj.weight.detach().clone()
    quantize(tiny_model, method="int4", backend="simulated")
    assert torch.equal(tiny_model.transformer.h[0].attn.q_proj.weight, w)


def test_the_simulation_skips_the_output_head(tiny_model):
    w = tiny_model.head.weight.detach().clone()
    q = quantize(tiny_model, method="int4", backend="simulated")
    assert torch.equal(q.head.weight, w)


def test_inplace_does_not_copy(tiny_model):
    q = quantize(tiny_model, method="int8", backend="simulated", inplace=True)
    assert q is tiny_model


# --------------------------------------------------------- torch_ao, by name
def test_torch_ao_still_runs_and_says_what_it_costs(tiny_model, caplog):
    """Reachable, and loud. A caller may genuinely want the real dynamic
    kernel and the bytes it saves; what they may not have is the figure
    hidden from them."""
    with caplog.at_level(logging.WARNING, logger="sal.quantize"):
        q = quantize(tiny_model, method="int8", backend="torch_ao")
    assert q._sal_quantization["backend"] == "torch-dynamic-int8"
    assert q._sal_quantization["simulated"] is False
    assert "+2.8469 nats" in caplog.text
    assert "+2.8469 nats" in q._sal_quantization["measured_cost_on_a_decoder"]


def test_the_warning_names_both_numbers_and_the_alternative():
    assert "+2.8469 nats" in DYNAMIC_INT8_WARNING
    assert "+150.84" in DYNAMIC_INT8_WARNING
    assert "+0.0045" in DYNAMIC_INT8_WARNING
    assert "backend='simulated'" in DYNAMIC_INT8_WARNING


def test_torch_ao_has_no_int4_path_and_says_so(tiny_model):
    with pytest.raises(QuantizationError, match="torch_ao"):
        quantize(tiny_model, method="int4", backend="torch_ao")


# ------------------------------------------------------------------ the info
def test_quantize_info_says_what_auto_would_do(tiny_model):
    info = quantize_info(tiny_model)
    assert "simulated" in info["auto_would_use"]
    assert "simulated" in info["auto_would_use_int4"]
    assert "torch_ao" not in info["auto_would_use"]
    assert "torch_ao" in info["excluded_from_auto"]
    assert info["int4_available"] is True
    assert "round trip" in info["sizes_are_arithmetic"]
