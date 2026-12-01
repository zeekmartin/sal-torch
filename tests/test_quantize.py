"""Tests for the quantization wrapper (CPU, tiny model fixture)."""
import pytest
import torch
import torch.nn as nn

from sal.quantize import (DEFAULT_SKIP, QuantizationError, available_backends,
                          has_bitsandbytes, model_size_mb, quantize, quantize_info)

HAS_BNB = has_bitsandbytes()
HAS_CUDA = torch.cuda.is_available()


def _batch(bs=2, sl=16):
    torch.manual_seed(0)
    return {"input_ids": torch.randint(0, 100, (bs, sl))}


def test_int8_wrapper(tiny_model):
    """The documented default call, and what it buys as of v0.8.0.

    It used to resolve to `torch.ao` dynamic INT8 on any machine without
    bitsandbytes, which shrinks the model and costs +2.8469 nats on a
    decoder. `auto` now resolves to the simulated group-128 round trip,
    which costs +0.0045 on the same cell and buys **no bytes at all** --
    and says so in its own record rather than leaving the caller to notice
    that the size did not move.
    """
    before = model_size_mb(tiny_model)
    q = quantize(tiny_model, method="int8")
    assert q._sal_quantization["method"] == "int8"
    assert q._sal_quantization["layers_quantized"] > 0
    if q._sal_quantization.get("simulated"):
        assert q._sal_quantization["size_change_mb"] == 0.0
        assert abs(model_size_mb(q) - before) < 1e-9
    else:
        assert model_size_mb(q) < before
    with torch.no_grad():
        out = q(**_batch())
    assert out.logits.shape == (2, 16, 100)
    assert torch.isfinite(out.logits).all()


def test_the_backend_that_really_shrinks_the_model_still_does(tiny_model):
    """Named explicitly, since `auto` declines to choose it."""
    before = model_size_mb(tiny_model)
    q = quantize(tiny_model, method="int8", backend="torch_ao")
    assert model_size_mb(q) < before


def test_int8_leaves_original_untouched(tiny_model):
    quantize(tiny_model, method="int8")
    assert isinstance(tiny_model.transformer.h[0].attn.q_proj, nn.Linear)
    assert not hasattr(tiny_model, "_sal_quantization")


def test_output_head_is_not_quantized(tiny_model):
    """Quantizing the vocabulary projection costs more accuracy than it saves."""
    q = quantize(tiny_model, method="int8")
    assert isinstance(q.head, nn.Linear)
    assert type(q.head).__name__ == "Linear"


@pytest.mark.skipif(not (HAS_BNB and HAS_CUDA), reason="needs bitsandbytes + CUDA")
def test_int4_wrapper(tiny_model):
    before = model_size_mb(tiny_model)
    q = quantize(tiny_model, method="int4")
    assert model_size_mb(q) < before
    assert q._sal_quantization["backend"] == "bitsandbytes-nf4"


def test_int4_has_a_backend_without_bitsandbytes(tiny_model):
    """This test asserted the opposite until v0.8.0, and the old assertion
    was the defect.

    `quantize(method="int4")` raised on any machine without CUDA plus
    bitsandbytes -- which is the hardware every INT4 figure this project
    publishes was measured on, so the documented call could not reproduce
    the documented column. The simulated round trip is that column, shipped,
    and it names itself a simulation.
    """
    q = quantize(tiny_model, method="int4")
    rec = q._sal_quantization
    assert rec["method"] == "int4"
    if not (HAS_BNB and HAS_CUDA):
        assert rec["simulated"] is True
        assert "cost of the rounding" in rec["what_it_is"]


def test_auto_backend_selects_available(tiny_model):
    q = quantize(tiny_model, method="int8", backend="auto")
    expected = ("bitsandbytes-int8" if (HAS_BNB and HAS_CUDA)
                else "simulated-int8-group128")
    assert q._sal_quantization["backend"] == expected


def test_explicit_backend_error_names_the_backend(tiny_model):
    with pytest.raises(QuantizationError, match="torch_ao"):
        quantize(tiny_model, method="int4", backend="torch_ao")


def test_invalid_arguments(tiny_model):
    with pytest.raises(ValueError, match="method"):
        quantize(tiny_model, method="int2")
    with pytest.raises(ValueError, match="backend"):
        quantize(tiny_model, method="int8", backend="gptq")


def test_available_backends():
    b8 = available_backends("int8")
    assert "torch_ao" in b8              # available, just not chosen by auto
    assert "simulated" in b8
    b4 = available_backends("int4")
    assert "torch_ao" not in b4          # no int4 path in torch.ao
    assert "simulated" in b4             # and this is why int4 now works
    if HAS_BNB and HAS_CUDA:
        assert "bitsandbytes" in b8 and "bitsandbytes" in b4


def test_quantize_info(tiny_model):
    info = quantize_info(tiny_model)
    assert info["original_size_mb"] > 0
    assert info["int8_size_mb"] < info["original_size_mb"]
    assert info["int4_size_mb"] < info["int8_size_mb"]
    assert "backends_available" in info
    assert isinstance(info["int4_available"], bool)


def test_quantize_info_excludes_the_head(tiny_model):
    """The skipped output head must not be counted as quantizable savings."""
    info = quantize_info(tiny_model)
    head_mb = tiny_model.head.weight.numel() * tiny_model.head.weight.element_size() / 1e6
    assert info["quantizable_mb"] < info["original_size_mb"] - head_mb + 1e-6


def test_skip_list_is_respected(tiny_model):
    q = quantize(tiny_model, method="int8", skip=DEFAULT_SKIP + ("q_proj",))
    assert isinstance(q.transformer.h[0].attn.q_proj, nn.Linear)
    assert type(q.transformer.h[0].attn.q_proj).__name__ == "Linear"
    # Something else still got quantized.
    assert q._sal_quantization["layers_quantized"] > 0
