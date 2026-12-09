"""Tests for head slicing (CPU, tiny model fixture)."""
import io

import pytest
import torch

from sal.slicing import (SlicingError, head_savings, slice_heads, verify_slicing)


def _batch(bs=2, sl=16):
    torch.manual_seed(0)
    return {"input_ids": torch.randint(0, 100, (bs, sl))}


def _uniform(layers=4, heads=(1, 5)):
    """Remove the same heads from every layer — the only shape slicing accepts."""
    return [(layer, h) for layer in range(layers) for h in heads]


def test_slice_removes_heads(tiny_model):
    attn = tiny_model.transformer.h[0].attn
    assert attn.q_proj.weight.shape == (64, 64)
    assert attn.out_proj.weight.shape == (64, 64)

    sliced = slice_heads(tiny_model, _uniform())
    a = sliced.transformer.h[0].attn
    # 8 heads -> 6, head_dim stays 8: Q/K/V lose rows, O loses columns.
    assert a.q_proj.weight.shape == (48, 64)
    assert a.k_proj.weight.shape == (48, 64)
    assert a.v_proj.weight.shape == (48, 64)
    assert a.out_proj.weight.shape == (64, 48)
    assert a.nh == 6
    assert a.hd == 8          # head_dim must not change


def test_sliced_output_matches_masked(tiny_model):
    batch = _batch()
    remove = _uniform()
    sliced = slice_heads(tiny_model, remove, verify_input=batch)
    # Bit-exact on a model this small: slicing and masking are the same arithmetic.
    assert verify_slicing(tiny_model, sliced, remove, batch) < 1e-5


def test_slicing_leaves_the_original_untouched(tiny_model):
    batch = _batch()
    with torch.no_grad():
        before = tiny_model(**batch).logits.clone()
    slice_heads(tiny_model, _uniform())
    assert tiny_model.config.num_attention_heads == 8
    assert tiny_model.transformer.h[0].attn.q_proj.weight.shape == (64, 64)
    with torch.no_grad():
        assert torch.allclose(tiny_model(**batch).logits, before)


def test_config_updated(tiny_model):
    assert tiny_model.config.num_attention_heads == 8
    sliced = slice_heads(tiny_model, _uniform())
    assert sliced.config.num_attention_heads == 6


def test_sliced_model_runs(tiny_model):
    sliced = slice_heads(tiny_model, _uniform())
    batch = _batch()
    with torch.no_grad():
        out = sliced(**batch)
    assert out.logits.shape == (2, 16, 100)
    assert torch.isfinite(out.logits).all()
    # The whole point: no hooks left anywhere.
    for block in sliced.transformer.h:
        assert not block.attn.out_proj._forward_pre_hooks
        assert not block.attn.out_proj._forward_hooks


def test_roundtrip_save_load(tiny_model, tmp_path):
    """A sliced model must survive serialization and stay standalone."""
    sliced = slice_heads(tiny_model, _uniform())
    batch = _batch()
    with torch.no_grad():
        expected = sliced(**batch).logits.clone()

    buf = io.BytesIO()
    torch.save(sliced, buf)
    buf.seek(0)
    reloaded = torch.load(buf, weights_only=False)

    with torch.no_grad():
        assert torch.allclose(reloaded(**batch).logits, expected)
    assert reloaded.config.num_attention_heads == 6
    assert reloaded.transformer.h[0].attn.q_proj.weight.shape == (48, 64)


def test_parameter_count_drops(tiny_model):
    before = sum(p.numel() for p in tiny_model.parameters())
    sliced = slice_heads(tiny_model, _uniform())
    after = sum(p.numel() for p in sliced.parameters())
    assert after < before
    # Prediction must match what actually happened.
    assert head_savings(tiny_model, 2)["removed_params"] == before - after


def test_non_uniform_removal_rejected(tiny_model):
    with pytest.raises(SlicingError, match="same number of heads"):
        slice_heads(tiny_model, [(0, 1), (1, 2), (1, 3), (2, 0), (3, 0)])


def test_out_of_range_rejected(tiny_model):
    with pytest.raises(SlicingError, match="Layer index out of range"):
        slice_heads(tiny_model, [(9, 1)])
    with pytest.raises(SlicingError, match="Head index out of range"):
        slice_heads(tiny_model, [(layer, 99) for layer in range(4)])


def test_removing_every_head_rejected(tiny_model):
    with pytest.raises(SlicingError, match="Cannot remove all"):
        slice_heads(tiny_model, [(layer, h) for layer in range(4) for h in range(8)])


def test_empty_removal_rejected(tiny_model):
    with pytest.raises(SlicingError, match="Nothing to remove"):
        slice_heads(tiny_model, [])


def test_grouped_query_attention_rejected(tiny_model):
    """GQA ties query heads to shared KV heads; slicing must refuse, not guess."""
    tiny_model.config.num_key_value_heads = 4      # 8 query heads over 4 KV heads
    try:
        with pytest.raises(SlicingError, match="grouped-query"):
            slice_heads(tiny_model, _uniform())
    finally:
        del tiny_model.config.num_key_value_heads


def test_the_grouped_refusal_says_where_slicing_a_group_aligned_set_lives(
        tiny_model):
    """A refusal that offers nothing is a dead end.

    The message names the public mapping a caller can use to find out whether
    a selection falls on whole groups at all, and says that the slicing itself
    is part of the commercial extension. Open-core boundary, 2026-12-01:
    physical slicing that delivers size and speed is not in this package.
    """
    tiny_model.config.num_key_value_heads = 4
    try:
        with pytest.raises(SlicingError) as e:
            slice_heads(tiny_model, _uniform())
    finally:
        del tiny_model.config.num_key_value_heads
    msg = str(e.value)
    assert "sal.kv_groups.kv_group_map" in msg
    assert "commercial extension" in msg
    # And it stays a refusal: no return value, nothing rounded.
    assert "refuses" in msg


def test_slice_fraction_of_heads(tiny_model):
    """Removing a single head per layer works as well as several."""
    sliced = slice_heads(tiny_model, [(layer, 0) for layer in range(4)], verify_input=_batch())
    assert sliced.config.num_attention_heads == 7
    assert sliced.transformer.h[0].attn.q_proj.weight.shape == (56, 64)


# --------------------------------------------------------------------------
# A llama-style attention module, which the tiny GPT-2-like fixture is not.
# --------------------------------------------------------------------------
def _tiny_mha_qwen(num_heads=8, hidden=32):
    """Qwen2 with one key/value head per query head: plain MHA.

    Not grouped, so `slice_heads` must handle it -- and this family keeps
    the concatenated attention width in `self.hidden_size` and reshapes the
    attention output with it, which the GPT-2-like fixture does not. That
    difference is a defect this suite could not see until now.
    """
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    cfg = tf.Qwen2Config(vocab_size=32, hidden_size=hidden,
                         intermediate_size=hidden * 2, num_hidden_layers=1,
                         num_attention_heads=num_heads,
                         num_key_value_heads=num_heads,
                         max_position_embeddings=32)
    torch.manual_seed(0)
    m = tf.Qwen2ForCausalLM(cfg).to(torch.float32)
    m.config._attn_implementation = "eager"
    m.eval()
    return m


def test_a_llama_style_model_runs_after_slicing():
    """Regression: the sliced model must FORWARD, not merely have shapes.

    Before the attention-width fix this raised
    ``RuntimeError: shape '[1, 6, 32]' is invalid for input of size 96``
    on the first forward, because the module reshapes its attention output
    with ``self.hidden_size`` and that attribute still said 32 after the
    concatenated width had become 16.
    """
    import torch
    model = _tiny_mha_qwen()
    ids = torch.randint(0, 32, (1, 6))
    sliced = slice_heads(model, [(0, h) for h in (0, 1, 2, 3)])
    with torch.no_grad():
        out = sliced(ids).logits
    assert out.shape == (1, 6, 32)
    attn = sliced.model.layers[0].self_attn
    assert attn.hidden_size == 4 * (32 // 8), (
        "the attention module's own width must follow the slice")
    assert sliced.config.num_attention_heads == 4


def test_a_llama_style_slice_matches_the_masked_model():
    """And it matches masking, which is what `verify_input` checks."""
    import torch
    model = _tiny_mha_qwen()
    ids = torch.randint(0, 32, (1, 6))
    sliced = slice_heads(model, [(0, h) for h in (4, 5, 6, 7)],
                         verify_input=ids)
    assert sliced.config.num_attention_heads == 4


def test_an_attribute_that_is_not_the_attention_width_is_left_alone(
        tiny_model):
    """The guard is a measurement, not a name match.

    A module carrying `hidden_size` that does NOT equal
    ``num_heads * head_dim`` means something else by it, and slicing must
    not rewrite it.
    """
    from sal import arch_support
    from sal.slicing import _retarget
    mod = arch_support.get_attention_modules(tiny_model)[0]
    mod.hidden_size = 999
    _retarget(mod, 8, 4, 8)
    assert mod.hidden_size == 999
    mod.hidden_size = 8 * 8
    _retarget(mod, 8, 4, 8)
    assert mod.hidden_size == 4 * 8

