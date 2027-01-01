"""Tests for head slicing (CPU, tiny model fixture)."""
import io
import re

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



def test_verification_moves_the_batch_to_the_MODELS_device(tiny_model, probe_data):
    """**The executable floor for a defect only a GPU can show.**

    `_forward_logits` fed the caller's batch straight to the model. With the
    model on a GPU and the batch on the CPU that raises from the token
    embedding's index_select, before any slicing code runs, and it is what a
    user gets from `slice_heads(..., verify=...)` on a GPU model with an
    ordinary CPU-built dataset.

    On a CPU-only runner `.to("cpu")` is a no-op, so this cannot reproduce
    the fault. What it CAN do is execute the path and prove the move
    happens: the batch the model receives is recorded by a hook, and its
    device is asserted against the model's own. On a GPU runner the same
    test is the real one. See `test_verification_on_a_GPU_model_with_a_CPU_
    batch` below for the reproduction; the campaign that found it runs the
    same path on a real accelerator.
    """
    import sal.slicing as S

    seen = {}

    def spy(mod, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if isinstance(ids, torch.Tensor):
            seen["device"] = ids.device
        return None

    h = tiny_model.register_forward_pre_hook(spy, with_kwargs=True)
    try:
        S._forward_logits(tiny_model, probe_data[0])
    finally:
        h.remove()

    assert "device" in seen, (
        "the model was never called, so this test proves nothing about the "
        "device of what it received")
    assert seen["device"] == next(tiny_model.parameters()).device


@pytest.mark.integration
def test_verification_on_a_GPU_model_with_a_CPU_batch(tiny_model, probe_data):
    """The reproduction. Marked integration because it needs an accelerator;
    it is the only form in which this defect is visible, and the CPU test
    above is its executable floor rather than its substitute."""
    if not torch.cuda.is_available():
        pytest.skip("needs an accelerator: on CPU the move is a no-op and "
                    "the fault cannot be reproduced at all")
    import sal.slicing as S
    gpu = tiny_model.to("cuda")
    cpu_batch = {k: v.to("cpu") for k, v in probe_data[0].items()}
    out = S._forward_logits(gpu, cpu_batch)
    assert out.device.type == "cuda"


# ------------------------------------------- the measured verify tolerance

class _Fixed(torch.nn.Module):
    """A model whose forward returns a tensor we choose.

    `_verify_against` calls `_forward_logits(sliced, batch)`, so the only way
    to EXECUTE the real threshold arithmetic against a chosen deviation is to
    choose what the sliced model returns. Nothing here is mocked: the
    comparison, the scale, the threshold and the raise are the shipped code.
    """

    def __init__(self, out):
        super().__init__()
        self.out = out
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, **kw):
        return self.out


def _verify(diff_abs, scale=23.053, dtype=torch.float32, **kw):
    """Run the shipped check on a reference of `scale` with `diff_abs` added."""
    import sal.slicing as S

    ref = torch.full((1, 2, 4), scale, dtype=dtype)
    got = ref.clone()
    got[0, 0, 0] = scale + diff_abs
    return S._verify_against(_Fixed(got), ref, {"input_ids": torch.zeros(1, 2,
                                                dtype=torch.long)},
                             atol=1e-5, **kw)


def test_the_MEASURED_float32_deviation_PASSES_the_new_threshold():
    """**The defect this fixes.**

    LUMI job 24517283, SmolLM2-1.7B, 8 of 32 query heads from each of 24
    layers, three batches: worst float32 deviation **7.4887e-04 at a
    reference scale of 23.053**, i.e. 3.2e-5 relative. The old shipped
    threshold was 1e-5 + 1e-5*23.053 = 2.4053e-04, so `CompressionPipeline`
    raised `SlicingError` on a correctly sliced model. float64 on the same
    comparison agrees EXACTLY (0.0 on 3/3), which is how we know the
    bookkeeping was never the fault.
    """
    _verify(7.4887e-04)                      # must not raise


def test_a_deviation_TEN_TIMES_LARGER_still_raises():
    """A margin of about three, not a blank cheque. Ten times the measured
    worst case is 7.4887e-03 against a threshold of 1e-5 + 1e-4*23.053 =
    2.3063e-03, so it still raises, and a real bookkeeping fault moves
    outputs by O(0.1) relative, three orders of magnitude further out."""
    with pytest.raises(SlicingError) as e:
        _verify(7.4887e-03)
    assert "max abs diff" in str(e.value)


def test_float64_is_UNCHANGED_and_still_strict():
    """At float64 slicing and masking are the same arithmetic and were
    measured bit-identical, so nothing there needs loosening. The same
    deviation that passes at float32 must raise at float64."""
    import sal.slicing as S

    assert S._default_rtol(torch.float64) == 1e-5
    assert S._default_rtol(torch.float32) == 1e-4
    assert S._default_rtol(torch.bfloat16) == 1e-4
    with pytest.raises(SlicingError):
        _verify(7.4887e-04, dtype=torch.float64)
    _verify(0.0, dtype=torch.float64)        # exact agreement still passes


def test_an_EXPLICIT_rtol_is_honoured_including_a_tighter_one():
    """A default that silently overrode a caller's own figure would be worse
    than the figure it replaces."""
    with pytest.raises(SlicingError):
        _verify(7.4887e-04, rtol=1e-5)
    _verify(7.4887e-03, rtol=1e-3)


def test_the_dtype_is_read_from_the_REFERENCE_not_the_comparison():
    """The comparison casts both sides to float32, so reading the dtype after
    that would make every model look like float32 and silently loosen
    float64. The read happens before any cast."""
    import sal.slicing as S

    ref = torch.full((1, 2, 4), 23.053, dtype=torch.float64)
    got = ref.clone()
    got[0, 0, 0] += 7.4887e-04
    with pytest.raises(SlicingError) as e:
        S._verify_against(_Fixed(got), ref,
                          {"input_ids": torch.zeros(1, 2, dtype=torch.long)},
                          atol=1e-5)
    # 1e-5 + 1e-5*23.053 = 2.4053e-04, the strict float64 threshold.
    assert "0.000241" in str(e.value) or "2.41e-04" in str(e.value), str(e.value)


def test_a_REDUCED_PRECISION_refusal_names_the_precision_not_the_architecture():
    """**A correct slice in bfloat16 must not be sent to the issue tracker.**

    Measured on a 7B grouped-query decoder loaded in bfloat16: the same
    slice of the same model read exactly 0.0 against its masked reference
    in float64 and 0.0 in float32, and 0.85 against a 2.09e-04 threshold in
    bfloat16 -- rounding accumulated over 28 layers, with the head
    bookkeeping provably right. The old message told that caller the
    architecture was probably unhandled and asked for a bug report.

    So the refusal now names the precision it computed in, says rounding
    alone can do this, and gives the caller the three things that actually
    separate the two cases. It still ends by pointing at the bookkeeping,
    because a float32 run that also fails IS that case.
    """
    for dtype in (torch.bfloat16, torch.float16):
        with pytest.raises(SlicingError) as e:
            _verify(0.85, scale=19.9, dtype=dtype)
        msg = str(e.value)
        assert str(dtype) in msg, msg
        assert "reduced precision" in msg
        assert "rounding alone" in msg
        assert "loaded in float32" in msg
        assert "compare in float64" in msg
        assert "without passing verify_input" in msg
        # **The numbers are still there, and still the shipped arithmetic.**
        # Not asserted as "0.85": in bfloat16 the fixture's own reference
        # cannot hold 19.9 + 0.85 and the shipped comparison reads 0.875,
        # which is the rounding this message exists to explain, arriving in
        # the test's own setup. The contract is that both figures survive
        # into the text where a reader and a parser expect them.
        assert re.search(r"max abs diff [0-9.e+-]+ > [0-9.e+-]+, "
                         r"reference scale [0-9.e+-]+\)", msg), msg
        # And the bookkeeping is named as the OTHER case, conditionally.
        assert "If it also fails in float32" in msg


def test_a_FULL_PRECISION_refusal_is_UNCHANGED():
    """The new branch is reached on the reference's dtype and nowhere else.
    A float32 or float64 mismatch of this size is the bookkeeping case, and
    its message must not start hedging about rounding."""
    for dtype in (torch.float32, torch.float64):
        with pytest.raises(SlicingError) as e:
            _verify(0.85, scale=19.9, dtype=dtype)
        msg = str(e.value)
        assert "reduced precision" not in msg
        assert msg.endswith("please report the model type.")
        # float32 and float64 hold the figure exactly, so here it IS 0.85.
        assert "max abs diff 0.85 >" in msg
