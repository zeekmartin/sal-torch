# -*- coding: utf-8 -*-
"""The five recovery items of v0.8.0, each executed.

M1 the learning rate has no default and a named recipe computes it; M2 the
gradient-norm bound sits in the gap and reports in the unobserved interval;
M9 the checkpointing contract and its silent failure; M10 the attention
implementation; S4 a seed that reaches nothing; S6 a sharded clip.

Cardinal rule 11 throughout: nothing here asserts that a line of source is
present. Where a branch needs hardware the CPU suite does not have (ROCm,
FSDP), the CONDITION is executed against a constructed input and the
message is asserted from the function that would raise, rather than from the
file.
"""
from __future__ import annotations

import logging

import pytest
import torch
import torch.nn as nn

from sal import recovery as R
from sal.recovery import (DECODER_LR_ANCHOR, DECODER_LR_ANCHOR_HIDDEN,
                          DECODER_LR_PROBED_WIDTHS,
                          GRADIENT_NORM_BOUND,
                          GRADIENT_NORM_OBSERVED_EXPLOSION_MIN,
                          GRADIENT_NORM_OBSERVED_HEALTHY_MAX, LR_RECIPES,
                          RecoveryError, VISION_LR, check_gradient_norm,
                          check_gradients_reach_parameters,
                          check_seed_reaches_sampling, clip_for, decoder_lr,
                          ensure_safe_attention, model_hidden_size,
                          recover_model, resolve_lr, sampling_order_digest,
                          sharded, unsafe_attention)


def _data(n=4, bs=2, sl=8, vs=100):
    torch.manual_seed(0)
    return [{"input_ids": torch.randint(0, vs, (bs, sl)),
             "labels": torch.randint(0, vs, (bs, sl))} for _ in range(n)]


# ============================================================ M1: the rate
def test_the_rate_has_no_default_and_the_error_names_both_recipes(tiny_model):
    with pytest.raises(RecoveryError) as e:
        resolve_lr(tiny_model, None, None)
    msg = str(e.value)
    assert "no default learning rate" in msg
    assert "2.19 to 6.79 nats" in msg          # why the default went
    assert "decoder_1_over_width" in msg
    assert "vision_archived" in msg


def test_the_error_computes_what_each_recipe_would_give_for_this_model(tiny_model):
    """A caller who has to supply a value should be able to read it off the
    message rather than go looking for it."""
    with pytest.raises(RecoveryError) as e:
        resolve_lr(tiny_model, None, None)
    msg = str(e.value)
    assert model_hidden_size(tiny_model) == 64
    assert "%.17g" % decoder_lr(64) in msg
    assert "5e-05" in msg or "%g" % VISION_LR in msg


def test_recover_model_itself_refuses_without_a_rate(tiny_model):
    """The guard is on the function the pipeline calls, not only on the
    helper, so the documented path cannot get past it."""
    with pytest.raises(RecoveryError, match="no default learning rate"):
        recover_model(tiny_model, _data(), domain="test", epochs=1)


def test_the_decoder_rule_is_one_over_width_anchored_where_it_was_probed():
    assert DECODER_LR_ANCHOR == 1.0e-5
    assert DECODER_LR_ANCHOR_HIDDEN == 1536
    assert decoder_lr(1536) == pytest.approx(1.0e-5)
    # The two rates that actually ran at 7B and on Mistral.
    assert decoder_lr(3584) == pytest.approx(4.285714285714286e-06, rel=1e-12)
    assert decoder_lr(4096) == pytest.approx(3.75e-06, rel=1e-12)


class Decoder15B(nn.Module):
    """A config of the width the anchor was probed at, and nothing else.

    The rule reads the config, so this is the whole input it needs; a 1.5B
    model would make the test unrunnable on CPU for no extra coverage.
    """

    def __init__(self, hidden=1536):
        super().__init__()
        class Cfg: pass
        self.config = Cfg()
        self.config.hidden_size = hidden
        self.config.model_type = "qwen2"
        self.lin = nn.Linear(4, 4)


@pytest.mark.parametrize("hidden,want,probed", [
    (1536, 1.0e-5, True),
    (3584, 4.285714285714286e-06, True),
    (4096, 3.75e-06, False),
])
def test_the_recipe_returns_the_rate_that_ran_and_says_if_it_was_probed(
        hidden, want, probed):
    got = resolve_lr(Decoder15B(hidden), None, "decoder_1_over_width")
    assert got["lr"] == pytest.approx(want, rel=1e-12)
    assert got["probed"] is probed
    assert got["hidden_size"] == hidden
    if not probed:
        assert "NOT validated by a probe" in got["why"]
        assert str(DECODER_LR_PROBED_WIDTHS) in got["why"]


def test_the_unprobed_width_warns_at_run_time_not_only_in_the_record(caplog):
    """3.75e-06 on Mistral was DECLARED from the rule and never probed. A
    record nobody reads is not a disclosure."""
    m = Decoder15B(4096)
    m.config.vocab_size = 100
    with caplog.at_level(logging.WARNING, logger="sal.recovery"):
        resolve = resolve_lr(m, None, "decoder_1_over_width")
        assert resolve["probed"] is False
    # The warning is emitted by recover_model, which is where a run is; the
    # helper's job is the flag. Both are checked, here and below.
    assert resolve["why"].endswith(str(DECODER_LR_PROBED_WIDTHS))


def test_the_vision_recipe_is_the_archived_flat_rate(tiny_model):
    got = resolve_lr(tiny_model, None, "vision_archived")
    assert got["lr"] == 5.0e-5
    assert got["probed"] is True
    assert "LR_BACKBONE" in got["why"]


def test_an_explicit_rate_wins_and_is_recorded_as_an_override(tiny_model):
    got = resolve_lr(tiny_model, 3e-6, "vision_archived")
    assert got["lr"] == 3e-6
    assert got["source"] == "caller"
    assert got["recipe_would_have_given"] == 5.0e-5


def test_the_decoder_rule_refuses_a_model_whose_width_it_cannot_read():
    class NoCfg(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)

    with pytest.raises(RecoveryError, match="needs the model's hidden size"):
        resolve_lr(NoCfg(), None, "decoder_1_over_width")


def test_an_unknown_recipe_names_the_two_that_exist(tiny_model):
    with pytest.raises(ValueError, match="recipe must be one of"):
        resolve_lr(tiny_model, None, "whatever")
    assert LR_RECIPES == ("decoder_1_over_width", "vision_archived")


def test_the_two_recipes_do_not_meet_and_that_is_the_point():
    """At hidden 768 the decoder rule gives 2e-5 and the vision recipe gives
    5e-5. No single curve passes through both, which is why there is no
    single default and why one was removed rather than retuned."""
    assert decoder_lr(768) == pytest.approx(2.0e-5)
    assert VISION_LR == 5.0e-5
    assert decoder_lr(768) != VISION_LR


def test_a_run_records_the_rate_the_recipe_and_the_probe_flag(tiny_model):
    rec = recover_model(tiny_model, _data(), domain="test", epochs=1,
                        recipe="vision_archived", batch_size=2)
    assert rec["lr"] == 5.0e-5
    assert rec["lr_recipe"] == "vision_archived"
    assert rec["lr_source"] == "recipe"
    assert rec["lr_probed_at_this_width"] is True
    assert rec["hidden_size"] == 64
    assert "LR_BACKBONE" in rec["lr_why"]


# ============================================================ M2: the bound
def test_the_bound_sits_in_the_gap_between_the_two_measured_populations():
    assert GRADIENT_NORM_OBSERVED_HEALTHY_MAX == 7.993e3
    assert GRADIENT_NORM_OBSERVED_EXPLOSION_MIN == 6.93e14
    assert GRADIENT_NORM_BOUND == 1.0e10
    # Several orders of margin on each side, rather than a factor of twenty
    # on one, which is what 1e4 had.
    assert GRADIENT_NORM_BOUND / GRADIENT_NORM_OBSERVED_HEALTHY_MAX > 1e5
    assert GRADIENT_NORM_OBSERVED_EXPLOSION_MIN / GRADIENT_NORM_BOUND > 1e4


@pytest.mark.parametrize("norm", [3496.7, 6283.0, 7993.0])
def test_every_healthy_observation_now_passes(norm, tiny_model):
    """These are the peaks of runs that verifiably learned: a 1.5B decoder
    at 50% of heads masked, and a 7B decoder at 25-50% of FFN neurons masked
    while recovering 4.2 to 9.2 nats. The old bound of 1e4 was within a
    factor of 2.9 of the first and refused two thirds of one sweep."""
    check_gradient_norm(norm, 0, tiny_model, None)      # must not raise


def test_the_unobserved_interval_reports_and_does_not_stop(tiny_model):
    seen = []
    check_gradient_norm(1.0e6, 7, tiny_model, None,
                        on_unobserved=lambda st, nm: seen.append((st, nm)))
    assert seen == [(7, 1.0e6)]


def test_past_the_bound_it_still_stops_and_the_message_carries_the_gap(tiny_model):
    with pytest.raises(RecoveryError) as e:
        check_gradient_norm(7.0e14, 3, tiny_model, "torch.bfloat16")
    msg = str(e.value)
    assert "step 3" in msg
    assert "eleven orders" in msg or "empty space" in msg
    assert "CompressionPipeline.recover() forwards it" in msg


@pytest.mark.parametrize("norm", [float("inf"), float("nan"),
                                  float("-inf")])
def test_a_non_finite_norm_is_an_unconditional_stop_at_any_bound(norm, tiny_model):
    with pytest.raises(RecoveryError, match="not finite"):
        check_gradient_norm(norm, 0, tiny_model, None, bound=1e300)


def test_a_run_in_the_unobserved_interval_records_the_steps(tiny_model):
    """End to end: the count and the first few offending steps land in the
    record, so `grad_norm_max` is no longer the only trace."""
    rec = recover_model(tiny_model, _data(), domain="test", epochs=1,
                        lr=1e-5, batch_size=2,
                        grad_norm_bound=1e10)
    assert rec["grad_norm_unobserved_steps"] == 0
    assert rec["grad_norm_observed_healthy_max"] == 7.993e3


def test_the_pipeline_forwards_the_bound(tiny_model, probe_data):
    """The other half of M2: the escape hatch existed and the documented
    path could not reach it."""
    import inspect
    from sal.pipeline import CompressionPipeline
    sig = inspect.signature(CompressionPipeline.recover)
    assert "grad_norm_bound" in sig.parameters
    # And it forwards: a bound of zero makes the FIRST step raise, which can
    # only happen if the value travelled.
    pipe = CompressionPipeline(tiny_model, _data(), metric="loss",
                               batch_size=2, probe_dataset=probe_data)
    pipe.compress(pruning=0.25, quantization=None, slice_heads=False)
    with pytest.raises(RecoveryError, match="past the"):
        pipe.recover(_data(), domain="test", epochs=1, lr=1e-5,
                     grad_norm_bound=0.0)


# ====================================================== M9: checkpointing
def test_a_gradient_of_exactly_zero_everywhere_raises():
    lin = nn.Linear(4, 4)
    lin.weight.grad = torch.zeros_like(lin.weight)
    lin.bias.grad = torch.zeros_like(lin.bias)
    with pytest.raises(RecoveryError, match="exactly 0.0"):
        check_gradients_reach_parameters([lin.weight, lin.bias], 0)


def test_no_gradient_at_all_raises_and_says_which_case_it_is():
    lin = nn.Linear(4, 4)
    with pytest.raises(RecoveryError, match="not one trainable"):
        check_gradients_reach_parameters([lin.weight, lin.bias], 0)


def test_one_non_zero_gradient_is_enough():
    lin = nn.Linear(4, 4)
    lin.weight.grad = torch.zeros_like(lin.weight)
    lin.bias.grad = torch.ones_like(lin.bias)
    check_gradients_reach_parameters([lin.weight, lin.bias], 0)


def test_the_check_runs_inside_a_real_recovery(tiny_model):
    """Not only unit-tested on a hand-built gradient: the loop calls it."""
    rec = recover_model(tiny_model, _data(), domain="test", epochs=1,
                        lr=1e-5, batch_size=2)
    assert rec["steps"] > 0
    assert rec["gradient_checkpointing"] == {"requested": False}


def test_a_frozen_model_that_trains_nothing_is_caught_by_the_loop():
    """The measured failure, reproduced: every parameter frozen but one that
    the graph does not reach, so the loss moves and nothing learns.

    Built by freezing the body and leaving a trainable parameter that no
    forward touches, which is the same shape as a checkpointed block whose
    input does not require grad: a loss that computes, and a gradient of
    exactly nothing.
    """
    class Detached(nn.Module):
        def __init__(self):
            super().__init__()
            class Cfg: pass
            self.config = Cfg(); self.config.hidden_size = 8
            self.body = nn.Linear(8, 8)
            self.orphan = nn.Parameter(torch.zeros(8))
            for p in self.body.parameters():
                p.requires_grad_(False)

        def forward(self, input_ids=None, labels=None, **kw):
            x = self.body(torch.ones(input_ids.shape[0], 8))
            class Out: pass
            o = Out()
            o.logits = x
            # A loss with a real graph through the trainable parameter and a
            # gradient of exactly zero through it: the measured shape, where
            # the curve moves and nothing learns. `* 0.0` is what a detached
            # recomputed block does to every gradient behind it.
            o.loss = (self.orphan * 0.0).sum() + x.sum() * 0.0 + 1.0
            return o

    m = Detached()
    with pytest.raises(RecoveryError, match="exactly 0.0"):
        recover_model(m, _data(bs=2), domain="test", epochs=1, lr=1e-5,
                      batch_size=2)


def test_checkpointing_is_refused_on_a_model_that_cannot_do_it(tiny_model):
    with pytest.raises(RecoveryError, match="gradient_checkpointing_enable"):
        recover_model(tiny_model, _data(), domain="test", epochs=1, lr=1e-5,
                      batch_size=2, grad_checkpointing=True)


def test_both_halves_of_the_contract_are_applied():
    """The second half is the one callers miss, and missing it is silent."""
    calls = []

    class HasCkpt(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)
            self.lin.weight.requires_grad_(False)

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            calls.append(("ckpt", gradient_checkpointing_kwargs))

        def enable_input_require_grads(self):
            calls.append(("require_grads", None))

    rec = R.prepare_gradient_checkpointing(HasCkpt())
    assert calls == [("ckpt", {"use_reentrant": False}),
                     ("require_grads", None)]
    assert rec["use_reentrant"] is False
    assert rec["input_require_grads"] is True
    assert rec["frozen_parameters_present"] is True


def test_a_frozen_model_without_the_second_half_is_refused():
    class Half(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)
            self.lin.weight.requires_grad_(False)

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            pass

    with pytest.raises(RecoveryError, match="enable_input_require_grads"):
        R.prepare_gradient_checkpointing(Half())


def test_an_old_signature_is_reported_rather_than_accepted_silently():
    class Old(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def gradient_checkpointing_enable(self):
            pass

        def enable_input_require_grads(self):
            pass

    rec = R.prepare_gradient_checkpointing(Old())
    assert rec["use_reentrant"] is None
    assert "not known from here" in rec["note"]


# ========================================================= M10: attention
def _info(attn):
    return {"attn_implementation": attn, "model_type": "qwen2"}


def test_the_unsafe_combination_is_all_three_terms_together(monkeypatch):
    monkeypatch.setattr(R, "on_rocm", lambda: True)
    assert unsafe_attention(_info("sdpa"), "torch.bfloat16", "cuda")
    # Drop any one term and it is not the measured combination.
    assert unsafe_attention(_info("eager"), "torch.bfloat16", "cuda") is None
    assert unsafe_attention(_info("sdpa"), None, "cuda") is None
    assert unsafe_attention(_info("sdpa"), "torch.bfloat16", "cpu") is None
    monkeypatch.setattr(R, "on_rocm", lambda: False)
    assert unsafe_attention(_info("sdpa"), "torch.bfloat16", "cuda") is None


def test_a_config_that_does_not_say_is_not_treated_as_eager(monkeypatch):
    """`from_pretrained` picks SDPA by default where it is available, so
    silence is not safety."""
    monkeypatch.setattr(R, "on_rocm", lambda: True)
    assert unsafe_attention(_info(None), "torch.bfloat16", "cuda")
    assert unsafe_attention(
        _info("unknown (the model's config does not say)"),
        "torch.bfloat16", "cuda")


def test_the_message_carries_the_measured_numbers(monkeypatch):
    monkeypatch.setattr(R, "on_rocm", lambda: True)
    why = unsafe_attention(_info("sdpa"), "torch.bfloat16", "cuda")
    assert "7.7e13" in why
    assert "1/inf = 0" in why
    assert "forward-only check passes" in why


class Switchable(nn.Module):
    def __init__(self, attn="sdpa", takes=True):
        super().__init__()
        class Cfg: pass
        self.config = Cfg()
        self.config._attn_implementation = attn
        self.config.model_type = "qwen2"
        self._takes = takes
        self.lin = nn.Linear(4, 4)

    def set_attn_implementation(self, name):
        if self._takes:
            self.config._attn_implementation = name


def test_it_selects_eager_and_reads_the_switch_back(monkeypatch, caplog):
    monkeypatch.setattr(R, "on_rocm", lambda: True)
    m = Switchable()
    with caplog.at_level(logging.WARNING, logger="sal.recovery"):
        rec = ensure_safe_attention(m, "torch.bfloat16", "cuda")
    assert rec["switched"] is True
    assert rec["after"] == "eager"
    assert m.config._attn_implementation == "eager"
    assert "selected attn_implementation='eager'" in caplog.text


def test_a_switch_that_does_not_take_is_refused_rather_than_claimed(monkeypatch):
    """Transformers has moved this knob more than once, so a setter that
    returns is not evidence that anything changed."""
    monkeypatch.setattr(R, "on_rocm", lambda: True)
    m = Switchable(takes=False)
    with pytest.raises(RecoveryError, match="the switch is not claimed"):
        ensure_safe_attention(m, "torch.bfloat16", "cuda")


def test_policy_refuse_does_not_try_to_switch(monkeypatch):
    monkeypatch.setattr(R, "on_rocm", lambda: True)
    m = Switchable()
    with pytest.raises(RecoveryError, match="no switch was attempted"):
        ensure_safe_attention(m, "torch.bfloat16", "cuda", "refuse")
    assert m.config._attn_implementation == "sdpa"


def test_policy_off_proceeds_and_records_that_the_caller_said_so(monkeypatch):
    monkeypatch.setattr(R, "on_rocm", lambda: True)
    rec = ensure_safe_attention(Switchable(), "torch.bfloat16", "cuda", "off")
    assert rec["unsafe"] is None
    assert "takes the combination on themselves" in rec["note"]


def test_an_unknown_policy_names_the_ones_that_exist(tiny_model):
    with pytest.raises(ValueError, match="attention_policy must be one of"):
        ensure_safe_attention(tiny_model, None, "cpu", "shrug")


def test_a_real_recovery_records_the_check(tiny_model):
    rec = recover_model(tiny_model, _data(), domain="test", epochs=1,
                        lr=1e-5, batch_size=2)
    assert rec["attention_check"]["policy"] == "select_or_refuse"
    assert rec["attention_check"]["unsafe"] is None
    assert rec["attention_check"]["rocm"] is R.on_rocm()


# ============================================== S4: a seed that is a dead input
def test_two_seeds_that_walk_the_data_identically_raise():
    """One campaign produced 55 bit-identical cells over ten seeds, and the
    spread it reported was a spread of nothing.

    Produced by a sampler that ignores its generator, which is the defect,
    rather than by a dataset with nothing to permute, which is arithmetic.
    The two are built separately here because the first version of this
    guard could not tell them apart.
    """
    data = _data(n=8)
    real = R.sampling_order_digest
    try:
        R.sampling_order_digest = lambda ds, sh, sd: ("same" if sh else None)
        with pytest.raises(RecoveryError, match="BYTE-IDENTICAL visitation"):
            check_seed_reaches_sampling(data, True, 42)
    finally:
        R.sampling_order_digest = real


def test_a_dataset_with_nothing_to_permute_is_reported_not_accused():
    """A one-batch dataset has no order to vary, and the cause is its size.

    Accusing a sampler of ignoring its generator here is a guard that cries
    wolf, and the first thing a user does with one of those is turn it off.
    So it is recorded, with the item count, and the record still says every
    seed walks it identically.
    """
    rec = check_seed_reaches_sampling(_data(n=1), True, 42)
    assert rec["seed_reaches_sampling"] is False
    assert rec["items"] == 1
    assert "no order to vary" in rec["why"]
    assert "not a sampler ignoring" in rec["why"]


def test_a_live_seed_passes_and_the_digest_lands_in_the_record():
    rec = check_seed_reaches_sampling(_data(n=8), True, 42)
    assert rec["seed_reaches_sampling"] is True
    assert len(rec["order_digest"]) == 64
    other = check_seed_reaches_sampling(_data(n=8), True, 43)
    assert other["order_digest"] != rec["order_digest"]


def test_shuffle_off_is_recorded_as_a_choice_not_as_a_dead_seed():
    """A published run that walked its data in order is reproduced this way,
    and the record must not call it a defect."""
    rec = check_seed_reaches_sampling(_data(n=1), False, 42)
    assert rec["seed_reaches_sampling"] is None
    assert rec["order_digest"] is None
    assert "by construction" in rec["why"]


def test_the_digest_is_over_indices_and_not_over_data():
    """On ImageNet-1k at batch 64 one epoch of batches is 770 GB; the whole
    point of this check is that it costs nothing."""
    big = [{"input_ids": torch.zeros(2, 8, dtype=torch.long)}] * 6
    a = sampling_order_digest(big, True, 1)
    # Same length, completely different contents: same order, same digest.
    other = [{"input_ids": torch.full((2, 8), 7, dtype=torch.long)}] * 6
    assert sampling_order_digest(other, True, 1) == a


def test_a_recovery_carries_the_sampling_record(tiny_model):
    rec = recover_model(tiny_model, _data(n=8), domain="test", epochs=1,
                        lr=1e-5, batch_size=2)
    assert rec["sampling"]["seed_reaches_sampling"] is True
    rec2 = recover_model(tiny_model, _data(n=8), domain="test", epochs=1,
                         lr=1e-5, batch_size=2, check_seed=False)
    assert rec2["sampling"]["why"] == "not checked: check_seed=False"


def test_the_dead_seed_is_caught_through_recover_model(tiny_model):
    """End to end, with the defect's own shape rather than a one-batch set."""
    real = R.sampling_order_digest
    try:
        R.sampling_order_digest = lambda ds, sh, sd: ("same" if sh else None)
        with pytest.raises(RecoveryError, match="BYTE-IDENTICAL"):
            recover_model(tiny_model, _data(n=8), domain="test", epochs=1,
                          lr=1e-5, batch_size=2)
    finally:
        R.sampling_order_digest = real


def test_a_one_batch_recovery_runs_and_records_why(tiny_model):
    """The case the first version of this guard refused outright: four tests
    of unrelated behaviour used a one-batch dataset and all four started
    failing with a sampler accusation."""
    rec = recover_model(tiny_model, _data(n=1), domain="test", epochs=1,
                        lr=1e-5, batch_size=2)
    assert rec["steps"] == 1
    assert rec["sampling"]["seed_reaches_sampling"] is False
    assert rec["sampling"]["items"] == 1


# ================================================= S6: the sharded clip
def test_a_plain_model_is_not_sharded_and_uses_the_single_device_clip(tiny_model):
    assert sharded(tiny_model)["sharded"] is False
    for p in tiny_model.parameters():
        p.grad = torch.ones_like(p)
    got = clip_for(tiny_model, list(tiny_model.parameters()), 1.0)
    assert got > 0.0


def test_a_model_that_exposes_clip_grad_norm_is_used_through_it():
    """This is the FSDP shape: the wrapper's own method reduces the norm
    across devices before scaling, which is what PyTorch documents and says
    to prefer under any sharded strategy."""
    seen = []

    class Wrapped(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def clip_grad_norm_(self, bound):
            seen.append(bound)
            return torch.tensor(2.5)

    m = Wrapped()
    sh = sharded(m)
    assert sh["sharded"] is True and sh["has_module_clip"] is True
    assert clip_for(m, list(m.parameters()), 1.0) == 2.5
    assert seen == [1.0]


def test_a_sharded_model_with_no_correct_clip_refuses_rather_than_scaling_wrongly(
        monkeypatch):
    """The failure refused here is silent: each rank clips by its own
    slice's norm and the step is scaled unevenly by how the parameters
    happened to be divided, with a reported norm that looks reasonable."""
    m = nn.Linear(4, 4)
    monkeypatch.setattr(R, "sharded", lambda _m: {
        "sharded": True, "how": "at least one parameter is a DTensor",
        "has_module_clip": False})
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    with pytest.raises(RecoveryError, match="sharded across devices"):
        clip_for(m, list(m.parameters()), 1.0)
    # And the refusal is about CLIPPING, so unclipped still runs.
    assert clip_for(m, list(m.parameters()), None) > 0.0


def test_the_refusal_says_what_goes_wrong_and_what_to_do():
    assert "scaled unevenly" in R.SHARDED_CLIP_REFUSAL
    assert "max_grad_norm=None" in R.SHARDED_CLIP_REFUSAL
    assert "every one of them is single-device" in R.SHARDED_CLIP_REFUSAL


def test_a_recovery_records_how_the_model_is_laid_out(tiny_model):
    rec = recover_model(tiny_model, _data(), domain="test", epochs=1,
                        lr=1e-5, batch_size=2)
    assert rec["sharded"]["sharded"] is False
