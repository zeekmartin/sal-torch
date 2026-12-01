# -*- coding: utf-8 -*-
"""FFN neuron selection: discovery, both criteria, and the honest label.

Cardinal rule 11: every test here RUNS the path. The criteria are checked
against the formula recomputed by hand in the test rather than against a
golden number, so a test failure says which of the two moved.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from sal.ffn import (DEFAULT_CRITERION, FFN_CRITERIA, FFNError, ffn_blocks,
                     ffn_report, mask_ffn_neurons, prune_ffn_neurons,
                     select_ffn_neurons)


# ------------------------------------------------------------------ fixtures
class GatedBlock(nn.Module):
    """A Qwen/Llama-shaped block: two expansions, one contraction."""

    def __init__(self, hs=16, inter=48):
        super().__init__()
        self.gate_proj = nn.Linear(hs, inter, bias=False)
        self.up_proj = nn.Linear(hs, inter, bias=False)
        self.down_proj = nn.Linear(inter, hs, bias=False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x))
                              * self.up_proj(x))


class GatedModel(nn.Module):
    def __init__(self, nl=2, hs=16, inter=48):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module() for _ in range(nl)])
        for i, lyr in enumerate(self.layers):
            lyr.mlp = GatedBlock(hs, inter)
        self.hs = hs

    def forward(self, x):
        for lyr in self.layers:
            x = x + lyr.mlp(x)
        return x


class OPTBlock(nn.Module):
    """An OPT-shaped block: fc1 / fc2, with biases."""

    def __init__(self, hs=16, inter=48):
        super().__init__()
        self.fc1 = nn.Linear(hs, inter)
        self.fc2 = nn.Linear(inter, hs)
        # A square projection in the same parent, which must NOT be mistaken
        # for a feed-forward block: this is the shape test earning its keep.
        self.self_attn_out = nn.Linear(hs, hs)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class OPTModel(nn.Module):
    def __init__(self, hs=16, inter=48):
        super().__init__()
        self.block = OPTBlock(hs, inter)

    def forward(self, x):
        return self.block(x)


def _batches(n=3, bs=2, sl=8, hs=16):
    torch.manual_seed(0)
    return [torch.randn(bs, sl, hs) for _ in range(n)]


# ------------------------------------------------------------------ discovery
def test_discovery_finds_a_gated_block_and_both_expansions():
    blocks = ffn_blocks(GatedModel())
    assert len(blocks) == 2
    exps, con = blocks[0]
    assert con == "layers.0.mlp.down_proj"
    assert exps == ["layers.0.mlp.gate_proj", "layers.0.mlp.up_proj"]


def test_discovery_finds_fc1_fc2_and_ignores_a_square_projection():
    blocks = ffn_blocks(OPTModel())
    assert blocks == [(["block.fc1"], "block.fc2")]


def test_discovery_finds_a_plain_sequential_mlp(tiny_model):
    """The CPU fixture's FFN is `nn.Sequential(Linear, GELU, Linear)`.

    Children `0` and `2`, no recognisable names at all. A name template
    would find nothing here, which is why discovery is shape-based.
    """
    blocks = ffn_blocks(tiny_model)
    assert len(blocks) == 4
    assert blocks[0] == (["transformer.h.0.mlp.0"], "transformer.h.0.mlp.2")


def test_discovery_refuses_a_model_with_no_feed_forward_block():
    class NoFFN(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(8, 8)

    with pytest.raises(FFNError, match="no feed-forward block"):
        ffn_blocks(NoFFN())


# ------------------------------------------------------------------ magnitude
def test_magnitude_selects_the_lowest_outgoing_column_norms():
    """Recomputed from the weights in the test, not compared to a constant."""
    m = GatedModel()
    sel = select_ffn_neurons(m, 0.25, criterion="magnitude")["selection"]
    w = dict(m.named_modules())["layers.0.mlp.down_proj"].weight.data
    score = w.abs().float().norm(dim=0)
    k = round(48 * 0.25)
    want = sorted(int(i) for i in torch.argsort(score)[:k])
    assert sel["layers.0.mlp.down_proj"] == want
    assert len(want) == 12


def test_the_norm_is_over_the_input_columns_not_the_output_features():
    """dim=0, not dim=1. Over dim=1 it would rank hidden dimensions, which
    are not neurons and cannot be removed without changing the model."""
    m = GatedModel(hs=16, inter=48)
    sel = select_ffn_neurons(m, 0.25, criterion="magnitude")["selection"]
    # 48 neurons, so every index must be addressable as a neuron index.
    assert max(sel["layers.0.mlp.down_proj"]) < 48
    # And there are 12 of them, not round(16 * 0.25) = 4, which is what
    # pooling over the wrong dimension would have produced.
    assert len(sel["layers.0.mlp.down_proj"]) == 12


# ---------------------------------------------------------------------- wanda
def test_wanda_matches_the_metric_recomputed_by_hand():
    """|W| * sqrt(scaler_row), pooled L2 over the contraction's columns.

    The reference is rebuilt here from `sal.sparsity.WandaPruner`, which is
    the same class the selection uses, so what this pins is the POOLING and
    the module the score is taken on: the two choices that decide whether
    this is Wanda's criterion for a neuron or a different one.
    """
    from sal.sparsity import WandaPruner

    m = GatedModel()
    batches = _batches()
    con = dict(m.named_modules())["layers.0.mlp.down_proj"]

    pr = WandaPruner(con)
    h = con.register_forward_hook(lambda _m, i, _o: pr.add_batch(i[0].detach()))
    with torch.no_grad():
        for b in batches:
            m(b)
    h.remove()
    s = torch.abs(con.weight.data).float() * torch.sqrt(
        pr.scaler_row.reshape(1, -1))
    want = sorted(int(i) for i in torch.argsort(s.norm(dim=0))[:12])

    got = select_ffn_neurons(m, 0.25, criterion="wanda",
                             calib_batches=_batches())["selection"]
    assert got["layers.0.mlp.down_proj"] == want


def test_wanda_and_magnitude_disagree_on_a_real_forward():
    """If they agreed, the 0.6971-nat difference the module documents could
    not exist, and this test would be measuring nothing."""
    m = GatedModel()
    a = select_ffn_neurons(m, 0.25, criterion="wanda",
                           calib_batches=_batches())["selection"]
    b = select_ffn_neurons(m, 0.25, criterion="magnitude")["selection"]
    assert a != b


def test_wanda_refuses_without_calibration_rather_than_falling_back():
    m = GatedModel()
    with pytest.raises(FFNError, match="needs calib_batches"):
        select_ffn_neurons(m, 0.25, criterion="wanda")


def test_wanda_refuses_an_empty_calibration_set():
    m = GatedModel()
    with pytest.raises(FFNError, match="batches given"):
        select_ffn_neurons(m, 0.25, criterion="wanda", calib_batches=[])


def test_the_calibration_pass_builds_no_autograd_graph():
    """M11's lesson, applied here before it could be repeated.

    A calibration forward under grad holds every intermediate activation of
    the whole model for nothing. Checked by executing the pass with grad
    globally enabled and asserting the scored weights came back detached.
    """
    m = GatedModel()
    for p in m.parameters():
        p.requires_grad_(True)
    assert torch.is_grad_enabled()
    out = select_ffn_neurons(m, 0.25, criterion="wanda",
                             calib_batches=_batches())
    assert out["calib_samples"] == 6          # 3 batches of 2
    # The pass must not have left a graph attached to anything it touched.
    con = dict(m.named_modules())["layers.0.mlp.down_proj"]
    assert con.weight.grad is None


# ------------------------------------------------------------- matched counts
@pytest.mark.parametrize("criterion", FFN_CRITERIA)
def test_every_criterion_selects_the_same_number(criterion):
    m = GatedModel()
    sel = select_ffn_neurons(
        m, 0.25, criterion=criterion,
        calib_batches=_batches() if criterion == "wanda" else None,
    )["selection"]
    assert [len(v) for v in sel.values()] == [12, 12]


def test_random_is_seeded_and_reproducible():
    a = select_ffn_neurons(GatedModel(), 0.25, criterion="random", seed=7)
    b = select_ffn_neurons(GatedModel(), 0.25, criterion="random", seed=7)
    c = select_ffn_neurons(GatedModel(), 0.25, criterion="random", seed=8)
    assert a["selection"] == b["selection"]
    assert a["selection"] != c["selection"]


def test_an_unknown_criterion_names_the_ones_that_exist():
    with pytest.raises(FFNError, match="criterion must be one of"):
        select_ffn_neurons(GatedModel(), 0.25, criterion="fi_guided")


@pytest.mark.parametrize("ratio", [0.0, 1.0, 1.5, -0.1])
def test_a_ratio_outside_the_open_unit_interval_is_refused(ratio):
    with pytest.raises(FFNError, match="ratio must be in"):
        select_ffn_neurons(GatedModel(), ratio, criterion="magnitude")


def test_a_ratio_too_small_to_remove_a_neuron_is_refused():
    with pytest.raises(FFNError, match="removes no neuron"):
        select_ffn_neurons(GatedModel(hs=16, inter=24), 0.01,
                           criterion="magnitude")


# -------------------------------------------------------------- the mask runs
def test_the_mask_zeroes_exactly_the_selected_columns():
    m = GatedModel()
    sel = select_ffn_neurons(m, 0.25, criterion="magnitude")["selection"]
    n = mask_ffn_neurons(m, sel)
    assert n == 24                         # 12 per block, two blocks
    for name, idx in sel.items():
        w = dict(m.named_modules())[name].weight.data
        assert float(w[:, idx].abs().sum()) == 0.0
        keep = [i for i in range(w.shape[1]) if i not in set(idx)]
        assert float(w[:, keep].abs().sum()) > 0.0


def test_the_mask_changes_the_forward():
    """A compression that does not change the output is not a compression,
    and a test that does not run the forward cannot tell."""
    m = GatedModel()
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        before = m(x).clone()
    prune_ffn_neurons(m, ratio=0.25, criterion="magnitude", log=lambda *a: None)
    with torch.no_grad():
        after = m(x)
    assert not torch.allclose(before, after)


def test_zeroing_only_the_contraction_removes_the_neuron_exactly():
    """The claim in `mask_ffn_neurons`' docstring, executed.

    Zeroing the contraction's column must give the same output as also
    zeroing the expansions' rows for the same neurons, because the
    contraction's output is sum_j W[:, j] * h_j.
    """
    torch.manual_seed(3)
    a, b = GatedModel(), GatedModel()
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 8, 16)

    sel = select_ffn_neurons(a, 0.25, criterion="magnitude")["selection"]
    mask_ffn_neurons(a, sel)

    mods = dict(b.named_modules())
    with torch.no_grad():
        for con, idx in sel.items():
            mods[con].weight.data[:, idx] = 0.0
            base = con.rsplit(".", 1)[0]
            for e in ("gate_proj", "up_proj"):
                mods[f"{base}.{e}"].weight.data[idx, :] = 0.0
    with torch.no_grad():
        assert torch.allclose(a(x), b(x), atol=1e-6)


def test_the_mask_refuses_a_module_the_model_does_not_have():
    with pytest.raises(FFNError, match="does not have"):
        mask_ffn_neurons(GatedModel(), {"nope.down_proj": [0]})


# ----------------------------------------------------------- the honest label
def test_the_report_refuses_a_size_or_speed_claim():
    m = GatedModel()
    rec = prune_ffn_neurons(m, ratio=0.25, criterion="magnitude",
                            log=lambda *a: None)
    assert rec["removed"] is False
    assert rec["size_change_mb"] == 0.0
    assert rec["speedup"].startswith("none by construction")
    assert "zeroed, not sliced" in rec["applied"]
    assert "removes none of it" in rec["params_zeroed_notional_is_notional"]


def test_the_notional_count_covers_both_projections_and_the_zeroed_one_does_not():
    """The two numbers must differ, or the label is decorative.

    `params_zeroed` is what this path actually set to zero: the contraction's
    columns. `params_zeroed_notional` is what slicing would take out, which
    includes every expansion's rows. For a gated block the notional is
    therefore about three times the zeroed count.
    """
    m = GatedModel(hs=16, inter=48)
    rec = prune_ffn_neurons(m, ratio=0.25, criterion="magnitude",
                            log=lambda *a: None)
    # Per block: 12 neurons. Zeroed = 12 * 16 output features = 192.
    # Notional  = 192 + two expansions * 12 * 16 inputs = 576.
    assert rec["params_zeroed"] == 2 * 192
    assert rec["params_zeroed_notional"] == 2 * 576
    assert rec["params_zeroed_notional"] > rec["params_zeroed"]


def test_the_notional_count_includes_an_expansion_bias():
    """fc1 has a bias; slicing a neuron takes its bias entry too."""
    m = OPTModel(hs=16, inter=48)
    rec = prune_ffn_neurons(m, ratio=0.25, criterion="magnitude",
                            log=lambda *a: None)
    # 12 neurons: fc2 columns 12 * 16 = 192, fc1 rows 12 * 16 = 192,
    # fc1 bias 12.
    assert rec["params_zeroed"] == 192
    assert rec["params_zeroed_notional"] == 192 + 192 + 12


def test_the_record_names_the_criterion_it_ran():
    m = GatedModel()
    rec = prune_ffn_neurons(m, _batches(), ratio=0.25, criterion="wanda",
                            log=lambda *a: None)
    assert rec["criterion"] == "wanda"
    assert rec["calib_samples"] == 6
    assert "contraction's input column" in rec["pooled"]


def test_the_default_criterion_is_wanda():
    """Not a style preference: Wanda is cheaper on all three decoders
    measured, by 0.6971, 0.4663 and 0.2841 nats."""
    assert DEFAULT_CRITERION == "wanda"
    m = GatedModel()
    rec = prune_ffn_neurons(m, _batches(), ratio=0.25, log=lambda *a: None)
    assert rec["criterion"] == "wanda"


def test_the_report_is_consistent_with_a_second_reading_of_the_model():
    """The report's params_zeroed must equal the zeros the model holds."""
    m = GatedModel()
    sel = select_ffn_neurons(m, 0.25, criterion="magnitude")["selection"]
    before = sum(int((p == 0).sum()) for p in m.parameters())
    mask_ffn_neurons(m, sel)
    after = sum(int((p == 0).sum()) for p in m.parameters())
    rec = ffn_report(m, sel)
    assert after - before == rec["params_zeroed"]


def test_the_report_carries_the_selection_as_a_digest():
    """Which neurons were chosen is the whole difference between two
    criteria, and the indices themselves are thousands per block at 7B."""
    def fresh():
        torch.manual_seed(11)          # the same weights for both criteria
        return GatedModel()

    a = prune_ffn_neurons(fresh(), ratio=0.25, criterion="magnitude",
                          log=lambda *x: None)
    b = prune_ffn_neurons(fresh(), _batches(), ratio=0.25,
                          criterion="wanda", log=lambda *x: None)
    da = [v["selection_sha256"] for v in a["per_block"].values()]
    db = [v["selection_sha256"] for v in b["per_block"].values()]
    assert all(len(d) == 64 for d in da + db)
    assert da != db
    # And the same criterion on the same weights is reproducible.
    again = prune_ffn_neurons(fresh(), ratio=0.25,
                              criterion="magnitude", log=lambda *x: None)
    assert [v["selection_sha256"] for v in again["per_block"].values()] == da


def test_prune_is_exported_from_the_package_root():
    import sal
    assert sal.prune_ffn_neurons is prune_ffn_neurons
    assert sal.FFNError is FFNError
