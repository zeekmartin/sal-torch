"""The query-to-KV-group mapping, measured against a real attention module.

Cardinal rule 11: a test must execute the path it covers. The path that
matters here is not a function call — it is a **claim about ordering**. The
mapping says key/value head ``j`` serves a contiguous run of query heads.
If the run were interleaved instead, every function in `sal.kv_groups`
would be wrong in a way that still returns a loadable model with plausible
outputs, which is the exact failure the current slicing refusal exists to
prevent.

So the ordering is not asserted from documentation and not read off
`repeat_kv`'s source. It is **measured**: one key/value head's value
projection is perturbed, a forward runs, and the test records which query
heads' attention outputs moved. The mapping is then checked against what
moved.

Everything else here is CPU, seconds, and the tiny-model convention.
"""
from __future__ import annotations

import pytest
import torch

from sal import arch_support
from sal.kv_groups import KVGroupError, KVGroupMap, head_counts, kv_group_map

# The three layouts the campaign's own models use, so the arithmetic is
# checked on the real shapes and not only on a convenient one.
REAL_LAYOUTS = [
    ("Qwen2.5-1.5B", 12, 2, 6),
    ("Qwen2.5-7B", 28, 4, 7),
    ("Mistral-7B-v0.3", 32, 8, 4),
]


# --------------------------------------------------------------- the mapping
@pytest.mark.parametrize("name,q,kv,gs", REAL_LAYOUTS)
def test_the_real_layouts_map_as_the_campaign_records_them(name, q, kv, gs):
    m = KVGroupMap(q, kv)
    assert m.group_size == gs, name
    assert m.is_grouped is True
    assert len(m.groups()) == kv
    assert sum(len(g) for g in m.groups()) == q
    # Every query head is in exactly one group, and the groups partition.
    seen = [h for g in m.groups() for h in g]
    assert sorted(seen) == list(range(q))


def test_multi_head_attention_is_the_group_size_one_case():
    m = KVGroupMap(12, 12)
    assert m.group_size == 1
    assert m.is_grouped is False
    # Every selection is sliceable, which is why MHA never hit the refusal.
    plan = m.plan([0, 3, 7])
    assert plan["sliceable"] is True
    assert plan["partial_groups"] == []
    assert plan["kv_heads_removed"] == [1, 2, 4, 5, 6, 8, 9, 10, 11]


def test_group_and_query_lookups_are_inverse():
    m = KVGroupMap(12, 2)
    for q in range(12):
        assert q in m.queries_of(m.group_of(q))
    for j in range(2):
        for q in m.queries_of(j):
            assert m.group_of(q) == j


def test_the_counts_come_off_a_model_or_a_config():
    class Cfg:
        num_attention_heads = 12
        num_key_value_heads = 2

    class Model:
        config = Cfg()

    assert head_counts(Cfg()) == {"num_attention_heads": 12,
                                  "num_key_value_heads": 2}
    assert head_counts(Model()) == {"num_attention_heads": 12,
                                    "num_key_value_heads": 2}
    assert kv_group_map(Model()).group_size == 6


def test_a_config_with_no_kv_count_is_multi_head_not_an_error():
    """"Every head is its own group" is the true statement, and it keeps
    every caller on one code path."""
    class Cfg:
        num_attention_heads = 8

    assert head_counts(Cfg())["num_key_value_heads"] == 8
    assert kv_group_map(Cfg()).is_grouped is False


def test_a_config_with_no_head_count_at_all_is_refused():
    class Cfg:
        hidden_size = 64

    with pytest.raises(KVGroupError) as e:
        head_counts(Cfg())
    assert "runs and is wrong" in str(e.value)


@pytest.mark.parametrize("q,kv,needle", [
    (12, 5, "do not divide"),
    (4, 8, "cannot be more of them"),
    (0, 1, "must be positive"),
])
def test_an_impossible_layout_is_refused(q, kv, needle):
    with pytest.raises(KVGroupError) as e:
        KVGroupMap(q, kv)
    assert needle in str(e.value)


# ------------------------------------------------------------ the decision
def test_a_whole_group_can_be_sliced():
    m = KVGroupMap(12, 2)                      # groups [0..5], [6..11]
    plan = m.plan(list(range(6)))
    assert plan["sliceable"] is True
    assert plan["kv_heads_removed"] == [1]
    assert plan["kv_heads_kept"] == [0]
    assert plan["kv_heads_freed"] == 1
    assert plan["q_heads_freed"] == 6
    assert "renumber consistently" in plan["why"]


def test_a_partial_group_is_refused_with_the_reason():
    """The failure this exists to prevent, named in the refusal."""
    m = KVGroupMap(12, 2)
    plan = m.plan([0, 1, 2, 6, 7, 8])          # half of each group
    assert plan["sliceable"] is False
    assert len(plan["partial_groups"]) == 2
    assert plan["kv_heads_removed"] == []
    assert plan["kv_heads_freed"] == 0, (
        "six query heads are gone and NOT ONE key/value head came out, so "
        "no size claim may be read from this selection")
    assert "runs and is wrong" in plan["why"]
    assert "re-point every surviving query head" in plan["why"]


def test_a_refusal_carries_the_two_nearest_aligned_selections():
    m = KVGroupMap(12, 2)
    plan = m.plan([0, 1, 2, 6, 7, 8])
    near = plan["nearest_aligned"]
    assert near["round_up"] == list(range(12)), (
        "every group has a survivor, so rounding up prunes nothing")
    assert near["round_down"] == [], (
        "no group survives intact, so only round_up is available")
    assert "prunes LESS" in near["note"] and "prunes MORE" in near["note"]


def test_rounding_resolves_a_mixed_selection_both_ways():
    m = KVGroupMap(12, 2)
    plan = m.plan([0, 1, 2, 3, 4, 5, 6])       # group 0 whole, group 1 has one
    assert plan["sliceable"] is False
    near = plan["nearest_aligned"]
    assert near["round_down"] == list(range(6))
    assert near["round_up"] == list(range(12))


def test_the_reachable_head_counts_are_multiples_of_the_group():
    m = KVGroupMap(12, 2)
    assert m.aligned_head_counts() == [6, 12]
    assert KVGroupMap(32, 8).aligned_head_counts() == [4, 8, 12, 16, 20,
                                                       24, 28, 32]


def test_an_empty_selection_is_refused():
    with pytest.raises(KVGroupError) as e:
        KVGroupMap(12, 2).plan([])
    assert "absent one" in str(e.value)


def test_a_head_outside_the_layout_is_refused():
    with pytest.raises(KVGroupError):
        KVGroupMap(12, 2).plan([0, 99])


# ---------------------------------------------------------------------------
# The measurement. Everything above is arithmetic over the mapping; this is
# the test that the mapping describes the model.
# ---------------------------------------------------------------------------
def _tiny_gqa(num_heads=8, num_kv=2, hidden=32):
    # The claim under measurement is a claim about `transformers`' own
    # `repeat_kv` ordering, so the measurement cannot run without
    # `transformers`, and `.github/workflows/ci.yml` installs only
    # `[dev,reports,crypto]`, which does not carry it. Measured: ci run
    # 48497938032 on `main` failed here with `ModuleNotFoundError: No module
    # named 'transformers'`, 3 failed against 807 passed.
    #
    # So these three tests skip where it is absent, the same way
    # `test_quantize_grouped.py` skips the assertion that needs the published
    # script. This is a skip, not a source assertion standing in for a run:
    # cardinal rule 11 forbids the substitution, and nothing above this line
    # pretends to cover the ordering. The fourteen tests above measure the
    # mapping's arithmetic and run everywhere; the ordering itself is measured
    # wherever `transformers` is installed -- a developer checkout and the
    # cluster's CPU test job -- and is unmeasured in GitHub CI. Restating
    # `repeat_kv` here to make it run would measure the restatement's own
    # assumption about contiguity, which is the thing in question.
    pytest.importorskip(
        "transformers",
        reason="the query-to-KV-group ordering is a claim about "
               "transformers' repeat_kv and cannot be measured without it",
    )
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=32, hidden_size=hidden,
                      intermediate_size=hidden * 2, num_hidden_layers=1,
                      num_attention_heads=num_heads,
                      num_key_value_heads=num_kv,
                      max_position_embeddings=32)
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(cfg).to(torch.float32)
    model.config._attn_implementation = "eager"
    model.eval()
    return model


def _per_head_attention_output(model, ids):
    """The input to o_proj, split per query head.

    That input is the concatenated per-head attention outputs: the only
    place where feature dimensions map cleanly onto heads, which is the same
    reason `HeadMasker` hooks it rather than the projection's output.
    """
    projs = arch_support.get_output_projections(model)
    assert projs, "no output projection found on the tiny GQA model"
    mod = projs[0]
    grabbed = {}

    def hook(_m, inp):
        grabbed["x"] = inp[0].detach().clone()

    h = mod.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            model(ids)
    finally:
        h.remove()
    x = grabbed["x"]
    n = model.config.num_attention_heads
    return x.reshape(x.shape[0], x.shape[1], n, -1)


def test_each_kv_head_serves_a_CONTIGUOUS_run_of_query_heads():
    """Measured, not assumed. This is the claim the whole module rests on.

    One key/value head's value projection is perturbed and the test records
    which query heads' attention outputs moved. If the expansion were
    interleaved rather than contiguous, the moved heads would be
    ``j, j+kv, j+2kv, ...`` instead of a run, every mapping in the module
    would be wrong, and the resulting sliced model would run and be wrong --
    which no shape check and no loss curve would catch.
    """
    num_heads, num_kv = 8, 2
    model = _tiny_gqa(num_heads, num_kv)
    m = kv_group_map(model)
    assert m.group_size == 4

    ids = torch.randint(0, 32, (1, 6))
    base = _per_head_attention_output(model, ids)

    attn = model.model.layers[0].self_attn
    head_dim = attn.v_proj.weight.shape[0] // num_kv

    for j in range(num_kv):
        with torch.no_grad():
            saved = attn.v_proj.weight.data.clone()
            lo = j * head_dim
            attn.v_proj.weight.data[lo:lo + head_dim] += 10.0
            moved_out = _per_head_attention_output(model, ids)
            attn.v_proj.weight.data.copy_(saved)

        delta = (moved_out - base).abs().amax(dim=(0, 1, 3))
        moved = [int(q) for q in range(num_heads) if delta[q] > 1e-4]
        still = [int(q) for q in range(num_heads) if delta[q] <= 1e-4]

        assert moved == m.queries_of(j), (
            "key/value head %d moved query heads %s, but the mapping says "
            "it serves %s. The expansion is not what this module claims."
            % (j, moved, m.queries_of(j)))
        # And the run is contiguous, stated as its own assertion so a
        # failure says which property broke.
        assert moved == list(range(moved[0], moved[-1] + 1)), (
            "key/value head %d serves %s, which is not a contiguous run. "
            "The mapping's CONTIGUOUS claim is false on this "
            "architecture." % (j, moved))
        assert still, "perturbing one of two groups must leave the other"
        assert all(m.group_of(q) != j for q in still)


def test_the_measurement_sees_every_group_and_nothing_overlaps():
    """The groups the measurement finds must partition the query heads."""
    num_heads, num_kv = 12, 3
    model = _tiny_gqa(num_heads, num_kv, hidden=48)
    m = kv_group_map(model)
    ids = torch.randint(0, 32, (1, 5))
    base = _per_head_attention_output(model, ids)
    attn = model.model.layers[0].self_attn
    head_dim = attn.v_proj.weight.shape[0] // num_kv

    found = {}
    for j in range(num_kv):
        with torch.no_grad():
            saved = attn.v_proj.weight.data.clone()
            attn.v_proj.weight.data[j * head_dim:(j + 1) * head_dim] += 10.0
            moved_out = _per_head_attention_output(model, ids)
            attn.v_proj.weight.data.copy_(saved)
        delta = (moved_out - base).abs().amax(dim=(0, 1, 3))
        found[j] = [int(q) for q in range(num_heads) if delta[q] > 1e-4]

    assert found == {j: m.queries_of(j) for j in range(num_kv)}
    flat = [q for qs in found.values() for q in qs]
    assert sorted(flat) == list(range(num_heads)), (
        "the measured groups must partition the query heads: no head "
        "served by two key/value heads and none served by none")


def test_a_plan_over_a_measured_group_removes_exactly_that_groups_heads():
    """The mapping and the measurement, joined on one selection."""
    model = _tiny_gqa(8, 2)
    m = kv_group_map(model)
    drop = m.queries_of(1)
    keep = [q for q in range(8) if q not in drop]
    plan = m.plan(keep)
    assert plan["sliceable"] is True
    assert plan["kv_heads_removed"] == [1]
    assert plan["q_heads_freed"] == len(drop) == 4
    assert plan["kv_heads_freed"] == 1
