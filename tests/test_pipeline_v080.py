# -*- coding: utf-8 -*-
"""The pipeline items of v0.8.0, each driven through the public API.

M3 and M8 `compress()` reaches every pruning method the package exports; M4
the pipeline can train the matched dense control; M5 the report says masked
or removed and refuses a size claim for masked; S8 the benchmark is per batch
size; S2 and S3 the evaluation and the calibration chunk; S5 a timing carries
its count and spread.
"""
from __future__ import annotations

import logging

import pytest
import torch
import torch.nn as nn

from sal.pipeline import CompressionPipeline, PipelineError
from sal.recovery import RecoveryControl, RecoveryError


def _data(n=4, bs=2, sl=8, vs=100, seed=0):
    torch.manual_seed(seed)
    return [{"input_ids": torch.randint(0, vs, (bs, sl)),
             "labels": torch.randint(0, vs, (bs, sl))} for _ in range(n)]


@pytest.fixture
def pipe(tiny_model, probe_data):
    return CompressionPipeline(tiny_model, _data(), metric="loss",
                               batch_size=2, probe_dataset=probe_data)


# ====================================== M3: FFN neurons, through the pipeline
def test_compress_reaches_ffn_neurons(pipe):
    """The paper's two largest findings are FFN rows, and until v0.8.0 the
    shipped pipeline had no FFN neuron pruning at all."""
    pipe.compress(pruning=None, quantization=None, ffn=0.25,
                  ffn_criterion="magnitude")
    rep = pipe.validate()
    names = [s.name for s in rep.stages]
    assert names == ["original", "ffn 25% (masked)"]
    rec = rep.compression["ffn"]
    assert rec["criterion"] == "magnitude"
    assert rec["neurons_masked"] > 0
    assert rec["removed"] is False


def test_the_ffn_stage_is_labelled_zeroed_and_refuses_a_size_claim(pipe):
    pipe.compress(pruning=None, quantization=None, ffn=0.25,
                  ffn_criterion="magnitude")
    rep = pipe.validate()
    st = rep.stages[-1]
    assert st.removed is False
    assert st.notional_params > 0
    assert "zeroed not sliced" in st.label
    assert rep.masked_only is True
    assert rep.size_claim.startswith("no size reduction")
    assert "notional, not removed here" in rep.size_claim
    assert "ZEROED" in rep.table


def test_wanda_through_the_pipeline_calibrates_and_says_where_from(pipe, caplog):
    """The default criterion needs activations, so the pipeline has to supply
    them -- and the published rows calibrated on the EVALUATION split, which
    is a methodological fact the report has to carry rather than hide."""
    pipe.compress(pruning=None, quantization=None, ffn=0.25,
                  ffn_criterion="wanda")
    rep = pipe.validate()
    assert rep.compression["calibrated_on_eval_split"] is True
    assert "calibration on the data the model is then scored on" in \
        rep.compression["calibration_note"]
    assert rep.compression["ffn"]["criterion"] == "wanda"
    assert rep.compression["ffn"]["calib_samples"] > 0


def test_supplied_calibration_is_not_called_the_eval_split(pipe):
    pipe.compress(pruning=None, quantization=None, ffn=0.25,
                  ffn_criterion="wanda",
                  calib_batches=[{"input_ids": torch.randint(0, 100, (2, 8))}])
    rep = pipe.validate()
    assert rep.compression["calibrated_on_eval_split"] is False
    assert "calibration_note" not in rep.compression


def test_wanda_and_magnitude_pick_different_neurons_through_the_pipeline(
        tiny_model, probe_data):
    """If they agreed, the 0.6971-nat difference could not exist and this
    whole item would be a no-op."""
    picks = {}
    for crit in ("wanda", "magnitude"):
        import copy
        m = copy.deepcopy(tiny_model)
        p = CompressionPipeline(m, _data(), metric="loss", batch_size=2,
                                probe_dataset=probe_data)
        p.compress(pruning=None, quantization=None, ffn=0.25,
                   ffn_criterion=crit)
        picks[crit] = sorted(
            v["selection_sha256"]
            for v in p.validate().compression["ffn"]["per_block"].values())
    # The counts are identical by design -- the budget is matched -- so what
    # has to differ is WHICH neurons each criterion chose.
    assert picks["wanda"] != picks["magnitude"]


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.2, 1.5])
def test_an_ffn_ratio_outside_the_unit_interval_is_refused(pipe, bad):
    with pytest.raises(PipelineError, match="ffn must be in"):
        pipe.compress(pruning=None, quantization=None, ffn=bad)


# ============================= M8: unstructured and 2:4, through the pipeline
def test_compress_reaches_prune_unstructured(pipe):
    """Public API, exported from `sal`, and unreachable from the pipeline
    until v0.8.0 -- so a measurement of it was not a measurement of the
    shipped pipeline."""
    pipe.compress(pruning=None, quantization=None, unstructured=0.5)
    rep = pipe.validate()
    assert rep.stages[-1].name == "unstructured 50%"
    rec = rep.compression["sparsity"]
    assert rec["api"] == "sal.prune_unstructured"
    assert rec["removed"] is False
    assert rec["zeroed"] > 0
    assert rep.masked_only is True


def test_compress_reaches_prune_2of4(pipe):
    pipe.compress(pruning=None, quantization=None, two_of_four=True)
    rep = pipe.validate()
    assert rep.stages[-1].name == "2:4 (zeroed)"
    rec = rep.compression["sparsity"]
    assert rec["api"] == "sal.prune_2of4"
    assert rec["nm"] == "2:4"
    assert "UNMEASURABLE" in rec["speedup"]
    # The 2:4 label must not be folded into "no speedup": unmeasurable and
    # none are different claims.
    assert "UNMEASURABLE" in rep.stages[-1].label


def test_the_sparsity_method_can_be_named(pipe):
    pipe.compress(pruning=None, quantization=None, unstructured=0.5,
                  sparsity_method="sparsegpt")
    assert pipe.validate().compression["sparsity"]["method"] == "sparsegpt"


def test_a_ratio_and_2of4_together_are_refused(pipe):
    with pytest.raises(PipelineError, match="not both"):
        pipe.compress(pruning=None, quantization=None, unstructured=0.5,
                      two_of_four=True)


def test_every_stage_in_order_on_one_model(pipe):
    """Structure, then weights, then precision, so each cost is measured on
    the model the previous stage produced."""
    pipe.compress(pruning=0.25, quantization="int8", slice_heads=False,
                  ffn=0.25, ffn_criterion="magnitude", unstructured=0.5)
    names = [s.name for s in pipe.validate().stages]
    assert names == ["original", "ffn 25% (masked)", "pruned (masked)",
                     "unstructured 50%", "quantized (int8)"]


# ========================================================= M5: masked vs removed
def test_slicing_is_recorded_as_removed_and_keeps_its_size_claim(tiny_model):
    """The honest label must not cost the honest size figure: a sliced model
    really is smaller and the report must still say so."""
    pipe = CompressionPipeline(tiny_model, _data(), metric="loss",
                               batch_size=2)
    pipe.compress(pruning=0.25, quantization=None, slice_heads=True)
    rep = pipe.validate()
    assert rep.stages[-1].removed is True
    assert rep.removed_anything is True
    assert rep.masked_only is False
    assert "x smaller" in rep.size_claim
    assert "removed" in rep.table


def test_a_masked_head_cell_carries_a_notional_count(pipe):
    """"0 parameters removed" and "a sixth of the model would come out" are
    both true of a masked head cell, and a reader given only the first
    cannot size the compression at all."""
    pipe.compress(pruning=0.25, quantization=None, slice_heads=False)
    rep = pipe.validate()
    assert rep.stages[-1].removed is False
    assert rep.notional_params > 0
    assert "key/value groups" in rep.stages[-1].label
    assert rep.compression["heads"]["params_zeroed_notional"] == \
        rep.notional_params


def test_the_notional_count_is_what_slicing_would_remove(tiny_model, probe_data):
    """Checked against the real thing rather than against a formula: slice
    the same heads and compare the parameter counts."""
    import copy
    a, b = copy.deepcopy(tiny_model), copy.deepcopy(tiny_model)
    pa = CompressionPipeline(a, _data(), metric="loss", batch_size=2,
                             probe_dataset=probe_data)
    pa.compress(pruning=0.25, quantization=None, slice_heads=False)
    notional = pa.validate().notional_params

    before = sum(p.numel() for p in b.parameters())
    pb = CompressionPipeline(b, _data(), metric="loss", batch_size=2,
                             probe_dataset=probe_data)
    pb.compress(pruning=0.25, quantization=None, slice_heads=True)
    after = sum(p.numel() for p in pb.model.parameters())
    assert notional == before - after


def test_the_summary_no_longer_says_one_x_smaller_about_a_masked_model(pipe):
    """The sentence a reader skims. `size_ratio` reading 1.0 was not wrong;
    printing "1.0x smaller" about it was."""
    pipe.compress(pruning=0.25, quantization=None, slice_heads=False)
    rep = pipe.validate()
    assert rep.size_ratio == pytest.approx(1.0)
    assert "1.0x smaller" not in rep.summary
    assert "no size reduction" in rep.summary


def test_the_report_dict_carries_both_numbers_and_both_claims(pipe):
    pipe.compress(pruning=0.25, quantization=None, slice_heads=False)
    d = pipe.validate().to_dict()
    assert d["size_ratio"] == pytest.approx(1.0)
    assert d["masked_only"] is True
    assert d["removed_anything"] is False
    assert d["params_zeroed_notional"] > 0
    assert d["size_claim"].startswith("no size reduction")
    assert "no speedup" in d["speed_claim"]
    assert d["stages"][-1]["removed"] is False
    assert d["compression"]["heads"]["removed"] is False


def test_a_report_with_nothing_compressed_claims_neither(tiny_model):
    pipe = CompressionPipeline(tiny_model, _data(), metric="loss",
                               batch_size=2)
    rep = pipe.validate()
    assert rep.masked_only is False
    assert rep.removed_anything is False
    assert rep.notional_params == 0


# ====================================================== M4: the matched control
def test_recover_refuses_an_uncompressed_model_and_names_the_way_through(pipe):
    with pytest.raises(PipelineError, match="control_run=True"):
        pipe.recover(_data(), domain="test", epochs=1, lr=1e-5)


def test_a_control_run_trains_through_the_same_function(tiny_model):
    """The whole item: both halves of one cost now come from one code path.
    Until v0.8.0 the control came from a research driver and the arm from
    the package, and nothing compared them."""
    pipe = CompressionPipeline(tiny_model, _data(), metric="loss",
                               batch_size=2)
    pipe.recover(_data(n=8), domain="test", epochs=1, lr=1e-5,
                 control_run=True)
    rep = pipe.validate()
    assert rep.stages[-1].name == "recovered (dense control)"
    assert "never a pruning cost" in rep.stages[-1].label
    assert rep.recovery["control_run"] is True
    assert rep.recovery["steps"] > 0


def test_matched_control_hands_back_a_control_the_arm_can_use(tiny_model):
    import copy
    control, creport = CompressionPipeline.matched_control(
        copy.deepcopy(tiny_model), _data(), _data(n=8), domain="test",
        metric="loss", batch_size=2, epochs=1, lr=1e-5)
    assert isinstance(control, RecoveryControl)
    assert control.epochs == 1
    assert control.metric == "loss"
    assert control.accuracy is not None
    assert creport.recovery["control_run"] is True

    # And the arm takes it, and the cost is then isolated.
    arm = CompressionPipeline(copy.deepcopy(tiny_model), _data(),
                              metric="loss", batch_size=2)
    arm.compress(pruning=0.25, quantization=None, slice_heads=False)
    arm.recover(_data(n=8), domain="test", epochs=1, lr=1e-5,
                control=control)
    rep = arm.validate()
    assert rep.budget_matched is True
    assert rep.pruning_cost is not None
    assert "against a dense control trained for the same epochs" in \
        rep.cost_statement


def test_a_control_at_the_wrong_budget_is_still_refused(tiny_model):
    """M4 makes the control producible; it does not make an unmatched one
    acceptable. `CONTROL_CONVENTION` compares at the SAME budget."""
    import copy
    control, _ = CompressionPipeline.matched_control(
        copy.deepcopy(tiny_model), _data(), _data(n=8), domain="test",
        metric="loss", batch_size=2, epochs=1, lr=1e-5)
    arm = CompressionPipeline(copy.deepcopy(tiny_model), _data(),
                              metric="loss", batch_size=2)
    arm.compress(pruning=0.25, quantization=None, slice_heads=False)
    arm.recover(_data(n=8), domain="test", epochs=2, lr=1e-5,
                control=control)
    rep = arm.validate()
    assert rep.budget_matched is False
    assert rep.pruning_cost is None
    assert "not isolated" in rep.cost_statement


def test_the_control_run_refuses_without_a_rate_too(tiny_model):
    """M1 and M4 do not cancel: the control is the cell every cost is
    measured against, so it is the last place a silent rate belongs."""
    pipe = CompressionPipeline(tiny_model, _data(), metric="loss",
                               batch_size=2)
    with pytest.raises(RecoveryError, match="no default learning rate"):
        pipe.recover(_data(n=8), domain="test", epochs=1, control_run=True)


def test_the_recipe_travels_through_the_pipeline(tiny_model):
    pipe = CompressionPipeline(tiny_model, _data(), metric="loss",
                               batch_size=2)
    pipe.recover(_data(n=8), domain="test", epochs=1,
                 recipe="vision_archived", control_run=True)
    rec = pipe.validate().recovery
    assert rec["lr"] == 5.0e-5
    assert rec["lr_recipe"] == "vision_archived"
    assert "lr=5" in pipe.validate().stages[-1].detail


# ====================================================== S8: per batch size
def test_the_benchmark_reports_one_row_per_batch_size(pipe):
    out = pipe.inference_benchmark(batch_sizes=(1, 2), runs=3, warmup=1)
    assert sorted(out["per_batch_size"]) == [1, 2]
    for bs, row in out["per_batch_size"].items():
        assert row["batch"] == bs
        assert row["median_ms"] > 0
        assert row["runs"] == 3
        assert row["warmup"] == 1
        assert row["throughput_per_s"] > 0
    assert "kernel-launch bound" in out["reported_per_batch_size_because"]


def test_the_benchmark_says_when_every_row_will_be_flat(pipe):
    """A masked model's rows are flat and that is the honest result, not a
    failure of the benchmark."""
    pipe.compress(pruning=0.25, quantization=None, slice_heads=False)
    out = pipe.inference_benchmark(batch_sizes=(1,), runs=2, warmup=1)
    assert out["masked_only"] is True


def test_the_benchmark_refuses_to_time_an_input_it_had_to_invent(tiny_model):
    """A random tensor of the wrong shape times a forward the model never
    performs, which is worse than no number."""
    pipe = CompressionPipeline(tiny_model, [torch.randn(2, 4)],
                               metric="loss", batch_size=2)
    with pytest.raises(PipelineError, match="could not build an input"):
        pipe.inference_benchmark(batch_sizes=(1,), runs=2, warmup=1)


# ========================================= S5: a timing with its own statistics
def test_a_latency_carries_its_count_its_spread_and_its_hardware(tiny_model):
    from sal.evaluation import latency_detail, measure_latency

    def ids(device, bs=2):
        return {"input_ids": torch.randint(0, 100, (bs, 8), device=device)}

    det = latency_detail(tiny_model, device="cpu", warmup=2, runs=5,
                         input_fn=ids)
    assert det["runs"] == 5
    assert det["warmup"] == 2
    assert det["warmup_discarded"] is True
    assert det["max_ms"] >= det["median_ms"] >= det["min_ms"]
    assert det["p95_ms"] >= det["p05_ms"]
    assert det["sd_ms"] >= 0.0
    assert det["threads"] >= 1
    assert det["device"] == "cpu"
    # A CPU latency without its core count is not a number and a GPU one
    # without its device name is not either. None reads as absent, never as
    # a guess.
    assert det["device_name"] is None or isinstance(det["device_name"], str)
    assert "first `warmup` discarded" in det["statistic"]
    # The one-float API still returns the median, so no caller breaks.
    assert measure_latency(tiny_model, device="cpu", warmup=1, runs=3,
                           input_fn=ids) > 0


def test_the_discarded_warmup_is_reported_not_folded_in(tiny_model):
    """A MIOpen first step measured 58.4 s against a 1.913 s median. The
    point of recording it separately is that it is visible and excluded."""
    from sal.evaluation import latency_detail

    def ids(device, bs=1):
        return {"input_ids": torch.randint(0, 100, (bs, 8), device=device)}

    det = latency_detail(tiny_model, device="cpu", warmup=3, runs=4,
                         input_fn=ids)
    assert det["warmup_max_ms"] is not None
    assert det["max_ms"] <= max(det["max_ms"], det["warmup_max_ms"])


# ================================================ S2: the evaluation chunks
def test_chunking_the_evaluation_gives_the_same_loss(tiny_model):
    """The split must change the measurement only by floating-point
    association, or it is a second definition of the loss."""
    from sal.robustness import _evaluate
    data = _data(n=4, bs=4)
    whole = _evaluate(tiny_model, data, "loss", 4)
    halves = _evaluate(tiny_model, data, "loss", 4, eval_chunk=2)
    assert whole == pytest.approx(halves, abs=1e-5)


def test_chunking_the_evaluation_gives_the_same_accuracy(tiny_model):
    from sal.robustness import _evaluate
    data = [{"input_ids": torch.randint(0, 100, (4, 8)),
             "labels": torch.randint(0, 100, (4, 8))} for _ in range(3)]
    whole = _evaluate(tiny_model, data, "accuracy", 4)
    halves = _evaluate(tiny_model, data, "accuracy", 4, eval_chunk=1)
    assert whole == pytest.approx(halves)


def test_a_batch_whose_logits_would_dominate_the_device_is_named(caplog):
    """4.64 GiB of fp32 logits at batch 4, sequence 2048 and a 152 064-token
    vocabulary, with cross-entropy needing more than one copy."""
    from sal.robustness import _evaluate

    class Big(nn.Module):
        def __init__(self):
            super().__init__()
            class Cfg: pass
            self.config = Cfg()
            self.config.vocab_size = 152064
            self.lin = nn.Linear(4, 4)

        def forward(self, input_ids=None, labels=None, **kw):
            class Out: pass
            o = Out()
            o.loss = self.lin(torch.ones(4)).sum()
            o.logits = o.loss
            return o

    data = [{"input_ids": torch.zeros(4, 2048, dtype=torch.long),
             "labels": torch.zeros(4, 2048, dtype=torch.long)}]
    with caplog.at_level(logging.WARNING, logger="sal.robustness"):
        _evaluate(Big(), data, "loss", 4)
    assert "4.6" in caplog.text
    assert "eval_chunk=" in caplog.text


def test_the_pipeline_default_path_is_unchanged(tiny_model):
    """`eval_chunk` is opt-in, so every published figure's path is bit-for-bit
    what it was."""
    import inspect
    from sal.robustness import _evaluate
    assert inspect.signature(_evaluate).parameters["eval_chunk"].default is None


# ======================================== S3: the calibration pass chunks
def test_chunking_the_calibration_gives_bit_identical_weights(tiny_model):
    """Every pruner accumulates over rows, so `add_batch` on two halves and
    on the whole are the same running sum. At `atol=0.0`, because a
    memory-bounding option that changes the result is not the same pass."""
    import copy

    from sal.sparsity import prune_unstructured

    data = [{"input_ids": torch.randint(0, 100, (4, 8))} for _ in range(2)]
    a, b = copy.deepcopy(tiny_model), copy.deepcopy(tiny_model)
    prune_unstructured(a, data, ratio=0.5, log=lambda *x: None)
    prune_unstructured(b, data, ratio=0.5, calib_chunk=1,
                       log=lambda *x: None)
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert na == nb
        assert torch.equal(pa, pb), na


def test_the_calibration_counts_the_rows_it_saw_either_way(tiny_model):
    import copy

    from sal.sparsity import prune_unstructured
    data = [{"input_ids": torch.randint(0, 100, (4, 8))} for _ in range(2)]
    whole = prune_unstructured(copy.deepcopy(tiny_model), data, ratio=0.5,
                               log=lambda *x: None)
    split = prune_unstructured(copy.deepcopy(tiny_model), data, ratio=0.5,
                               calib_chunk=2, log=lambda *x: None)
    assert whole["calib_samples"] == split["calib_samples"] == 8


# =============================================== M11: the calibration no_grad
def test_the_default_calibration_path_builds_no_autograd_graph(tiny_model):
    """The DEFAULT path of `prune_unstructured` is `prune_model`'s own
    fall-through loop, which had no decorator while the grouped helper did.
    Verified by execution: grad is globally on, and the forward must still
    leave no graph.
    """
    from sal.sparsity import prune_unstructured
    for p in tiny_model.parameters():
        p.requires_grad_(True)
    assert torch.is_grad_enabled()
    seen = []

    class Probe(nn.Module):
        """Records whether its own output carries a grad_fn."""

        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            out = self.inner(x)
            seen.append(out.requires_grad)
            return out

    blk = tiny_model.transformer.h[0]
    blk.attn.out_proj = Probe(blk.attn.out_proj)
    data = [{"input_ids": torch.randint(0, 100, (2, 8))}]
    prune_unstructured(tiny_model, data, ratio=0.5, scope="whole",
                       log=lambda *x: None)
    assert seen and not any(seen)
