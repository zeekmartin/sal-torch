# -*- coding: utf-8 -*-
"""The open-core boundary, asserted by execution rather than by reading.

This package is public. The commercial extension is not, and the two must
stay separable in both directions: the public package must run with the
extension absent, and it must not reach into it even when it is present.

The v0.8.0 release moves FFN neuron **selection** across that line --
magnitude and Wanda criteria, reachable from ``compress()``, labelled zeroed
and not removed, with no size or speed claim. Physical slicing, the training
of a learned neuron mask, the deployment pipeline and the export paths stay
out. So the boundary is exactly the thing most likely to be crossed by
accident in this release, and this file is where that is caught.

Cardinal rule 11: the import test installs a meta-path finder that RAISES on
any attempt to import the extension and then imports every module in the
package, so the assertion is about what the code does and not about what its
text says. The text scan is a separate, supplementary test, because a string
in a docstring is a disclosure even when nothing imports it.
"""
from __future__ import annotations

import importlib
import pkgutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "sal"

#: Top-level module names that belong to the commercial extension or to any
#: non-public sibling. A public module must not import any of them.
FORBIDDEN_IMPORTS = ("sal_pro",)


class _Tripwire:
    """A meta-path finder that raises the moment a forbidden name is imported."""

    def __init__(self, names):
        self.names = tuple(names)
        self.tripped = []

    def find_module(self, fullname, path=None):     # pragma: no cover - legacy
        self.find_spec(fullname, path)
        return None

    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if root in self.names:
            self.tripped.append(fullname)
            raise AssertionError(
                "a module of the public package imported %r. The public "
                "package must run with the commercial extension absent, so "
                "an import of it is a hard break for every community user "
                "and a disclosure of unreleased surface for everyone else."
                % (fullname,))
        return None


def _modules():
    """Every importable module under ``sal/``, by dotted name."""
    out = ["sal"]
    for info in pkgutil.iter_modules([str(PKG)]):
        out.append("sal." + info.name)
    return out


def test_every_public_module_imports_with_the_extension_forbidden():
    """The executable half, and the one that matters.

    Nothing is mocked and nothing is read: a finder sits at the front of
    ``sys.meta_path`` and raises if anything asks for the extension, and
    then every module in the package is imported for real. A lazy import
    inside a function would not be caught here, which is what
    ``test_no_module_mentions_the_extension_in_its_text`` is for.
    """
    wire = _Tripwire(FORBIDDEN_IMPORTS)
    names = _modules()
    # Drop them so the import really runs rather than hitting the cache.
    saved = {n: sys.modules.pop(n) for n in list(sys.modules)
             if n == "sal" or n.startswith("sal.")}
    sys.meta_path.insert(0, wire)
    try:
        for name in names:
            importlib.import_module(name)
    finally:
        sys.meta_path.remove(wire)
        sys.modules.update(saved)
    assert wire.tripped == []


def test_the_tripwire_actually_trips():
    """A guard that cannot fail is not a guard.

    Without this, a finder with a broken predicate would make the test above
    pass for the wrong reason, which is the failure mode cardinal rule 11
    exists for.
    """
    wire = _Tripwire(FORBIDDEN_IMPORTS)
    sys.meta_path.insert(0, wire)
    try:
        with pytest.raises(AssertionError, match="public package imported"):
            importlib.import_module("sal_pro")
    finally:
        sys.meta_path.remove(wire)
    assert wire.tripped == ["sal_pro"]


def test_no_module_mentions_the_extension_in_its_text():
    """The supplementary half: a lazy import, or a name in a docstring.

    A module name in a docstring or an error message is a published claim
    about surface that is not published, and no import test can see it
    because nothing imports it. Both halves are needed and neither replaces
    the other.
    """
    offenders = []
    for path in sorted(PKG.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for name in FORBIDDEN_IMPORTS:
            if name in text:
                offenders.append((path.name, name))
    assert offenders == [], offenders


def test_the_ffn_module_claims_no_size_and_no_speed():
    """The boundary, stated where the release puts it.

    What crossed into the public package is the SELECTION of FFN neurons and
    the quality measurement of masking them. What did not cross is physical
    removal, which is the only thing that moves size or latency. So the
    public record must carry a refusal rather than a figure, and it must say
    where the capability is without naming a path, a module or a repository.
    """
    from sal.ffn import ffn_report, select_ffn_neurons
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.up_proj = nn.Linear(8, 24, bias=False)
            self.down_proj = nn.Linear(24, 8, bias=False)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = Block()

    m = M()
    sel = select_ffn_neurons(m, 0.25, criterion="magnitude")["selection"]
    rec = ffn_report(m, sel)
    assert rec["removed"] is False
    assert rec["size_change_mb"] == 0.0
    assert "none by construction" in rec["speedup"]
    assert "commercial extension" in rec["speedup"]
    # And no path, no module name and no repository in any of it.
    blob = repr(rec)
    for bad in ("sal_pro", "slice_mlp", "/scratch", "H:\\\\", "project_"):
        assert bad not in blob, bad


def test_the_package_exports_what_the_release_says_it_does():
    """Reachable from the documented surface, which is half of M3: the FFN
    rows of the paper were produced by a research driver, and a user of the
    package could not produce them at all."""
    import inspect

    import sal
    for name in ("prune_ffn_neurons", "select_ffn_neurons",
                 "mask_ffn_neurons", "ffn_blocks", "ffn_report"):
        assert name in sal.__all__
        assert callable(getattr(sal, name))
    # And from the pipeline, not only as a loose function.
    sig = inspect.signature(sal.CompressionPipeline.compress)
    assert "ffn" in sig.parameters
    assert "ffn_criterion" in sig.parameters
