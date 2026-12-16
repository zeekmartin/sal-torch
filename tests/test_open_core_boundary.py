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
    # The drive path is ASSEMBLED, not written. The whole-tree scan further
    # down this file looks for that literal in every tracked file, and a
    # detector whose own source is its first hit has to exempt itself, which
    # exempts exactly the file most likely to be edited by whoever adds a
    # pattern to it.
    for bad in ("sal_pro", "slice_mlp", "/scratch", "H" + ":" + "\\",
                "project_"):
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


# ======================================================= the whole-tree scan
#: Extensions whose bytes are not text and whose contents no scan can read
#: meaningfully. Listed rather than sniffed, so a new binary kind is a
#: deliberate addition to this tuple and not a silent skip.
_BINARY_SUFFIXES = (
    ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".pt", ".pth", ".bin",
    ".npy", ".npz", ".safetensors", ".whl", ".gz", ".zip", ".ico",
    ".woff", ".woff2", ".ttf", ".xlsx", ".pyc",
)


def _needles() -> dict:
    """The forbidden strings, ASSEMBLED rather than written.

    Every needle is built from fragments so that **this file contains none of
    them literally**. Without that, the scan's own source is its first hit and
    the test has to exempt itself, which is the one exemption that makes a
    leak detector useless: the file most likely to be edited by someone adding
    a pattern is the file excluded from the pattern.
    """
    h = "H" + ":" + "\\"
    return {
        "a Windows drive path": h,
        "a Windows home directory": "C" + ":" + "\\" + "Users" + "\\",
        "a POSIX home directory": "/" + "home" + "/",
        "a macOS home directory": "/" + "Users" + "/",
        # The private sibling repository. It is not a released product, so
        # naming it anywhere public discloses an unreleased one. The
        # commercial extension is NOT in this list: it is documented, by
        # name, in README.md and ROADMAP.md, on purpose.
        "a non-public sibling repository": "sal" + "-" + "certify",
        "a non-public sibling repository, module form": "sal" + "_" + "certify",
    }


def _tracked_files():
    """Every file this repository tracks, root included.

    `git ls-files` when there is a repository, and a walk when there is not,
    because this test ships inside the sdist and runs for people who have the
    tarball and no `.git`. The walk is not a lesser check: the sdist is
    exactly the set of files that were published, which is the set this test
    exists to keep clean.
    """
    import subprocess

    if (ROOT / ".git").exists():
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=str(ROOT),
            capture_output=True, text=True)
        if out.returncode == 0:
            names = [n for n in out.stdout.split("\0") if n]
            return [ROOT / n for n in names]
    found = []
    for p in ROOT.rglob("*"):
        if p.is_file() and ".git" not in p.parts:
            found.append(p)
    return found


def test_no_tracked_file_carries_a_private_path_or_a_private_repo_name():
    """**Executed over every tracked file, the repository ROOT included.**

    The gap this closes, measured. `SAL_LICENSE_OPERATIONS.md` sat at the
    root carrying prices, the private-key custody procedure, the licence id
    convention and the licence registry's path on a private machine, and it
    was published inside `sal_torch-0.8.0.tar.gz`. Nothing caught it, because
    the only check of this kind in this file read the repr of ONE record
    returned by ONE function. A scan of a return value cannot see a file, and
    the files at the root are the ones no test was looking at.
    """
    needles = _needles()
    files = _tracked_files()
    assert len(files) > 50, (
        "the file list collapsed to %d entries, so this test would pass by "
        "scanning nothing" % len(files))
    # Searched as BYTES. The result cells of the release gate are about 6 MB
    # each and there are thirty of them, so decoding every tracked file to
    # text costs real time for nothing; and a file that fails to decode must
    # still be searched rather than skipped, because "it was not valid UTF-8"
    # is not a reason a path stops being a path. Nothing is skipped for size.
    probes = [(label, needle.encode("utf-8"))
              for label, needle in needles.items()]
    offenders = []
    for path in files:
        if path.suffix.lower() in _BINARY_SUFFIXES:
            continue
        try:
            blob = path.read_bytes()
        except OSError:
            continue
        for label, needle in probes:
            if needle in blob:
                offenders.append("%s: %s (%r)"
                                 % (path.relative_to(ROOT), label, needle))
    assert not offenders, (
        "a public file carries a private path or a non-public repository "
        "name:\n  " + "\n  ".join(offenders))


def test_no_tracked_file_is_marked_an_internal_document():
    """**Executed over every tracked file.** A document that calls itself
    internal in its own title is not a borderline case, and the published
    0.8.0 sdist contained one: "sal-torch License Management: Internal
    Operations Guide".

    The marker is looked for in a HEADING in the opening lines, not anywhere
    in the body, because "internal" is an ordinary English word in a results
    write-up: README.md says comparisons are "internal to that setting" and
    ROADMAP.md speaks of a block's "internal order". Neither is a document
    marked internal, and a scan that cannot tell those apart would be turned
    off within a week.
    """
    marks = ("internal operations", "internal use only", "internal only",
             "confidential", "do not distribute")
    offenders = []
    for path in _tracked_files():
        if path.suffix.lower() not in (".md", ".rst", ".txt"):
            continue
        try:
            head = path.read_text(encoding="utf-8", errors="strict")
        except (UnicodeDecodeError, OSError):
            continue
        for line in head.splitlines()[:20]:
            if not line.lstrip().startswith("#"):
                continue
            low = line.lower()
            for mark in marks:
                if mark in low:
                    offenders.append("%s: %s" % (path.relative_to(ROOT),
                                                 line.strip()))
    assert not offenders, (
        "a file in the public repository announces itself as internal:\n  "
        + "\n  ".join(offenders))
