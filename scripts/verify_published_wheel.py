#!/usr/bin/env python3
"""Verify that what an index serves is the wheel that was tested.

Run this after an upload to TestPyPI or PyPI, before telling anyone the
release is out. It installs the published package into a **fresh venv with
nothing of the development tree on its path** and then answers four
questions, in order of how much they are worth:

1. **Is the published artifact byte-identical to the one that was tested?**
   The file is downloaded from the index and its SHA-256 compared against
   ``--expect-sha256``. Everything else in this script is a property of some
   code; this is a property of *that* code. If it fails, nothing below it
   means anything.
2. **Does ``import sal`` resolve to the fresh venv?** Checked by resolving
   every ``sal`` on ``sys.path`` and printing the list the winner won
   against, because "the right one was imported" is a claim about shadowing.
3. **Does the public package run with the commercial extension absent?** A
   meta-path finder raises if anything imports it, and then every module in
   the package is imported for real. Absence from ``sys.modules`` would prove
   nothing: a module could import it and succeed.
4. **Do the release's own headline behaviours hold in the installed copy?**
   Not a test suite, which CI runs on the source; a handful of assertions
   that the thing people will ``pip install`` is the thing the release notes
   describe.

**This script never handles a token.** It only reads a public index.

    python scripts/verify_published_wheel.py \\
        --index-url https://test.pypi.org/simple/ \\
        --version 0.8.0 \\
        --expect-sha256 <the digest of the wheel that was tested>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PACKAGE = "sal-torch"
IMPORT_NAME = "sal"
FORBIDDEN = ("sal_pro",)
NL = chr(10)

PYPI = "https://pypi.org/simple/"


def run(cmd, **kw):
    print("  $ %s" % " ".join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], capture_output=True,
                          text=True, **kw)


def must(r, what):
    if r.returncode != 0:
        print((r.stdout or "")[-3000:])
        print((r.stderr or "")[-3000:])
        raise SystemExit("FAILED: %s (exit %d)" % (what, r.returncode))
    return r


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------- what runs inside the venv
PROBE = r'''
import importlib, json, pkgutil, sys
from pathlib import Path

FORBIDDEN = ("sal_pro",)

class Tripwire:
    def __init__(self):
        self.tripped = []
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in FORBIDDEN:
            self.tripped.append(fullname)
            raise AssertionError(
                "the published package imported %r. It must run with the "
                "commercial extension absent." % (fullname,))
        return None
    def find_module(self, fullname, path=None):
        self.find_spec(fullname, path)
        return None

out = {"sys_path": [p for p in sys.path if p]}

def every_sal():
    found = []
    for entry in sys.path:
        if not entry:
            continue
        p = Path(entry)
        for cand in (p / "sal" / "__init__.py", p / "sal.py"):
            if cand.is_file():
                found.append(str(cand))
    return found

out["every_sal_on_the_path"] = every_sal()

import sal
out["version"] = sal.__version__
out["file"] = sal.__file__
out["prefix"] = sys.prefix

# Every module in the package, imported for real, with the tripwire armed.
wire = Tripwire()
names = ["sal"] + ["sal." + m.name
                   for m in pkgutil.iter_modules([str(Path(sal.__file__).parent)])]
for n in list(sys.modules):
    if n == "sal" or n.startswith("sal."):
        del sys.modules[n]
sys.meta_path.insert(0, wire)
try:
    for n in names:
        importlib.import_module(n)
finally:
    sys.meta_path.remove(wire)
out["modules_imported"] = len(names)
# A SNAPSHOT, not an alias. The can-fail check below trips the same wire on
# purpose, and binding the live list here made that deliberate trip read as
# a boundary breach by the published package: the published 0.8.0 wheel was
# reported as importing sal_pro when its 25 modules import nothing of the
# kind. The filter that was meant to undo it rebound `wire.tripped` to a new
# list, which left this entry pointing at the old one.
out["tripwire_tripped"] = list(wire.tripped)

# The tripwire must be able to fail, or it proves nothing.
sys.meta_path.insert(0, wire)
try:
    try:
        importlib.import_module("sal_pro")
        out["tripwire_works"] = False
    except AssertionError:
        out["tripwire_works"] = True
    except Exception:
        out["tripwire_works"] = False
finally:
    sys.meta_path.remove(wire)

# --- the release's own headline behaviours, in the installed copy -------
import inspect
import sal.recovery as R
from sal.quantize import DEFAULT_GROUP_SIZE, auto_backends, available_backends

checks = {}
checks["ffn_selection_is_exported"] = all(
    callable(getattr(sal, n, None))
    for n in ("prune_ffn_neurons", "select_ffn_neurons", "mask_ffn_neurons"))
checks["compress_reaches_ffn"] = (
    "ffn" in inspect.signature(sal.CompressionPipeline.compress).parameters)
checks["compress_reaches_unstructured"] = (
    "unstructured" in
    inspect.signature(sal.CompressionPipeline.compress).parameters)
checks["recover_has_no_default_lr"] = (
    inspect.signature(R.recover_model).parameters["lr"].default is None)
checks["pipeline_forwards_grad_norm_bound"] = (
    "grad_norm_bound" in
    inspect.signature(sal.CompressionPipeline.recover).parameters)
checks["pipeline_can_train_a_control"] = hasattr(
    sal.CompressionPipeline, "matched_control")
checks["inference_benchmark_exists"] = hasattr(
    sal.CompressionPipeline, "inference_benchmark")
checks["gradient_bound_is_1e10"] = R.GRADIENT_NORM_BOUND == 1.0e10
checks["auto_excludes_torch_ao"] = (
    "torch_ao" not in auto_backends("int8")
    and "torch_ao" not in auto_backends("int4"))
checks["int4_has_a_backend"] = bool(available_backends("int4"))
checks["default_group_is_128"] = DEFAULT_GROUP_SIZE == 128
checks["report_refuses_a_size_claim_for_masked"] = (
    "no size reduction" in sal.CompressionReport.NO_SIZE_CLAIM)

# One real execution, so this is not a list of attribute lookups: select
# FFN neurons on a two-layer gated block and read the honest label back.
import torch
import torch.nn as nn

class Blk(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(16, 48, bias=False)
        self.up_proj = nn.Linear(16, 48, bias=False)
        self.down_proj = nn.Linear(48, 16, bias=False)
    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x))
                              * self.up_proj(x))

class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = Blk()
    def forward(self, x):
        return self.mlp(x)

torch.manual_seed(0)
m = M()
x = torch.randn(2, 4, 16)
with torch.no_grad():
    before = m(x).clone()
rec = sal.prune_ffn_neurons(m, ratio=0.25, criterion="magnitude",
                            log=lambda *a, **k: None)
with torch.no_grad():
    after = m(x)
checks["ffn_masking_changes_the_forward"] = not torch.allclose(before, after)
checks["ffn_record_refuses_size_and_speed"] = (
    rec["removed"] is False and rec["size_change_mb"] == 0.0
    and rec["speedup"].startswith("none by construction"))
checks["ffn_notional_is_reported"] = rec["params_zeroed_notional"] > 0

out["checks"] = checks
print("@@PROBE@@" + json.dumps(out))
'''


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-url", default="https://test.pypi.org/simple/")
    ap.add_argument("--version", required=True)
    ap.add_argument("--expect-sha256", default=None,
                    help="the digest of the wheel that was tested. Without "
                         "it the strongest check in this script is skipped, "
                         "and the script says so rather than passing "
                         "quietly.")
    ap.add_argument("--keep", action="store_true",
                    help="leave the temporary venv in place")
    a = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="verify_sal_"))
    venv = tmp / "venv"
    dl = tmp / "download"
    dl.mkdir()
    print("workspace: %s" % tmp)
    failures = []

    try:
        # ---- 1. the artifact itself -----------------------------------
        print(NL + "1. the published artifact, downloaded and digested")
        must(run([sys.executable, "-m", "venv", str(venv)]),
             "creating the venv")
        py = venv / ("Scripts" if os.name == "nt" else "bin") / "python"
        must(run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"]),
             "upgrading pip in the venv")
        must(run([py, "-m", "pip", "download", "--no-deps", "--only-binary",
                  ":all:", "--dest", str(dl), "--index-url", a.index_url,
                  "--extra-index-url", PYPI,
                  "%s==%s" % (PACKAGE, a.version)]),
             "downloading the wheel from the index")
        wheels = sorted(dl.glob("*.whl"))
        if len(wheels) != 1:
            raise SystemExit("expected exactly one wheel, got %s"
                             % [w.name for w in wheels])
        got = sha256(wheels[0])
        print("  served: %s" % wheels[0].name)
        print("  sha256: %s" % got)
        if a.expect_sha256:
            print("  tested: %s" % a.expect_sha256)
            if got != a.expect_sha256:
                failures.append(
                    "the index serves a DIFFERENT artifact from the one that "
                    "was tested. Nothing below this line means anything "
                    "about the tested package.")
                print("  MISMATCH")
            else:
                print("  IDENTICAL to the tested wheel")
        else:
            print("  NOT CHECKED: no --expect-sha256 was given, so the "
                  "strongest check in this script did not run")

        # ---- 2-4. inside a clean venv ---------------------------------
        print(NL + "2. installing it into a venv with no development tree")
        must(run([py, "-m", "pip", "install", "-q", "--index-url",
                  a.index_url, "--extra-index-url", PYPI,
                  "%s==%s" % (PACKAGE, a.version)]),
             "installing from the index")

        probe = tmp / "probe.py"
        probe.write_text(PROBE, encoding="utf-8")
        # cwd is the temp directory, and PYTHONPATH is cleared, so nothing
        # of a checkout can be picked up by accident.
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        r = run([py, str(probe)], cwd=str(tmp), env=env)
        if r.returncode != 0:
            print((r.stdout or "")[-3000:])
            print((r.stderr or "")[-3000:])
            raise SystemExit("the probe did not run")
        line = [ln for ln in r.stdout.splitlines()
                if ln.startswith("@@PROBE@@")]
        if not line:
            raise SystemExit("the probe produced no result:" + NL + r.stdout)
        out = json.loads(line[0][len("@@PROBE@@"):])

        print("  sal %s from %s" % (out["version"], out["file"]))
        if out["version"] != a.version:
            failures.append("the installed version is %s, not %s"
                            % (out["version"], a.version))
        if not out["file"].startswith(out["prefix"]):
            failures.append("sal.__file__ is not inside the fresh venv: %s"
                            % out["file"])
        others = [f for f in out["every_sal_on_the_path"]
                  if not f.startswith(out["prefix"])]
        print("  every sal on sys.path: %d" % len(out["every_sal_on_the_path"]))
        for f in others:
            print("    also present: %s" % f)
            failures.append("another sal is on sys.path: %s" % f)

        print(NL + "3. the open-core boundary, with the extension forbidden")
        print("  modules imported: %d" % out["modules_imported"])
        print("  tripwire tripped: %s" % (out["tripwire_tripped"] or "nothing"))
        print("  tripwire can fail: %s" % out["tripwire_works"])
        if out["tripwire_tripped"]:
            failures.append("the published package imported %s"
                            % out["tripwire_tripped"])
        if not out["tripwire_works"]:
            failures.append("the tripwire could not be made to fire, so its "
                            "silence proves nothing")

        print(NL + "4. the release's headline behaviours, in the installed copy")
        for k, v in out["checks"].items():
            print("  %-42s %s" % (k, "OK" if v else "WRONG"))
            if not v:
                failures.append("behaviour check failed: %s" % k)

    finally:
        if not a.keep:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(NL + "kept: %s" % tmp)

    print(NL + ("VERIFIED" if not failures else "NOT VERIFIED"))
    for f in failures:
        print("  - %s" % f)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
