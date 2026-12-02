"""The query-head to key/value-group mapping for grouped-query attention.

`slice_heads()` refuses a grouped-query model today, and the refusal is
right: removing query heads without removing whole KV groups would corrupt
the mapping and return a model that **runs and is wrong**, which is worse
than one that will not load. The consequence is that head pruning delivers
no size and no speed on any recent decoder, because grouped-query attention
is the norm there — 12 query heads over 2 key/value heads on Qwen2.5-1.5B,
28 over 4 on Qwen2.5-7B, 32 over 8 on Mistral-7B-v0.3, and the Llama 3
family throughout.

This module is the mapping that lifting the refusal needs, on its own and
with nothing else depending on it yet. It answers three questions:

* which key/value head serves a given query head,
* whether a proposed set of surviving query heads can be sliced at all,
* which key/value heads survive if it can.

**The ordering is the whole correctness question.** Under
`transformers`' `repeat_kv`, each key/value head is expanded to serve a
**contiguous run** of query heads, so key/value head ``j`` serves query
heads ``j * group_size`` through ``j * group_size + group_size - 1``. If
that run were interleaved instead, every mapping here would be wrong in a
way that still produces a loadable model with plausible outputs. So the
ordering is not asserted from the documentation: ``tests/test_kv_groups.py``
**measures** it, by perturbing one key/value head of a real attention module
and recording which query heads' outputs move.

Nothing in this module slices anything. It is the part that has to be right
first.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence


class KVGroupError(ValueError):
    """A grouped-query configuration or selection that cannot be sliced."""


def head_counts(model_or_config: Any) -> dict:
    """The query and key/value head counts, from a model or a config.

    Returns ``{"num_attention_heads": int, "num_key_value_heads": int}``.
    A model whose config names no key/value head count is multi-head
    attention, where every query head has its own key and value, and that is
    reported as ``num_key_value_heads == num_attention_heads`` rather than as
    a missing value: "every head is its own group" is the true statement and
    it keeps every caller on one code path.
    """
    cfg = getattr(model_or_config, "config", model_or_config)
    q = _first_int(cfg, ("num_attention_heads", "n_head", "num_heads",
                         "n_heads"))
    if q is None:
        raise KVGroupError(
            "no query-head count on this config. The fields looked for are "
            "num_attention_heads, n_head, num_heads and n_heads; without one "
            "of them the head layout is unknown and a guess here would "
            "produce a model that runs and is wrong.")
    kv = _first_int(cfg, ("num_key_value_heads", "num_kv_heads",
                          "n_kv_heads"))
    if kv is None:
        kv = q
    return {"num_attention_heads": int(q), "num_key_value_heads": int(kv)}


def _first_int(cfg: Any, names: Sequence[str]) -> Optional[int]:
    for n in names:
        v = getattr(cfg, n, None)
        if v is None and isinstance(cfg, dict):
            v = cfg.get(n)
        if isinstance(v, int) and not isinstance(v, bool):
            return v
    return None


class KVGroupMap:
    """The mapping, for one attention layout.

    ``group_size`` is how many query heads share one key/value head.
    ``group_size == 1`` is multi-head attention, where every selection is
    sliceable and this class costs nothing.
    """

    #: Query head ``i`` belongs to key/value group ``i // group_size``.
    #: Contiguous, not interleaved. Measured, not assumed: see the module
    #: docstring and ``tests/test_kv_groups.py``.
    CONTIGUOUS = True

    def __init__(self, num_attention_heads: int,
                 num_key_value_heads: int) -> None:
        q, kv = int(num_attention_heads), int(num_key_value_heads)
        if q <= 0 or kv <= 0:
            raise KVGroupError(
                "head counts must be positive: got %d query and %d key/value"
                % (q, kv))
        if kv > q:
            raise KVGroupError(
                "%d key/value heads over %d query heads. Grouped-query "
                "attention shares key/value heads across query heads, so "
                "there cannot be more of them than there are query heads; "
                "this config is not an attention layout this package "
                "understands." % (kv, q))
        if q % kv != 0:
            raise KVGroupError(
                "%d query heads do not divide into %d key/value heads. Every "
                "grouped-query layout this package claims has an integer "
                "group size, and an uneven split would make the last group a "
                "different width -- which the mapping below cannot express "
                "and which slicing must not guess at." % (q, kv))
        self.num_attention_heads = q
        self.num_key_value_heads = kv
        self.group_size = q // kv

    # ------------------------------------------------------------ queries
    @property
    def is_grouped(self) -> bool:
        """True when more than one query head shares a key/value head."""
        return self.group_size > 1

    def group_of(self, q_head: int) -> int:
        """Which key/value head serves this query head."""
        if not 0 <= int(q_head) < self.num_attention_heads:
            raise KVGroupError(
                "query head %r is outside this layout's %d heads"
                % (q_head, self.num_attention_heads))
        return int(q_head) // self.group_size

    def queries_of(self, kv_head: int) -> list:
        """Which query heads this key/value head serves, in order."""
        if not 0 <= int(kv_head) < self.num_key_value_heads:
            raise KVGroupError(
                "key/value head %r is outside this layout's %d"
                % (kv_head, self.num_key_value_heads))
        lo = int(kv_head) * self.group_size
        return list(range(lo, lo + self.group_size))

    def groups(self) -> list:
        """Every group, as the list of query heads it serves."""
        return [self.queries_of(j) for j in
                range(self.num_key_value_heads)]

    # ------------------------------------------------------- the decision
    def plan(self, keep_q_heads: Iterable[int]) -> dict:
        """What slicing this selection would mean, or why it cannot be done.

        ``keep_q_heads`` is the query heads that SURVIVE. The result always
        carries ``sliceable``; when that is False it carries the reason and
        the two nearest aligned selections, because "this cannot be sliced"
        without "here is what can" is not an actionable refusal.

        A group is **aligned** when its query heads are either all kept or
        all removed. A group that is partly kept cannot have its key/value
        head removed, and keeping the key/value head while removing some of
        its query heads is legal but frees nothing: it is recorded as
        ``partial_groups`` so no size claim can be read off it.
        """
        keep = sorted({int(h) for h in keep_q_heads})
        for h in keep:
            self.group_of(h)                      # bounds-check each one
        if not keep:
            raise KVGroupError(
                "an empty selection removes every query head, which is not a "
                "pruned attention layer but an absent one. Slicing refuses "
                "rather than returning a model with no attention.")

        kept = set(keep)
        full, partial, empty = [], [], []
        for j, qs in enumerate(self.groups()):
            n = sum(1 for q in qs if q in kept)
            if n == len(qs):
                full.append(j)
            elif n == 0:
                empty.append(j)
            else:
                partial.append({"group": j, "kept": [q for q in qs
                                                     if q in kept],
                                "removed": [q for q in qs
                                            if q not in kept]})

        out = {
            "group_size": self.group_size,
            "is_grouped": self.is_grouped,
            "keep_q_heads": keep,
            "kv_heads_kept": sorted(full + [p["group"] for p in partial]),
            "kv_heads_removed": empty,
            "full_groups": full,
            "partial_groups": partial,
            "empty_groups": empty,
        }
        out["sliceable"] = not partial
        if partial:
            out["why"] = (
                "%d of %d key/value groups would be left partly populated: "
                "%s. Their key/value heads cannot be removed, because the "
                "query heads that remain still read them, and removing the "
                "query heads alone would renumber the rest and silently "
                "re-point every surviving query head at the wrong group. "
                "That returns a model which runs and is wrong, which is why "
                "this refuses." % (
                    len(partial), self.num_key_value_heads,
                    ", ".join("group %d keeps %s of %s"
                              % (p["group"], p["kept"],
                                 self.queries_of(p["group"]))
                              for p in partial[:4])
                    + (", ..." if len(partial) > 4 else "")))
            out["nearest_aligned"] = self.nearest_aligned(keep)
        else:
            out["why"] = (
                "every key/value group is either fully kept or fully "
                "removed, so %d key/value head(s) come out with their query "
                "heads and the surviving groups renumber consistently."
                % len(empty))
        # What a size claim may be read from. Under grouped-query attention
        # a kept-but-partial group frees no key/value parameters at all, so
        # the two numbers differ and both are reported.
        out["kv_heads_freed"] = len(empty)
        out["q_heads_freed"] = self.num_attention_heads - len(keep)
        return out

    def nearest_aligned(self, keep_q_heads: Iterable[int]) -> dict:
        """The two aligned selections either side of this one.

        ``round_up`` keeps every group that has any survivor; ``round_down``
        keeps only the groups that are already whole. Both are returned
        because the choice between them is the caller's: one prunes less
        than asked and one prunes more, and picking for them would hide a
        change in the compression ratio inside a helper.
        """
        kept = {int(h) for h in keep_q_heads}
        up, down = [], []
        for qs in self.groups():
            n = sum(1 for q in qs if q in kept)
            if n:
                up.extend(qs)
            if n == len(qs):
                down.extend(qs)
        return {
            "round_up": sorted(up),
            "round_down": sorted(down),
            "note": ("round_up keeps every group with any survivor, so it "
                     "prunes LESS than asked; round_down keeps only whole "
                     "groups, so it prunes MORE. An empty round_down means "
                     "no group survives intact and only round_up is "
                     "available."),
        }

    def aligned_head_counts(self) -> list:
        """The surviving query-head counts that are sliceable at all.

        Under grouped-query attention a layer can only lose whole groups, so
        the reachable counts are multiples of the group size. A requested
        ratio that does not land on one of these is not available on this
        model, and saying so is more useful than slicing to the nearest and
        reporting the requested figure.
        """
        return [self.group_size * k
                for k in range(1, self.num_key_value_heads + 1)]

    def __repr__(self) -> str:
        return ("KVGroupMap(%d query heads over %d key/value heads, "
                "group size %d)" % (self.num_attention_heads,
                                    self.num_key_value_heads,
                                    self.group_size))


def kv_group_map(model_or_config: Any) -> KVGroupMap:
    """The mapping for a model or a config."""
    c = head_counts(model_or_config)
    return KVGroupMap(c["num_attention_heads"], c["num_key_value_heads"])
