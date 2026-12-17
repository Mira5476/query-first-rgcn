"""Shared guard for every combiner fit (AUDIT_DUPLICATES.md).

The team's fusion.fit is called unchanged, but only after checking that each (query, seed) appears once among the
training queries. A query is (condition, pathway, draw). The names test on the 256 lists once fitted on every query
four times; this stops that from happening silently again.
"""
from __future__ import annotations
from settings import TEAM_ROOT  # noqa: E402,F401  (paths; puts the team package on sys.path)

import sys
from collections import Counter

from pathway_completion import fusion  # noqa: E402  (the team's combiner, unchanged)


def qkey(q, seed=None):
    """(condition, pathway, draw, seed) of a query-table entry; seed taken from the entry unless given."""
    return (str(q.get("condition", "hard")), int(q["path"]), int(q["draw"]), int(q["seed"] if seed is None else seed))


def assert_unique(keys, what="training queries"):
    counts = Counter(keys)
    dup = {k: n for k, n in counts.items() if n > 1}
    if dup:
        k, n = next(iter(dup.items()))
        raise AssertionError(f"{len(dup)} (query, seed) keys repeated among {len(counts)} {what}, e.g. {k} x{n}")


def fit(blocks, keys, seed, *args, **kwargs):
    """fusion.fit(blocks, seed, ...) after checking one key per block and no repeated (query, seed)."""
    keys = list(keys)
    assert len(keys) == len(blocks), (len(keys), len(blocks))
    assert_unique(keys)
    return fusion.fit(blocks, seed, *args, **kwargs)
