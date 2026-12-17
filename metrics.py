"""Recall@K with ties in expectation, and the group bootstrap."""

from __future__ import annotations

import numpy as np


def recall_at_k(scores: np.ndarray, hidden: np.ndarray, excluded: np.ndarray, k: int = 20) -> float:
    """Share of hidden members in the top k, excluded candidates removed.

    A tie block straddling the cutoff credits each of its members with the
    share of the block's slots that fall inside the top k.
    """
    s = np.asarray(scores, dtype=np.float64).copy()
    s[np.asarray(excluded, dtype=int)] = -np.inf
    n_cand = np.isfinite(s).sum()
    k = min(k, int(n_cand))
    kth = np.partition(-s, k - 1)[k - 1] * -1.0
    greater = s > kth
    equal = s == kth
    slots = k - int(greater.sum())
    credit = greater.astype(float)
    credit[equal] = slots / int(equal.sum())
    return float(credit[np.asarray(hidden, dtype=int)].sum() / len(hidden))


def in_top_k(scores: np.ndarray, item: int, excluded: np.ndarray, k: int = 20) -> float:
    """Expected membership of one item in the top k (1, 0 or a tie share)."""
    return recall_at_k(scores, np.array([item]), excluded, k)


def group_bootstrap(values: np.ndarray, groups: np.ndarray, n: int = 10_000, seed: int = 2026):
    """Mean over units, resampling whole groups; returns (mean, lo, hi)."""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n, len(uniq)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    return float(values.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
