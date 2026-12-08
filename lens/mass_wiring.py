#!/usr/bin/env python3
"""MASS-TARGETED WIRING - keep the fewest wires per word that still carry a chosen share of that word's weight.

WHY THIS EXISTS INSTEAD OF ANOTHER TOP-k. Today's measurements say a fixed wire count is the wrong knob: the dense model is already
readable at ~9 concepts per answer (9, 9, 9 across three seeds), a fixed top-10 spends 11.57 accuracy points to get to 5, and the reader's
gain is sublinear while the cost is nearly linear. A fixed count also treats every word the same, even though some words genuinely lean on
many concepts and others on a few. So this projects each word independently: keep the smallest number of wires whose absolute weights sum
to at least `mass` of the word's total, clamped between a floor and a cap. Words that are already concentrated get few wires; words that
need many keep many, but never more than the cap.

This is a projection, so the wire count is a fact at every step rather than an outcome hoped for at the end - the same lesson the shrink
budget taught earlier today.
"""
import numpy as np


def keep_counts(W, mass=0.9, floor=1, cap=None):
    """Per word: the smallest k whose largest-k absolute weights cover `mass` of that word's total absolute weight."""
    A = np.abs(W)
    K, V = A.shape
    cap = K if cap is None else min(cap, K)
    floor = max(1, min(floor, cap))
    counts = np.full(V, floor, dtype=int)
    for v in range(V):
        col = A[:, v]
        tot = col.sum()
        if tot <= 0:
            counts[v] = 0                      # a word with no weight at all keeps none; not an error
            continue
        order = np.sort(col)[::-1]
        cum = np.cumsum(order) / tot
        k = int(np.searchsorted(cum, mass) + 1)
        counts[v] = int(min(max(k, floor), cap))
    return counts


def project(W, mass=0.9, floor=1, cap=None):
    counts = keep_counts(W, mass=mass, floor=floor, cap=cap)
    A = np.abs(W)
    out = np.zeros_like(W)
    for v in range(W.shape[1]):
        k = counts[v]
        if k <= 0:
            continue
        idx = np.argpartition(-A[:, v], k - 1)[:k]
        out[idx, v] = W[idx, v]
    return out, counts
