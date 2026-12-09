"""Partitioned wire assignment for the concept->vocab matrix (answer.W, shape [concepts, vocab]).

WHY THIS EXISTS (measured 2026-12-09, lens/runs/AUTOPILOT-LOG.md):
The CON200 arm applies an INDEPENDENT per-row top-k projection every step
(train_chat_prefix3_density.py:990, np.argpartition(-|W|, k-1, axis=1)). 42 rows x 200 picks
= 8,400 wires over a 6,256-word vocabulary, i.e. an in-degree of 8,400/6,256 = 1.3427 in total.
But independent top-k lets the 42 rows overlap: measured reach on denscon200_s0 ep5 and ep10 is
74.23 % / 73.99 % of words, against the arm's own VOID guard of 100 %. Expected coverage under
uniform placement is 73.89 %, so the arm is behaving exactly as the arithmetic predicts and simply
cannot satisfy its guard at any epoch. The knob (200 words per concept) is fine; the ASSIGNMENT
is what breaks reach.

THIS MODULE: instead of re-picking each row's top-k every step, build ONE boolean mask that
  - gives every concept exactly `per_concept` words        (row sums all equal the budget)
  - gives every word at least one incoming wire            (reach 100 % by construction)
  - spends the spare slots on the strongest remaining weights
  - is then held FIXED, so the projection is a hard architectural constraint, not a race between
    the gradient and a moving mask.
The number of wires is unchanged (8,400), so a run that uses this mask differs from CON200 in the
assignment rule and nothing else.

Nothing here trains or touches a checkpoint. `python3 lens/sparse_assign.py` runs the self-test
and prints the three numbers the CON200 guard reads (nonzeros, in-degree, reach).
"""
import numpy as np


def build_partition_mask(W, per_concept):
    """Return a boolean mask of W.shape with per_concept True per row and every column reachable.

    W: [concepts, vocab] weight matrix (real magnitudes decide WHICH words go where; only the
    magnitudes are read, the mask is what gets applied).
    per_concept: exact number of words each concept may pull (row budget, axis=1).

    Raises ValueError when the budget cannot reach every word, instead of returning a mask that
    silently repeats the CON200 failure.
    """
    W = np.asarray(W, dtype=float)
    if W.ndim != 2:
        raise ValueError("expected a 2-D [concepts, vocab] matrix, got shape %s" % (W.shape,))
    C, V = W.shape
    per_concept = int(per_concept)
    if per_concept <= 0:
        raise ValueError("per_concept must be positive")
    tap = C * per_concept                      # total wires available
    if tap < V:
        raise ValueError(
            "budget cannot reach every word: %d concepts x %d = %d wires < %d words. "
            "A mask built here would leave %d words with no incoming wire, which is the CON200 "
            "defect. Raise per_concept to at least %d."
            % (C, per_concept, tap, V, V - tap, -(-V // C)))

    A = np.abs(W)
    cap = np.full(C, per_concept, dtype=np.int64)
    mask = np.zeros((C, V), dtype=bool)

    # Rank of each word's concepts, best first (ties broken by concept index, so deterministic).
    order = np.argsort(-A, axis=0, kind="stable")          # [C, V], order[r, w] = concept id

    # Pass 1 - reach: every word takes its strongest concept that still has room.
    # Words are processed strongest-first so the words with the most decisive best-concept win
    # their first choice; weaker words fall through to their next-best concept.
    best_w = A[order[0, np.arange(V)], np.arange(V)]
    for w in np.argsort(-best_w, kind="stable"):
        for c in order[:, w]:
            if cap[c] > 0:
                mask[c, w] = True
                cap[c] -= 1
                break

    # Pass 2 - spend the spare slots (tap - V of them, or 0 when the budget is exactly V) on the
    # largest weights that are not wired yet, never exceeding a row's remaining budget.
    spare = int(tap - V)
    if spare > 0:
        cand_w, cand_c, cand_a = [], [], []
        for r in range(C):
            free_rows = np.nonzero(~mask[r])[0]
            if free_rows.size == 0:
                continue
            cand_w.append(free_rows)
            cand_c.append(np.full(free_rows.size, r, dtype=np.int64))
            cand_a.append(A[r, free_rows])
        if cand_w:
            cw = np.concatenate(cand_w)
            cc = np.concatenate(cand_c)
            ca = np.concatenate(cand_a)
            for i in np.argsort(-ca, kind="stable"):
                if spare <= 0:
                    break
                r, w = int(cc[i]), int(cw[i])
                if cap[r] > 0 and not mask[r, w]:
                    mask[r, w] = True
                    cap[r] -= 1
                    spare -= 1

    return mask


def verify_mask(mask, W_shape_vocab=None):
    """The numbers the CON200 VOID guard reads, computed from the mask alone."""
    mask = np.asarray(mask, dtype=bool)
    C, V = mask.shape
    nnz = int(mask.sum())
    row = mask.sum(axis=1)
    col = mask.sum(axis=0)
    return {
        "shape": [int(C), int(V)],
        "nonzeros": nnz,
        "in_degree": nnz / float(V),
        "reach_pct": 100.0 * int((col > 0).sum()) / float(V),
        "words_without_wire": int((col == 0).sum()),
        "row_min": int(row.min()),
        "row_median": float(np.median(row)),
        "row_max": int(row.max()),
        "col_min": int(col.min()),
        "col_max": int(col.max()),
    }


def apply_mask(W, mask):
    """Zero everything the mask does not keep. Idempotent: apply_mask(apply_mask(W)) == apply_mask(W)."""
    W = np.asarray(W, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if W.shape != mask.shape:
        raise ValueError("shape mismatch: W %s vs mask %s" % (W.shape, mask.shape))
    return np.where(mask, W, 0.0)


def _report(name, W, per_concept):
    m = build_partition_mask(W, per_concept)
    v = verify_mask(m)
    applied = apply_mask(W, m)
    again = apply_mask(applied, m)
    v["mask_equals_applied_nonzeros"] = int((applied != 0).sum()) == v["nonzeros"]
    v["idempotent"] = bool(np.array_equal(applied, again))
    print("%-28s concepts=%d vocab=%d per_concept=%d -> nnz=%d in-degree=%.4f reach=%.2f%% "
          "no-wire words=%d rows[%d,%g,%d] cols[%d,%d] idempotent=%s"
          % (name, v["shape"][0], v["shape"][1], per_concept, v["nonzeros"], v["in_degree"],
             v["reach_pct"], v["words_without_wire"], v["row_min"], v["row_median"],
             v["row_max"], v["col_min"], v["col_max"], v["idempotent"]))
    return v


def _selftest():
    C, V, K = 42, 6256, 200          # the real CON200 shape
    ok = True

    # 1) The defect this module exists to fix: independent row top-k cannot reach every word.
    rng = np.random.default_rng(0)
    Wr = rng.standard_normal((C, V))
    keep = np.argpartition(-np.abs(Wr), K - 1, axis=1)[:, :K]
    indep = np.zeros((C, V), dtype=bool)
    np.put_along_axis(indep, keep, True, axis=1)
    vi = verify_mask(indep)
    print("%-28s concepts=%d vocab=%d per_concept=%d -> nnz=%d in-degree=%.4f reach=%.2f%% "
          "no-wire words=%d  (the CON200 rule, for contrast)"
          % ("independent per-row top-k", C, V, K, vi["nonzeros"], vi["in_degree"],
             vi["reach_pct"], vi["words_without_wire"]))
    if vi["reach_pct"] >= 100.0:
        print("SELFTEST FAIL: independent top-k reached 100%%, so this comparison is not the CON200 case")
        ok = False
    expect_uniform = 100.0 * (1.0 - (1.0 - K / float(V)) ** C)
    print("%-28s expected reach under uniform placement: %.2f%%" % ("", expect_uniform))

    # 2) The partition on a deterministic random matrix.
    v1 = _report("partition(random)", Wr, K)
    ok &= (v1["reach_pct"] == 100.0 and v1["nonzeros"] == C * K
           and v1["row_min"] == v1["row_max"] == K and v1["idempotent"])

    # 3) SKEWED weights: one concept is the argmax for most words, so pass 1 must spill into
    #    second-best concepts instead of overfilling that row. This is the real risk case.
    Ws = rng.standard_normal((C, V)) * 0.1
    Ws[0] += 3.0
    v2 = _report("partition(skewed row0)", Ws, K)
    ok &= (v2["reach_pct"] == 100.0 and v2["nonzeros"] == C * K and v2["row_max"] == K)

    # 4) TIGHT budget: exactly one wire per word (6,256 wires) cannot be 42 x equal rows;
    #    the builder must still reach every word and must not exceed the per-row budget.
    Kt = 150                          # 42 x 150 = 6,300 >= 6,256
    v3 = _report("partition(tight k=150)", Wr, Kt)
    ok &= (v3["reach_pct"] == 100.0 and v3["row_max"] <= Kt and v3["nonzeros"] <= C * Kt)

    # 5) IMPOSSIBLE budget must raise, not silently produce the CON200 defect.
    try:
        build_partition_mask(Wr, 100)   # 42 x 100 = 4,200 < 6,256
        print("SELFTEST FAIL: impossible budget 100 was accepted")
        ok = False
    except ValueError as e:
        print("partition(k=100) refused as designed: %s" % str(e).split(".")[0])

    print("SELFTEST %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_selftest())
