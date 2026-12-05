#!/usr/bin/env python3
"""Do the CHAT concept labels co-occur, even though their word lists are disjoint?

WHY. `docs/history/CHAT-CONCEPT-OVERLAP.md` measured that the chat concepts share almost no vocabulary (worst pair jaccard 0.08
across all 43 defined; the live set keeps 36 after the support floor). That eliminates the IMAGE defect - redundant labels - as the
explanation for why chat concept neurons do not always mean their names. But disjoint words do not imply disjoint events: two
concepts can share no vocabulary and still fire together constantly, e.g. greeting/farewell through conversation position, or
food/request through topic. If a pair fires together almost always, no pair of neurons can separate them and the labels ARE
redundant in effect even though they are disjoint in definition.

METHOD. Reuses the trainer's own data path exactly (`chat_data.build`, `chat_data.make_windows`, and the live concept module with
`TC_WIDE` defaulting to 1), labels every sampled training window with every concept, and reports the pairwise phi coefficient
(correlation of two binary variables) across windows. Nothing is trained and no checkpoint is touched.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1  no pair exceeds phi 0.50. The 36 kept concepts are semantically distinct categories, so redundancy in effect is not expected.
  P2  at most two pairs exceed phi 0.30, and they will be interpretable co-occurrence, chiefly the conversational-position pair
      (is_a_greeting / is_a_farewell) or a topic pair such as mentions_food / is_a_request.
  P3  the most common concept (highest support) has phi below 0.25 with every other concept, i.e. no concept behaves as a general
      "something is happening" flag.
FALSIFIER: if any pair exceeds phi 0.50, the chat concept set is redundant IN EFFECT despite being disjoint in definition, and the
image-side de-duplication work becomes necessary on the chat line after all - the same fix, for a different reason.
Usage: python3 tools/chat_concept_correlation.py [--max-windows 200000] [--window 8]
"""
import argparse, itertools, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts")) if False else None
sys.path.insert(0, os.path.join(ROOT, "lens", "scripts"))
os.chdir(ROOT)
import chat_data
import importlib


def phi_matrix(L):
    """Pairwise phi coefficient (correlation) between columns of a binary/0-1 label matrix.

    Extracted so it can be SELF-TESTED without loading the 1.1 GB corpus: a wrong formula here would silently produce a fake
    answer about concept redundancy, and this instrument has never run on real data.
    """
    L = np.asarray(L, dtype=np.float64)
    Z = (L - L.mean(0)) / (L.std(0) + 1e-9)
    phi = (Z.T @ Z) / len(L)
    np.fill_diagonal(phi, 0.0)
    return phi


def selftest():
    """Synthetic labels with KNOWN answers. If any line here fails, the real run's numbers are meaningless."""
    rng = np.random.default_rng(0)
    n = 20000
    a = (rng.random(n) < 0.3).astype(float)
    b_identical = a.copy()                       # phi must be exactly 1.0
    b_independent = (rng.random(n) < 0.3).astype(float)   # phi must be ~0
    b_opposite = 1.0 - a                         # phi must be -1.0
    # NOTE (my own bad TEST, 2026-11-14): the first version of this case flipped exactly HALF the array, which decorrelates the
    # two variables completely - phi ~ 0 is the CORRECT answer there, so the test was wrong, not the function. Flipping 30%
    # leaves a real positive correlation, which is what "partial" was meant to check.
    b_half = a.copy(); k30 = int(0.30 * n); b_half[:k30] = 1.0 - b_half[:k30]
    L = np.stack([a, b_identical, b_independent, b_opposite, b_half], axis=1)
    phi = phi_matrix(L)
    cases = [("identical", phi[0, 1], 1.0), ("independent", phi[0, 2], 0.0),
             ("opposite", phi[0, 3], -1.0)]
    ok = True
    for name, got, want in cases:
        good = abs(got - want) < 0.02
        ok &= good
        print("  %-12s phi %+.3f  expected %+.1f  -> %s" % (name, got, want, "PASS" if good else "FAIL"))
    partial = abs(phi[0, 4])
    good = 0.10 < partial < 0.95
    ok &= good
    print("  %-12s phi %+.3f  expected strictly between 0 and 1 -> %s" % ("half-flipped", phi[0, 4], "PASS" if good else "FAIL"))
    print("  diagonal zeroed: %s" % ("PASS" if np.allclose(np.diag(phi), 0.0) else "FAIL"))
    print("SELFTEST %s" % ("PASS - the phi instrument is correct" if ok else "FAILED - do not trust the real run"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-windows", type=int, default=200000)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true",
                    help="run the synthetic-data check of the phi instrument and exit, without loading the corpus")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())

    d = chat_data.build()
    ids, vocab, bounds, split = d["ids"], d["vocab"], d["bounds"], d["split"]
    print("corpus: %s tokens, %s conversations, vocab %s" % (f"{len(ids):,}", f"{len(bounds)-1:,}", len(vocab)))

    train_mask = np.zeros(len(ids), dtype=bool)
    for j in range(len(bounds) - 1):
        if split[j] == 0:
            train_mask[bounds[j]:bounds[j + 1]] = True

    # make_windows returns (X, Y) and only appends the index array when return_index=True - the 3-tuple unpack died with
    # "not enough values to unpack (expected 3, got 2)" on the first real run (2026-11-14).
    _mw = chat_data.make_windows(ids, bounds, split, a.window, which=0,
                                 max_windows=a.max_windows, seed=a.seed)
    Xtr = _mw[0]
    print("windows sampled: %s (window %d)" % (f"{len(Xtr):,}", a.window))

    cs_mod = "chat_concepts_wide" if os.environ.get("TC_WIDE", "1") == "1" else "chat_concepts"
    cmod = importlib.import_module(cs_mod)
    cs, spec = cmod.build(vocab, ids, train_mask, windows=Xtr)
    names = [c["name"] for c in cs]  # same order as concepts below
    print("concept module: %s  (%d defined, %d kept)" % (cs_mod, spec.get("n_defined", -1), spec.get("n_kept", -1)))

    # build() returns DICTS (name/ids/support/words); the trainer wraps them in Concept objects before use, so do the same.
    from lens.concepts import Concept
    concepts = [Concept(c["name"], c["ids"], support=c["support"]) for c in cs]
    L = np.zeros((len(Xtr), len(concepts)), dtype=np.float32)
    for k, c in enumerate(concepts):
        L[:, k] = np.asarray(c.labels(Xtr), dtype=np.float32).ravel()[:len(Xtr)]
    prev = L.mean(axis=0)
    print("\nsupport per concept (share of windows):")
    for k in np.argsort(-prev):
        print("  %-22s %.4f" % (names[k], prev[k]))

    phi = phi_matrix(L)

    pairs = []
    for i, j in itertools.combinations(range(len(names)), 2):
        pairs.append((phi[i, j], names[i], names[j]))
    pairs.sort(reverse=True)
    print("\nstrongest co-occurrence pairs (phi):")
    for v, n1, n2 in pairs[:10]:
        print("  %-22s ~ %-22s %+.3f" % (n1, n2, v))
    n50 = sum(1 for v, _, _ in pairs if abs(v) > 0.50)
    n30 = sum(1 for v, _, _ in pairs if abs(v) > 0.30)
    print("\npairs above |phi| 0.50: %d    above 0.30: %d    of %d pairs" % (n50, n30, len(pairs)))
    top = int(np.argmax(prev))
    print("highest-support concept %r: max |phi| with any other = %.3f"
          % (names[top], float(np.abs(phi[top]).max())))
    print("\nP1 no pair above 0.50            -> %s (%d)" % ("HOLDS" if n50 == 0 else "FAILED", n50))
    print("P2 at most two pairs above 0.30  -> %s (%d)" % ("HOLDS" if n30 <= 2 else "FAILED", n30))
    print("P3 commonest concept below 0.25  -> %s (%.3f)" % ("HOLDS" if np.abs(phi[top]).max() < 0.25 else "FAILED", float(np.abs(phi[top]).max())))
    if n50:
        print("FALSIFIER TRIGGERED: the chat labels are redundant in effect. De-duplication needed on the chat line too.")


if __name__ == "__main__":
    main()
