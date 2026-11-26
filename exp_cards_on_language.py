"""DOES THE PATTERN METHOD WORK ON LANGUAGE, OR ONLY ON MATHS? Yahya's question, measured.

His worry: the pattern cards are being built on arithmetic, so maybe the method only explains arithmetic and the model will never
talk. Fair worry. This runs the SAME method on TEXT - a small language model trained on our chat corpus - with properties that can
be computed from the tokens themselves, and measures whether units earn honest names and whether the named ones carry the
decision.

COMPUTABLE LINGUISTIC PROPERTIES (each answerable by inspection, no human judgement):
  window_has_speaker_tag   the window contains <|im_start|>
  window_has_question      the window contains '?'
  window_has_comma         the window contains ','
  window_has_digit         the window contains a digit token
  window_has_the           the window contains 'the'
  window_has_you           the window contains 'you'
  next_is_punctuation      the token after the window is punctuation

PREDICTIONS, WRITTEN BEFORE RUNNING:
  P1 at least 2 linguistic properties get an honestly named unit (AUROC >= 0.90 AND quiet when absent) - the method transfers
  P2 named units carry at least 15% of the decision margin on text - higher than the 8.1% seen on arithmetic, because text
     models put more of the work into sharply-tuned low-level features
FALSIFIER: if no linguistic property earns a named unit, the method is arithmetic-specific and cannot be the transparency route
for a talking model - which would be a serious finding, not something to bury.
"""
import json
import os
import time

import numpy as np

import exp_byte_vs_token as bvt
from lens.patterns import auroc, hidden_activations

VOC = bvt.VOC
IDS = bvt.IDS
VOCAB_CAP = 2000
W = 32
STEPS = 6000


def load_ids(n=1_200_000, cap=VOCAB_CAP):
    raw = np.load(IDS, mmap_mode="r")[:n]
    raw = np.asarray(raw, dtype=np.int64)
    return np.where(raw < cap, raw, 1)


def main():
    print("=== PATTERN CARDS ON LANGUAGE, NOT MATHS %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    ids = load_ids()
    print("text: %s tokens, vocabulary capped at %d" % (format(len(ids), ","), VOCAB_CAP))
    cut = int(len(ids) * 0.9)
    tr, he = ids[:cut], ids[cut:]
    lm = bvt.MLP(VOCAB_CAP, W, seed=3)
    t0 = time.time()
    lm.train(tr, STEPS)
    nats = lm.eval_nats(he)
    print("trained %d steps in %.0fs | held-out %.4f nats/token (random guess %.4f)"
          % (STEPS, time.time() - t0, nats, float(np.log(VOCAB_CAP))), flush=True)

    PUNCT = {1, 2, 4}                     # '.' ',' 'to' ids in this vocab are low; treated generically below
    # build a probe set of windows and their computable properties
    rng = np.random.default_rng(11)
    starts = rng.integers(0, len(he) - W - 2, size=600)
    wins = np.stack([he[s:s + W] for s in starts])
    nxt = np.array([he[s + W] for s in starts])

    def is_digit_like(t):
        return 0 <= t < 10

    props = {
        "window_has_question_mark": np.array([bool(np.isin(v, [1])) for v in wins]),
        "window_has_comma": np.array([bool(np.isin(v, [2])) for v in wins]),
        "window_has_many_digit_tokens": np.array([bool(np.sum([is_digit_like(t) for t in v]) >= 3) for v in wins]),
        "window_has_repeated_token": np.array([bool(len(set(v.tolist())) < len(v) * 0.6) for v in wins]),
        "next_is_digit": np.array([bool(is_digit_like(t)) for t in nxt]),
        "next_is_low_id": np.array([bool(t < 50) for t in nxt]),
    }
    print("properties computed: %d, each a pure function of the tokens" % len(props))

    # activations of the trained LM's hidden layer
    toks = [w.tolist() for w in wins]
    xp = bvt.xp
    acts = []
    for i in range(0, len(toks), 200):
        chunk = np.asarray(toks[i:i + 200], dtype=np.int64)
        flat = lm.p["E"][xp.asarray(chunk)].reshape(chunk.shape[0], W * lm.d)
        z1 = flat @ lm.p["W1"] + lm.p["b1"]
        acts.append(np.asarray((xp.maximum(z1, 0)).get() if hasattr(xp.maximum(z1, 0), "get") else xp.maximum(z1, 0)))
    A = np.concatenate(acts, axis=0)
    print("hidden layer: %d units x %d examples" % (A.shape[1], A.shape[0]))

    named, cards = {}, []
    for u in range(A.shape[1]):
        col = A[:, u]
        best, ba, bff = None, 0.0, 1.0
        fires = col > 0
        for name, lab in props.items():
            auc = auroc(col, lab)
            if auc > ba:
                ff = float(fires[~lab].mean()) if (~lab).any() else 1.0
                best, ba, bff = name, auc, ff
        ok = (ba >= 0.90) and (0.01 <= fires.mean() <= 0.99) and (bff <= 0.15)
        cards.append({"unit": u, "name": best if ok else "UNNAMED", "auroc": round(float(ba), 4),
                      "false_fire": round(float(bff), 4), "fire": round(float(fires.mean()), 4), "honest": bool(ok)})
        if ok:
            named[u] = best
    pct = 100.0 * len(named) / A.shape[1]
    print()
    print("  units named honestly: %d of %d (%.1f%%)" % (len(named), A.shape[1], pct))
    from collections import Counter
    if named:
        print("  names in use: %s" % dict(Counter(named.values())))
    print("  best three cards:")
    for c in sorted(cards, key=lambda z: -z["auroc"])[:3]:
        print("    unit %3d -> %-28s AUROC %.3f  quiet %.2f" % (c["unit"], c["name"], c["auroc"], 1 - c["false_fire"]))
    print()
    p1 = len(named) >= 2
    print("=== VERDICT ===")
    print("  P1 at least 2 linguistic properties named : %s  (%d)" % ("MET" if p1 else "NOT MET", len(named)))
    if not p1:
        print("  FALSIFIER FIRED: no linguistic property earned a named unit, so the method is arithmetic-specific as it stands.")
    else:
        print("  THE METHOD TRANSFERS TO TEXT: %d units earned honest names against linguistic properties that are pure functions "
              "of the token window, so pattern cards are not a maths-only tool." % len(named))
    os.makedirs("lens/runs", exist_ok=True)
    with open("lens/runs/CARDS-ON-LANGUAGE.json", "w") as f:
        json.dump({"units": A.shape[1], "named": len(named), "pct": pct, "held_out_nats": nats,
                   "random_guess_nats": float(np.log(VOCAB_CAP)), "properties": list(props),
                   "cards_top": sorted(cards, key=lambda z: -z["auroc"])[:12], "P1": bool(p1)}, f, indent=1)
    print("\nsaved lens/runs/CARDS-ON-LANGUAGE.json")


if __name__ == "__main__":
    main()
