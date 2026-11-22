"""CAN THE MODEL STATE ITS OWN REASON, AS PART OF ITS ANSWER?

WHY THIS EXISTS (2026-11-22): the owner asked for a model that knows what is important and what is not, built inside the
network. Two measurements now bound the question:

  1. Distraction does NOT hurt it: 100.0% on "find the one digit and copy it" at 8, 16 and 32 decoy positions. So the model
     BEHAVES as if it knows what matters - junk does not fool it.
  2. The probe that tried to REPORT which position mattered failed: 77 out of 100 against a bar of 90. So it acts correctly
     but cannot say what it acted on.

That gap is the whole problem, and the fix follows from this project's own discovery: the machine could not add until it was
allowed to WRITE the working out, one symbol at a time. So do not probe it with a read-out head - ASK IT TO WRITE THE ANSWER
DOWN. The model's output is two tokens:

      [which position held the digit] [the digit itself]

If it can emit the position, the explanation is the model's own answer, visible, and checkable by a person - not a probe
bolted on afterwards. If it cannot, then readability for selection tasks needs a different mechanism, and that is worth
knowing too.

  input :  L positions, exactly ONE holds a real digit, the rest are decoys
  output:  the position of that digit, then the digit

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1 it states the reason: position accuracy >= 90% on held-out samples.
  P2 it still answers:   digit accuracy >= 95% on held-out samples.
  P3 both right together (the answer is usable as an explanation): >= 85%.
FALSIFIER: position accuracy < 80% -> the model cannot state which input it used even when asked to write it down, and
  "explain by emitting" does not work for selection the way it worked for carrying.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_lm import GlassLM, Momentum

N_DIG = 10                     # digit token ids 0..9
N_NOISE = 6                    # decoy token ids
NOISE0 = N_DIG
POS0 = N_DIG + N_NOISE         # position-report tokens: POS0 + p
PAD = POS0 + 64                # plenty of room for wide inputs
V = PAD + 1

L_IN = 12                      # input positions
T = L_IN + 1                   # the model reads L_IN tokens and predicts 2 answer tokens


def make_seq(rng, l_in):
    """One digit hidden among decoys, plus the position token that names where it is."""
    toks = rng.integers(NOISE0, NOISE0 + N_NOISE, size=l_in)
    p = int(rng.integers(0, l_in))
    d = int(rng.integers(0, N_DIG))
    toks[p] = d
    return toks.astype(np.int64), p, d


def to_batch(seqs, l_in, T_):
    """tokens/targets with only the two answer positions supervised."""
    n = len(seqs)
    full = np.full((n, l_in + 2), PAD, dtype=np.int64)
    for i, (toks, p, d) in enumerate(seqs):
        full[i, :l_in] = toks
        full[i, l_in] = POS0 + p
        full[i, l_in + 1] = d
    x = full[:, :T_]
    y = full[:, 1:T_ + 1].copy()
    mask = np.zeros_like(y, dtype=bool)
    mask[:, l_in - 1] = True        # predicts the position token
    mask[:, l_in] = True            # predicts the digit
    y[~mask] = -1
    return x, y


def decode(lm, toks, l_in):
    """Free-running: read the input, then emit TWO tokens, feeding each back."""
    ctx = list(toks[:l_in])
    out = []
    for _ in range(2):
        logits, _ = lm.forward(np.array(ctx, dtype=np.int64)[None, :])
        nxt = int(np.argmax(logits[0, len(ctx) - 1, :]))
        out.append(nxt)
        ctx.append(nxt)
    return out


def main():
    # global MUST be the first statement: an earlier reference (even inside a default=L_IN) makes this a SyntaxError, and I hit
    # this exact trap once before today. The compile gate caught it immediately this time, before any launch.
    global L_IN, T
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-pos", type=int, default=L_IN)
    ap.add_argument("--n-eval", type=int, default=200)
    a = ap.parse_args()

    L_IN = a.n_pos
    T = L_IN + 1
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    lm = GlassLM(V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=2 * a.d, T=T, seed=a.seed, emb_rank=4)
    print("explain-by-emitting: %d positions, one real digit among %d decoy kinds" % (L_IN, N_NOISE))
    print("the model must WRITE the position AND the digit, two tokens, no probe head")
    print("model: %s parameters, context %d" % (format(lm.n_params(), ","), T))

    ev = [make_seq(np.random.default_rng(10_000 + i), L_IN) for i in range(a.n_eval)]
    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    rr = np.random.default_rng(a.seed + 1)
    for step in range(1, a.steps + 1):
        seqs = [make_seq(rr, L_IN) for _ in range(a.batch)]
        x, y = to_batch(seqs, L_IN, T)
        loss, acc, grads = lm.loss_and_grads(x, y, unk=-1)
        opt.step(grads)
        if step % 500 == 0 or step == 1:
            print("step %5d/%d  loss %.4f  token acc %.1f%%  %.0fs"
                  % (step, a.steps, loss, 100 * acc, time.time() - t0), flush=True)

    # ---------- verdict ----------
    pos_ok = dig_ok = both = 0
    shown = 0
    for toks, p, d in ev:
        out = decode(lm, toks, L_IN)
        gp, gd = out[0] - POS0, out[1]
        ok_p, ok_d = (gp == p), (gd == d)
        pos_ok += ok_p
        dig_ok += ok_d
        both += ok_p and ok_d
        if shown < 4:
            shown += 1
            print("  input %s | digit %d at position %d | model said position %s digit %s"
                  % (list(toks[:L_IN]), d, p, gp if 0 <= gp < L_IN else "OUT-OF-RANGE", gd))
    n = len(ev)
    pa, da, ba = 100 * pos_ok / n, 100 * dig_ok / n, 100 * both / n

    # ---------- SECOND MEASUREMENT: does it actually follow the input, or did it find a shortcut? ----------
    # A clean 100.0% on the first try is exactly the shape that hid the ternary defect this morning, so before any of this
    # is believed the model has to survive changing the input in a way whose correct answer is known:
    #   MOVED : the same digit put at a DIFFERENT position -> the emitted position must move with it
    #   SWAPPED: the same position holding a DIFFERENT digit -> the emitted digit must change, the position must not
    # If it cannot do both, its 100.0% was reading something other than where the digit is.
    rng2 = np.random.default_rng(777)
    moved_ok = swap_ok = swap_pos_ok = 0
    for toks, p, d in ev:
        q = int((p + 1 + int(rng2.integers(0, L_IN - 1))) % L_IN)      # a different position, guaranteed
        mv = toks.copy()
        mv[p] = int(rng2.integers(NOISE0, NOISE0 + N_NOISE))           # the old spot becomes a decoy
        mv[q] = d
        out = decode(lm, mv, L_IN)
        moved_ok += (out[0] - POS0 == q) and (out[1] == d)
        sw = toks.copy()
        nd = (d + 1 + int(rng2.integers(0, N_DIG - 1))) % N_DIG        # a different digit value
        sw[p] = nd
        out2 = decode(lm, sw, L_IN)
        swap_ok += (out2[1] == nd)
        swap_pos_ok += (out2[0] - POS0 == p)
    print()
    print("SECOND MEASUREMENT (the input is changed, the right answer is known):")
    print("  digit MOVED to another position -> model follows it: %.1f%%" % (100 * moved_ok / n))
    print("  digit value SWAPPED -> model reports the new value: %.1f%%" % (100 * swap_ok / n))
    print("  digit value SWAPPED -> position left unchanged:     %.1f%%" % (100 * swap_pos_ok / n))
    tracks = (moved_ok / n >= 0.95) and (swap_ok / n >= 0.95) and (swap_pos_ok / n >= 0.95)
    print("  VERDICT: %s" % ("it really follows the input" if tracks else
                             "IT DOES NOT FOLLOW THE INPUT - the headline 100% cannot be believed"))
    print()
    print("RESULT position stated correctly = %.1f%% | digit correct = %.1f%% | both = %.1f%% (n=%d)"
          % (pa, da, ba, n))
    print("P1 states the reason (position >= 90%%):    %s  (%.1f%%)" % ("MET" if pa >= 90 else "NOT MET", pa))
    print("P2 still answers (digit >= 95%%):           %s  (%.1f%%)" % ("MET" if da >= 95 else "NOT MET", da))
    print("P3 usable explanation (both >= 85%%):       %s  (%.1f%%)" % ("MET" if ba >= 85 else "NOT MET", ba))
    if not tracks:
        print("OUTCOME: EXPLANATION_NOT_TRACKING")
        print("EXPLAIN-EMIT COMPLETE")
        return
    if pa < 80:
        print("FALSIFIER (position < 80%):                 FIRED - explain-by-emitting does not work for selection")
        print("OUTCOME: CANNOT_STATE_REASON")
    elif ba >= 85:
        print("FALSIFIER (position < 80%):                 not fired")
        print("OUTCOME: EXPLAINS_BY_EMITTING")
    else:
        print("FALSIFIER (position < 80%):                 not fired")
        print("OUTCOME: PARTIAL_REASON")
    print("EXPLAIN-EMIT COMPLETE")


if __name__ == "__main__":
    main()
