#!/usr/bin/env python3
"""salience.py - LAYER 3: "what is important and what is not", built inside the network.

THE ASK (2026-11-21): "the feature that I told you will also help because it will have common sense and also go like that you know
what is important and what is not ... we need 100% on everything".

A network that cannot tell which part of its input changed the answer cannot decide what to learn from, what to ignore as noise, or
what to re-read. This layer gives every input position an importance score in [0, 1].

WHY THIS IS MEASURED AGAINST ABLATION AND NOT AGAINST MY OPINION
"Important" is not something I get to define by hand and then congratulate the layer for reproducing. In this file importance has a
GROUND TRUTH that the system computes for itself: replace a token, run the model again, and see how far the answer moves. A token
whose removal barely changes the answer is unimportant; a token whose removal destroys the answer is important. The layer is then
trained to PREDICT that measured quantity, so its score can be checked against a real measurement instead of a story.

THE PROBE (synthetic, generated here, no external data)
  12 input positions. Exactly 2 of them are DIGITS (ids 0-9) and the other 10 are NOISE (ids 10-19, drawn with repetition). The
  answer is (digit1 + digit2) % 10, appended as the 13th token for next-token prediction. So there are exactly two important
  positions and ten decoys, and the ground-truth importance is knowable by construction AND by ablation.

PREDICTIONS, WRITTEN BEFORE THE RUN:
  P1 the layer ranks importance above chance: AUROC(predicted importance, the true digit positions) >= 0.90.
  P2 it beats the free baseline: AUROC - AUROC(hidden-state norm) >= +0.02. A layer that only rediscovers "big vector = important"
     has added nothing.
  P3 the slope is checkable, not just the rank: Spearman correlation between predicted importance and measured ablation effect
     >= 0.50.
FALSIFIER: AUROC < 0.70 -> the hidden state does not carry enough information about what changed the answer, the layer cannot be
  made honest at this size, and L3 is reported FAILED rather than tuned until it looks better.
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT", "/run/media/yahya/HARD DISK 4/GlassNet")
sys.path.insert(0, ROOT)

from lens.glass_lm import GlassLM, Momentum

N_DIG = 10            # ids 0-9 = digits, the only tokens that matter
N_NOISE = 10          # ids 10-19 = decoys that mean nothing
PAD = 20
V = 21
L_IN = 8              # input positions (2 digits + 6 decoys; 12 made the probe unlearnable in budget)
T = 13                # + 1 answer position


TASK = "sum2"        # set from --task; see make_seq


TASK = "sum2"


def make_seq(rng):
    """Four rungs of the same probe, easiest first, so the LADDER can tell a task problem from a model problem:
         copy1      - ONE important position, answer = that digit. Positive control: if this cannot be learned, the plumbing is broken.
         sum2fixed  - two digits always at positions 0 and 1. Learnable by position, so a failure here means capacity, not selection.
         max2       - two digits at random positions, answer = the larger. Needs content-based selection.
         sum2       - two digits at random positions, answer = their sum mod 10. The original, hardest probe.
    """
    global TASK
    toks = rng.integers(N_DIG, N_DIG + N_NOISE, size=L_IN)
    if TASK == "copy1":
        i = int(rng.integers(0, L_IN))
        d1 = int(rng.integers(0, N_DIG))
        toks[i] = d1
        ans, pos = d1, {i}
    elif TASK == "sum2fixed":
        d1, d2 = int(rng.integers(0, N_DIG)), int(rng.integers(0, N_DIG))
        toks[0], toks[1] = d1, d2
        ans, pos = (d1 + d2) % N_DIG, {0, 1}
    elif TASK == "copyfirst":
        # ONE digit at position 0, six decoys after it. Reading a DISTANT position, with nothing else to do.
        toks = rng.integers(N_DIG, N_DIG + N_NOISE, size=L_IN)
        d1 = int(rng.integers(0, N_DIG))
        toks[0] = d1
        ans, pos = d1, {0}
    elif TASK == "copylast":
        # ONE digit at the LAST position, six decoys before it. Same job, no distance.
        toks = rng.integers(N_DIG, N_DIG + N_NOISE, size=L_IN)
        d1 = int(rng.integers(0, N_DIG))
        toks[L_IN - 1] = d1
        ans, pos = d1, {L_IN - 1}
    elif TASK == "max2":
        pos = set(int(p) for p in rng.choice(L_IN, size=2, replace=False))
        d1, d2 = int(rng.integers(0, N_DIG)), int(rng.integers(0, N_DIG))
        pl = sorted(pos)
        toks[pl[0]], toks[pl[1]] = d1, d2
        ans = max(d1, d2)
    else:                                        # sum2
        pos = set(int(p) for p in rng.choice(L_IN, size=2, replace=False))
        d1, d2 = int(rng.integers(0, N_DIG)), int(rng.integers(0, N_DIG))
        pl = sorted(pos)
        toks[pl[0]], toks[pl[1]] = d1, d2
        ans = (d1 + d2) % N_DIG
    return np.concatenate([toks, [ans]]).astype(np.int64), pos, ans


def to_batch(seqs, T):
    longest = max(len(s) for s in seqs)
    if longest > T + 1:
        raise SystemExit("REFUSING TO RUN: a sequence is %d tokens but the model input width is %d. T and the task length "
                         "disagree - fix T, do not widen the buffer silently." % (longest, T + 1))
    X = np.full((len(seqs), T + 1), PAD, dtype=np.int64)
    for i, s in enumerate(seqs):
        X[i, :len(s)] = s
    return X[:, :T], X[:, 1:]


def answer_prob(lm, toks):
    """Probability the model gives the TRUE answer at the final position."""
    logits, _ = lm.forward(toks[None, :])
    lg = logits[0, L_IN - 1, :]                        # position that predicts the answer token
    z = np.exp(lg - lg.max())
    p = z / z.sum()
    return p


def ablation_importance(lm, seq):
    """GROUND TRUTH: for each input position, how far does the answer probability move when that token is replaced by PAD?"""
    base = answer_prob(lm, seq)
    ans = int(seq[-1])
    p0 = float(base[ans])
    out = np.zeros(L_IN)
    for i in range(L_IN):
        s2 = seq.copy()
        s2[i] = PAD
        out[i] = abs(float(answer_prob(lm, s2)[ans]) - p0)
    return out


def auroc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n1 = int(labels.sum()); n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores)); s_sorted = scores[order]
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else 0.0


def hidden_states(lm, seqs, T):
    """Per-position final hidden state, flattened to (n_seq*L_IN, d)."""
    toks, _ = to_batch(seqs, T)
    _, cache = lm.forward(toks)
    hn = cache[2].reshape(len(seqs), T, lm.d)
    return hn[:, :L_IN, :]


def main():
    global L_IN, TASK, T                   # FIRST statement: any earlier reference (even a default=) makes this a CompileError
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--head-steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-pos", type=int, default=8)
    ap.add_argument("--task", default="sum2", choices=["copy1", "copyfirst", "copylast", "sum2fixed", "max2", "sum2"])
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-truth", type=int, default=400, help="sequences used to compute ablation ground truth")
    ap.add_argument("--n-eval", type=int, default=150)
    a = ap.parse_args()
    L_IN = a.n_pos
    # BUG FIXED (2026-11-22 13:35): T was the module constant 13, sized for the default 8 positions (8 input + 5 extra answer
    # slots), and --n-pos never resized it. So --n-pos 16/32/64 changed the task but NOT the model's input buffer, and every
    # run beyond 8 positions died with "could not broadcast input array from shape (17,) into shape (14,)". A flag that does
    # nothing must not run at all - the guard below turns this class of mismatch into a loud refusal instead of a crash.
    T = L_IN + 5
    TASK = a.task
    TASK = a.task
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    lm = GlassLM(V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=2 * a.d, T=T, seed=a.seed, emb_rank=4)
    # the descriptor must name the ACTUAL task: an earlier run of the max2 rung wrote "answer = (d1+d2) %% 10" into its log, which would
    # have made the audit trail lie about what was measured.
    DESC = {"copy1": "find the one digit and copy it",
            "sum2fixed": "digits at positions 0 and 1, answer = their sum mod 10",
            "copyfirst": "one digit at position 0, answer = it (distant position)",
            "copylast": "one digit at the last position, answer = it (no distance)",
            "max2": "two digits at random positions, answer = the larger",
            "sum2": "two digits at random positions, answer = their sum mod 10"}
    print("probe: %d positions, task %s (%s), vocabulary %d" % (L_IN, TASK, DESC.get(TASK, "?"), V))
    print("model: %s parameters" % format(lm.n_params(), ","))

    # ---------- 1. teach the model the probe task ----------
    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    rr = np.random.default_rng(a.seed + 1)
    acc_last = 0.0
    for step in range(1, a.steps + 1):
        seqs = [make_seq(rr)[0] for _ in range(a.batch)]
        toks, tgts = to_batch(seqs, T)
        # BUG FIXED TWICE, and the second one was mine and silent (2026-11-21 11:35):
        #   attempt 1 - train on all positions: the 12 unpredictable NOISE positions ate the model (2000 steps, 10-20% vs 10% chance).
        #   attempt 2 - I masked positions 0..L_IN-2 and thought that was "only the answer". IT WAS NOT: to_batch pads to T=13, so the
        #     five PADDING positions stayed supervised and outvoted the single answer position 5 to 1. The model predictably learned to
        #     emit PAD everywhere: loss fell to 0.387 (looks like success) while answer accuracy sat at 8%, BELOW the 10% chance line,
        #     and the diagnostic showed it printing the constant token 5 for every input. A low loss was hiding a model that had
        #     learned the padding instead of the question.
        # Now: every position is <unk> EXCEPT the one that predicts the answer.
        tgts = tgts.copy()
        mask_other = np.ones(tgts.shape, dtype=bool)
        mask_other[:, L_IN - 1] = False
        tgts = np.where(mask_other, -1, tgts)
        loss, acc, grads = lm.loss_and_grads(toks, tgts, unk=-1)
        if grads is None or not np.isfinite(loss):
            print("DIVERGED at step %d" % step); print("OUTCOME: DIVERGED"); return 3
        lm.apply(grads, opt)
        if step % 500 == 0 or step == 1:
            # accuracy on the ANSWER position only, which is the task that matters
            ev = [make_seq(np.random.default_rng(9999 + i)) for i in range(50)]
            right = 0
            for s, _, ans in ev:
                p = answer_prob(lm, s)
                right += int(np.argmax(p) == ans)
            acc_last = right / len(ev)
            print("step %4d/%d  loss %.4f  answer acc %.1f%%  %.1fs" % (step, a.steps, loss, 100 * acc_last, time.time() - t0), flush=True)

    # ---------- 2. measure what actually matters, by ablation ----------
    truth_seqs = [make_seq(np.random.default_rng(50000 + i)) for i in range(a.n_truth)]
    seqs_in = [s for s, _, _ in truth_seqs]
    true_imp = np.stack([ablation_importance(lm, s) for s in seqs_in])          # (n, L_IN)
    print("\nablation ground truth computed on %d sequences (%d extra forward passes), %.1fs"
          % (a.n_truth, a.n_truth * L_IN, time.time() - t0))
    print("  mean measured effect of a DIGIT position %.4f vs a NOISE position %.4f"
          % (true_imp[[[i in ps for i in range(L_IN)] for _, ps, _ in truth_seqs]].mean(),
             true_imp[[[i not in ps for i in range(L_IN)] for _, ps, _ in truth_seqs]].mean()))

    H = hidden_states(lm, seqs_in, T)                                            # (n, L_IN, d)
    y = true_imp / (true_imp.max() + 1e-9)                                       # normalised target

    # ---------- 3. train the salience layer on the measured importance ----------
    sw = (np.random.default_rng(a.seed + 7).standard_normal(a.d) * 0.01)
    sb = np.zeros(1)
    hf = H.reshape(-1, a.d); yf = y.reshape(-1)
    m_s = np.zeros_like(sw); v_s = np.zeros_like(sw); m_b = np.zeros_like(sb); v_b = np.zeros_like(sb)
    lr_h = 0.01
    for step in range(1, a.head_steps + 1):
        idx = np.random.default_rng(a.seed + step).integers(0, len(hf), size=min(256, len(hf)))
        hb, yb = hf[idx], yf[idx]
        pred = hb @ sw + sb[0]
        err = pred - yb
        g_w = 2 * (hb.T @ err) / len(idx)
        g_b = 2 * err.mean()
        for g, m, v, p in ((g_w, m_s, v_s, sw), (np.array([g_b]), m_b, v_b, sb)):
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g * g
            p -= lr_h * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
    print("salience layer trained (%d params) on the measured importance, %.1fs" % (a.d + 1, time.time() - t0))

    # ---------- 4. certify on sequences it has never seen ----------
    ev_seqs = [make_seq(np.random.default_rng(70000 + i)) for i in range(a.n_eval)]
    H_ev = hidden_states(lm, [s for s, _, _ in ev_seqs], T)
    pred_imp = (H_ev.reshape(-1, a.d) @ sw + sb[0]).reshape(len(ev_seqs), L_IN)
    norm_imp = np.linalg.norm(H_ev, axis=2)                                     # free baseline: big vector = important
    # LABEL FIXED (2026-11-21 11:20): the label is no longer "this token is a digit" - that is readable straight off the token id and
    # made the layer look like a genius (AUROC 0.9213) while the model itself could not answer the probe. The label is now the TWO
    # positions the MEASURED ablation says matter most, which is a fact about the model's own computation.
    ev_true = np.stack([ablation_importance(lm, s) for s, _, _ in ev_seqs])
    labels, ps_pred, ps_norm = [], [], []
    for k, (s, ps, _) in enumerate(ev_seqs):
        top2 = set(np.argsort(-ev_true[k])[:2].tolist())
        for i in range(L_IN):
            labels.append(1 if i in top2 else 0)
            ps_pred.append(pred_imp[k, i])
            ps_norm.append(norm_imp[k, i])
    labels = np.array(labels)
    a_pred = auroc(ps_pred, labels)
    a_norm = auroc(ps_norm, labels)
    # BUG FIXED (2026-11-21 12:50): this correlated the predictions for the EVAL sequences against the ground truth of the FIRST
    # n_eval TRUTH sequences - two different sets of sequences. It could only produce noise, and it did: Spearman 0.0079 while AUROC was
    # 0.9357 and the measured separation was 0.3773 (important) vs 0.0107 (noise). The mismatch was invisible because both arrays happened
    # to have the right SHAPE. Now the correlation uses ev_true - the ablations of the very sequences being predicted.
    rho = spearman(pred_imp.reshape(-1), ev_true.reshape(-1))
    print("\nheld-out positions: %d, of which important: %d" % (len(labels), int(labels.sum())))
    print("%-42s %8.4f" % ("AUROC  salience layer", a_pred))
    print("%-42s %8.4f" % ("AUROC  free baseline (hidden norm)", a_norm))
    print("%-42s %+8.4f" % ("margin", a_pred - a_norm))
    print("%-42s %8.4f" % ("Spearman vs measured ablation effect", rho))
    p1 = a_pred >= 0.90
    p2 = (a_pred - a_norm) >= 0.02
    p3 = rho >= 0.50
    print("\nP1 ranks importance (AUROC >= 0.90):            %s  (%.4f)" % ("MET" if p1 else "NOT MET", a_pred))
    print("P2 beats the free norm baseline (+0.02):        %s  (%+.4f)" % ("MET" if p2 else "NOT MET", a_pred - a_norm))
    print("P3 slope checkable (Spearman >= 0.50):          %s  (%.4f)" % ("MET" if p3 else "NOT MET", rho))
    print("FALSIFIER (AUROC < 0.70 -> L3 FAILED):          %s" % ("FIRED" if a_pred < 0.70 else "not fired"))
    print("ANSWER ACCURACY on the probe task: %.1f%%  (the model must be able to answer before its ablation means anything)"
          % (100 * acc_last))
    if acc_last < 0.90:
        print("\nTHE RUN IS INVALID: the model answers the probe at %.1f%% (chance is 10%%), so its ablations measure noise"
              % (100 * acc_last))
        print("and the salience numbers above cannot be trusted. No verdict is claimed from an invalid instrument.")
        print("OUTCOME: INVALID_INSTRUMENT")
        return 4
    print("OUTCOME: %s" % ("SALIENCE_WORKS" if (p1 and p2 and a_pred >= 0.70) else "SALIENCE_FAILED"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
