#!/usr/bin/env python3
"""diag: the trainer says loss 0.384 (about 90% right) and the evaluator says 8%. Find out which is lying."""
import os, sys
import numpy as np
ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
from lens.glass_lm import GlassLM, Momentum
import lens.salience as S

S.L_IN = 8
L_IN = 8
T = S.T
lm = GlassLM(S.V, d=64, layers=3, n_heads=4, d_mlp=128, T=T, seed=0, emb_rank=4)
opt = Momentum(lm.p, lr=0.02, momentum=0.9)
rr = np.random.default_rng(1)
for step in range(1, 401):
    seqs = [S.make_seq(rr)[0] for _ in range(32)]
    toks, tgts = S.to_batch(seqs, T)
    tgts = tgts.copy()
    mo = np.ones(tgts.shape, dtype=bool); mo[:, L_IN-1] = False
    tgts = np.where(mo, -1, tgts)
    loss, acc, grads = lm.loss_and_grads(toks, tgts, unk=-1)
    lm.apply(grads, opt)
    if step % 100 == 0:
        print("step %d loss %.4f" % (step, loss))

# A: accuracy the way the TRAINER sees it (batched, masked)
ev = [S.make_seq(np.random.default_rng(9999+i)) for i in range(50)]
seqs = [s for s, _, _ in ev]
toks, tgts = S.to_batch(seqs, T)
logits, _ = lm.forward(toks)
lg = logits.reshape(-1, S.V)
tg = tgts.reshape(-1)
pos = [k*(T) + (L_IN-1) for k in range(len(seqs))]
predA = lg[pos].argmax(axis=1)
trueA = tg[pos]
print("A batched-masked accuracy: %.1f%%" % (100*(predA == trueA).mean()))

# B: accuracy the way the EVALUATOR sees it (one sequence at a time)
right = 0
for s, _, ans in ev:
    p = S.answer_prob(lm, s)
    right += int(np.argmax(p) == ans)
print("B per-sequence accuracy:   %.1f%%" % (100*right/len(ev)))

# C: what does the single-sequence forward say at that position, versus the batched one?
bad = 0
for k, (s, _, ans) in enumerate(ev[:10]):
    p = S.answer_prob(lm, s)
    predB = int(np.argmax(p))
    predA_k = int(predA[k])
    print("  seq %d true %d | single %d | batched %d %s" % (k, ans, predB, predA_k, "DIFFER" if predA_k != int(lg[pos[k]].argmax()) else ""))
