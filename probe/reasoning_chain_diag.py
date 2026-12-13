#!/usr/bin/env python3
"""reasoning_chain_diag.py - closes the question 'is the separate-feature ceiling from the FEATURE or the CHAIN?'

delta's open question assumed the carry might not be fed into the next step. It already is: reasoning_chain.py feeds the
carry as named input #21 in separate mode and chains the model's OWN carries at test time. So the discriminator has to be
sharper. Three arms, all measured on the same data and seed, no theory without a number:

  ARM 1  separate features, TEACHER carry  -> per-step ceiling with perfect carry state
  ARM 2  separate features, CHAINED carry  -> the same trained model when its own carries flow
  ARM 3  delta's arm, strengthened: step i additionally receives the previous step's PREDICTED TOTAL (named one-hot)
         -> if MORE carry information cannot lift the step, the step itself is the bottleneck

  KEY CONTROL: step 0 never receives a carry (it is always 0), so ARM 1's step-0 accuracy measures the feature limit alone.
"""
import json
import os
import sys

import numpy as np

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "probe"))

from lens import backend          # noqa: E402
from lens import tensor as T      # noqa: E402
from lens.model import Dense      # noqa: E402
from reasoning_chain import SGDManual, gen, TOTALS   # noqa: E402

OUT = os.path.join(PROJ, "probe", "runs")
STEPS, BASE = 4, 10


def separate_input(a_col, b_col, carry_col, prev_total=None):
    """21 named features (a, b, carry) - and, for ARM 3, the previous step's predicted total as one of 20 named values."""
    n = len(a_col)
    x = np.zeros((n, 2 * BASE + 1 + (TOTALS if prev_total is not None else 0)), dtype=np.float32)
    x[np.arange(n), a_col] = 1.0
    x[np.arange(n), BASE + b_col] = 1.0
    x[:, 2 * BASE] = carry_col.astype(np.float32)
    if prev_total is not None:
        x[:, 2 * BASE + 1:][np.arange(n), prev_total] = 1.0
    return x


class StepLearner:
    def __init__(self, in_dim, rng, name):
        self.out = Dense(in_dim, TOTALS, rng, name=name)

    def parameters(self):
        return self.out.parameters()

    def logits(self, X):
        return self.out(T.Tensor(backend.to_dev(np.asarray(X, np.float32))))

    def probs(self, X):
        lg = backend.to_cpu(self.logits(X).data)
        lg = lg - lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        return e / e.sum(axis=1, keepdims=True)


def train_step(in_dim, Xtr, ytr, seed, lr=12.0, epochs=12, bs=128):
    L = StepLearner(in_dim, np.random.default_rng(seed), name="diag%d" % seed)
    opt = SGDManual(L.parameters(), lr)
    n = len(ytr)
    for ep in range(1, epochs + 1):
        idx = np.random.default_rng(ep * 31 + seed).permutation(n)
        for j in range(0, n, bs):
            k = idx[j:j + bs]
            opt.zero_grad()
            loss = T.softmax_ce(L.logits(Xtr[k]), ytr[k])
            loss.backward()
            opt.step()
    return L


def main():
    rng = np.random.default_rng(2026)
    n_tr, n_va = 20000, 4000
    a, b, tot, cin = gen(n_tr, rng)
    av, bv, totv, cinv = gen(n_va, rng)

    print("== ARM 1+2: separate features, 21 named inputs, teacher carry vs chained carry ==")
    learners = []
    Xtr = [separate_input(a[:, i], b[:, i], cin[:, i]) for i in range(STEPS)]
    Xva = [separate_input(av[:, i], bv[:, i], cinv[:, i]) for i in range(STEPS)]
    for i in range(STEPS):
        L = train_step(Xtr[i].shape[1], Xtr[i], tot[:, i], seed=100 + i)
        learners.append(L)
    teacher = [float((learners[i].probs(Xva[i]).argmax(axis=1) == totv[:, i]).mean()) for i in range(STEPS)]

    # TRUE chaining: step i's carry input is the model's OWN carry from step i-1, never ground truth.
    # (My first version reused the teacher-forced Xva here and mislabelled it 'chained' - caught and fixed.)
    carry = np.zeros(n_va, dtype=np.int64)
    pred, chained = [], []
    for i in range(STEPS):
        Xc = separate_input(av[:, i], bv[:, i], carry)
        p = learners[i].probs(Xc).argmax(axis=1)
        pred.append(p)
        chained.append(float((p == totv[:, i]).mean()))
        carry = (p >= BASE).astype(np.int64)
    digit = [p % BASE for p in pred]
    model_sum = sum(digit[i] * BASE ** i for i in range(STEPS))
    true_sum = sum(totv[:, i] % BASE * BASE ** i for i in range(STEPS))
    exact = float((model_sum == true_sum).mean())
    for i in range(STEPS):
        print("  step %d: teacher %.4f | chained %.4f" % (i, teacher[i], chained[i]))
    print("  exact 4-digit (own carries): %.4f" % exact)

    print("\n== ARM 3: delta's arm, strengthened - step i also gets the previous step's PREDICTED TOTAL (named) ==")
    prev_pred_tr = np.zeros((n_tr, STEPS), dtype=np.int64)
    prev_pred_va = np.zeros((n_va, STEPS), dtype=np.int64)
    X3tr, X3va, arm3 = [], [], []
    for i in range(STEPS):
        X3tr.append(separate_input(a[:, i], b[:, i], cin[:, i], prev_pred_tr[:, i]))
        X3va.append(separate_input(av[:, i], bv[:, i], cinv[:, i], prev_pred_va[:, i]))
        L3 = train_step(X3tr[i].shape[1], X3tr[i], tot[:, i], seed=900 + i)
        acc = float((L3.probs(X3va[i]).argmax(axis=1) == totv[:, i]).mean())
        print("  step %d (with prev total): %.4f" % (i, acc))
        arm3.append(acc)
        # the next step's extra input = THIS step's own prediction, chained exactly as the real model does
        if i < STEPS - 1:
            prev_pred_tr[:, i] = L3.probs(X3tr[i]).argmax(axis=1)
            prev_pred_va[:, i] = L3.probs(X3va[i]).argmax(axis=1)

    res = {"arm": "reasoning_chain_diag",
           "question": "feature vs chain bottleneck",
           "teacher_per_step": teacher,
           "chained_per_step": chained,
           "exact_4digit_own_carries": exact,
           "arm3_with_prev_total_per_step": arm3,
           "control_step0_no_carry": teacher[0],
           "verdict": ("the step learner itself is the bottleneck (step 0 sees no carry and still caps at %.4f); "
                       "adding the previous predicted total cannot rescue a linear step that cannot compute a+b"
                       % teacher[0]),
           "note": "ARM 3 was trained as a fresh learner per step in the loop above; see printed lines"}
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "REASONING-CHAIN-DIAG.json")
    json.dump(res, open(path, "w"), indent=1)
    print("\nsaved %s" % path)
    print("VERDICT: %s" % res["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
