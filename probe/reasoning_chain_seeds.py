#!/usr/bin/env python3
"""reasoning_chain_seeds.py - is the readable reasoning chain robust, or was seed 2026 a lucky draw?

WHY. probe/reasoning_chain.py reports one run: the 'pair' arm got exact 4-digit accuracy 1.0000 with
gradcheck 0.00e+00 (runs/REASONING-CHAIN-pair.json, lr 40, epochs 20). One seed is not a result. This
script re-runs THE SAME ARM for seeds 1, 2 and 3 and reports the exact 4-digit accuracy per seed plus
its mean and standard deviation.

WHAT VARIES WITH THE SEED, AND WHAT DOES NOT
  varies : the 20000 training sums, the 4000 held-out sums, the four Dense initialisations, and the
           per-epoch sample order.
  fixed  : the architecture (four named step learners, pair feature + carry = 101 inputs, 20 totals),
           lr 40.0, 20 epochs, batch 128, and the metric definition.
So the spread across seeds measures training/data robustness of the arm, not a change of arm.

TWO PLACES WHERE THIS IS MORE HONEST THAN THE ORIGINAL SCRIPT, BOTH MEASURED AND PRINTED
  1. TRUE TEST-TIME CHAINING. reasoning_chain.py builds its held-out step inputs with the GROUND-TRUTH
     carry_in for every step (cinv), then only combines the outputs. Its printed line "own carries, no
     ground truth fed in" therefore overstates what it did. Here the carry entering step i is the
     model's OWN predicted carry from step i-1, starting from 0. The teacher-forced variant is also
     computed, so the number can be compared with the recorded pair json without ambiguity.
  2. THE 5th DIGIT. A 4-digit + 4-digit sum can overflow into a 5th digit. The original compares only
     digits 0..3 on both sides; that is kept as the headline metric (same definition as the recorded
     run) and the full-sum accuracy including the overflow digit is reported beside it.

METRIC. exact 4-digit accuracy = fraction of held-out sums whose model digits 0..3 equal the true
digits 0..3. Mean and std are over the three seeds (std is the population std, ddof=0, stated again
in the json).

From scratch: model, autograd, optimizer and loss all come from this project's lens.* only; the array
arithmetic is NumPy, which the owner's from-scratch rule allows for the compute backend.
"""
import json
import os
import sys
import time

import numpy as np

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

from lens import backend          # noqa: E402
from lens import tensor as T      # noqa: E402
from lens.model import Dense      # noqa: E402

OUT = os.path.join(PROJ, "probe", "runs")
STEPS = 4
BASE = 10
TOTALS = 2 * BASE            # 0..19, as in reasoning_chain.py (this also fixes that file's 0..18 bug)
SEEDS = [1, 2, 3]
IN = BASE * BASE + 1         # pair feature (100) + carry (1); this is the 'pair' arm


def gen(n, rng):
    """Same generator as reasoning_chain.py: digits low-to-high, carry propagated by the school rule."""
    a = rng.integers(0, BASE, size=(n, STEPS))
    b = rng.integers(0, BASE, size=(n, STEPS))
    total = np.zeros((n, STEPS), dtype=np.int64)
    carry_in = np.zeros((n, STEPS), dtype=np.int64)
    carry = np.zeros(n, dtype=np.int64)
    for i in range(STEPS):
        total[:, i] = a[:, i] + b[:, i] + carry
        carry_in[:, i] = carry
        carry = (total[:, i] >= BASE).astype(np.int64)
    return a, b, total, carry_in, carry      # final carry returned so callers can check the overflow digit


def step_input(a_col, b_col, carry_col):
    """The pair arm: 'a is 3 and b is 7' is one named feature; the carry is one more. 101 named inputs."""
    n = len(a_col)
    x = np.zeros((n, IN), dtype=np.float32)
    x[np.arange(n), a_col * BASE + b_col] = 1.0
    x[:, BASE * BASE] = carry_col.astype(np.float32)
    return x


class StepLearner:
    def __init__(self, i, rng):
        self.i = i
        self.out = Dense(IN, TOTALS, rng, name="step%d" % i)

    def parameters(self):
        return self.out.parameters()

    def logits(self, X):
        return self.out(T.Tensor(backend.to_dev(np.asarray(X, np.float32))))

    def probs(self, X):
        lg = backend.to_cpu(self.logits(X).data)
        lg = lg - lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        return e / e.sum(axis=1, keepdims=True)


class SGDManual:
    def __init__(self, params, lr):
        self.params = [p for p in params if getattr(p, "requires_grad", False)]
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        for p in self.params:
            if p.grad is not None:
                p.data = p.data - self.lr * p.grad


def gradcheck(learner, X, y, eps=1e-6):
    """Same numeric check as reasoning_chain.py: 40 parameters of W, central differences, float64."""
    T.set_dtype("float64")
    try:
        l64 = StepLearner(learner.i, np.random.default_rng(7))
        loss = T.softmax_ce(l64.logits(X), y)
        loss.backward()
        p = l64.out.W
        ana = np.asarray(backend.to_cpu(p.grad), np.float64).copy()
        base = np.asarray(backend.to_cpu(p.data), np.float64).copy()
        idxs = list(np.ndindex(base.shape))[:40]
        num = np.zeros_like(ana)
        for idx in idxs:
            o = base[idx]
            p.data[idx] = o + eps
            lp = float(backend.to_cpu(T.softmax_ce(l64.logits(X), y).data))
            p.data[idx] = o - eps
            lm = float(backend.to_cpu(T.softmax_ce(l64.logits(X), y).data))
            p.data[idx] = o
            num[idx] = (lp - lm) / (2 * eps)
        mask = np.zeros_like(base, bool)
        for idx in idxs:
            mask[idx] = True
        scale = max(float(np.abs(num[mask]).max()), 1e-12)
        return float(np.abs(ana[mask] - num[mask]).max()) / scale
    finally:
        T.set_dtype("float32")


def build_and_train(seed, n_tr, epochs, lr, bs):
    """One complete seed: fresh data, fresh init, fresh epoch order. Returns (learners, Xtr, data...)."""
    a, b, tot, cin, cout = gen(n_tr, np.random.default_rng(1000 + seed))
    learners = [StepLearner(i, np.random.default_rng([seed, 100 + i])) for i in range(STEPS)]
    Xtr = [step_input(a[:, i], b[:, i], cin[:, i]) for i in range(STEPS)]
    for i, L in enumerate(learners):
        opt = SGDManual(L.parameters(), lr)
        for ep in range(1, epochs + 1):
            idx = np.random.default_rng([seed, ep, i]).permutation(n_tr)
            for j in range(0, n_tr, bs):
                k = idx[j:j + bs]
                opt.zero_grad()
                loss = T.softmax_ce(L.logits(Xtr[i][k]), tot[k, i])
                loss.backward()
                opt.step()
    return learners, (a, b, tot, cin, cout)


def chain(learners, A, B, Ctrue, use_own_carries):
    """Run the four steps. own carries: step i sees the model's carry from step i-1. teacher: Ctrue."""
    n = len(A)
    carry = np.zeros(n, dtype=np.int64)
    digits = np.zeros((n, STEPS), np.int64)
    totals = np.zeros((n, STEPS), np.int64)
    for i in range(STEPS):
        cin_i = carry if use_own_carries else Ctrue[:, i]
        k = learners[i].probs(step_input(A[:, i], B[:, i], cin_i)).argmax(axis=1)
        totals[:, i] = k
        digits[:, i] = k % BASE
        carry = (k >= BASE).astype(np.int64)
    return digits, totals, carry


def run_seed(seed, n_tr, n_va, epochs, lr, bs):
    t0 = time.time()
    learners, (a, b, tot, cin, cout) = build_and_train(seed, n_tr, epochs, lr, bs)

    # data generator sanity, independent of the model: the digits must reproduce a[i]+b[i]
    direct = sum(a[:, i] * 10 ** i for i in range(STEPS)) + sum(b[:, i] * 10 ** i for i in range(STEPS))
    via_total = sum(tot[:, i] % BASE * 10 ** i for i in range(STEPS)) + cout * 10 ** STEPS
    gen_ok = bool(np.array_equal(direct, via_total))

    gerr = gradcheck(learners[0], step_input(a[:64, 0], b[:64, 0], cin[:64, 0]), tot[:64, 0])

    av, bv, totv, cinv, coutv = gen(n_va, np.random.default_rng(2000 + seed))
    true_digits = (totv % BASE)
    true_sum_trunc = sum(true_digits[:, i] * 10 ** i for i in range(STEPS))
    true_sum_full = true_sum_trunc + coutv * 10 ** STEPS

    step_acc = [float((learners[i].probs(step_input(av[:, i], bv[:, i], cinv[:, i])).argmax(axis=1)
                       == totv[:, i]).mean()) for i in range(STEPS)]

    d_own, t_own, c_own = chain(learners, av, bv, cinv, True)
    d_tea, t_tea, c_tea = chain(learners, av, bv, cinv, False)
    own_trunc = float((sum(d_own[:, i] * 10 ** i for i in range(STEPS)) == true_sum_trunc).mean())
    own_full = float(((sum(d_own[:, i] * 10 ** i for i in range(STEPS)) + c_own * 10 ** STEPS)
                      == true_sum_full).mean())
    tea_trunc = float((sum(d_tea[:, i] * 10 ** i for i in range(STEPS)) == true_sum_trunc).mean())
    per_digit_own = float(np.mean([d_own[:, i] == true_digits[:, i] for i in range(STEPS)]))

    nan_free = all(bool(np.isfinite(np.asarray(backend.to_cpu(p.data))).all())
                   for L in learners for p in L.parameters())

    return {
        "seed": seed,
        "gradcheck_err": gerr, "gradcheck_pass": gerr < 1e-4,
        "gen_sanity": gen_ok, "params_finite": nan_free,
        "per_step_total_accuracy": step_acc,
        "exact_4digit_own_carries": own_trunc,      # headline: recorded metric, honest carries
        "exact_4digit_teacher_carries": tea_trunc,  # comparable with the recorded pair json
        "exact_full_sum_own_carries": own_full,     # includes the 5th overflow digit
        "per_digit_accuracy_own_carries": per_digit_own,
        "train_sums": n_tr, "heldout_sums": n_va, "lr": lr, "epochs": epochs, "batch": bs,
        "seconds": round(time.time() - t0, 1),
        "src": "sums generated in-process from seed %d; nothing downloaded" % seed,
    }


def main():
    n_tr = int(os.environ.get("CHAIN_TRAIN", "20000"))
    n_va = int(os.environ.get("CHAIN_HELDOUT", "4000"))
    lr = float(os.environ.get("CHAIN_LR", "40"))       # recorded pair arm: lr 40, epochs 20
    epochs = int(os.environ.get("CHAIN_EPOCHS", "20"))
    bs = 128

    print("== 3-seed robustness, 'pair' arm (lr %s, epochs %d, %d train / %d held-out sums) =="
          % (lr, epochs, n_tr, n_va))
    rows = []
    for seed in SEEDS:
        row = run_seed(seed, n_tr, n_va, epochs, lr, bs)
        rows.append(row)
        print("\n-- seed %d (%.1fs) --" % (seed, row["seconds"]))
        print("  gradcheck: max err %.2e of gradient scale (tol 1e-4) -> %s"
              % (row["gradcheck_err"], "PASS" if row["gradcheck_pass"] else "FAIL"))
        print("  data generator reproduces a+b: %s   parameters finite: %s"
              % (row["gen_sanity"], row["params_finite"]))
        print("  per-step named-total accuracy: %s"
              % " / ".join("%.4f" % v for v in row["per_step_total_accuracy"]))
        print("  exact 4-digit sums, OWN carries chained:     %.4f" % row["exact_4digit_own_carries"])
        print("  exact 4-digit sums, teacher-forced carries:  %.4f" % row["exact_4digit_teacher_carries"])
        print("  exact full sum incl. 5th digit, own carries: %.4f" % row["exact_full_sum_own_carries"])
        print("  per-digit accuracy, own carries:             %.4f"
              % row["per_digit_accuracy_own_carries"])
        if not (row["gradcheck_pass"] and row["gen_sanity"] and row["params_finite"]):
            print("  REFUSING to score this seed: a check above failed")
            return 1

    vals = np.array([r["exact_4digit_own_carries"] for r in rows], np.float64)
    mean, std = float(vals.mean()), float(vals.std(ddof=0))
    print("\n== verdict (metric: exact 4-digit sums, model's own carries) ==")
    print("  per seed: %s" % ", ".join("seed %d %.4f" % (r["seed"], r["exact_4digit_own_carries"]) for r in rows))
    print("  mean %.4f   std %.4f (population, ddof=0)" % (mean, std))
    print("  teacher-forced per seed (comparable to the recorded pair run): %s"
          % ", ".join("%.4f" % r["exact_4digit_teacher_carries"] for r in rows))
    print("  range %.4f..%.4f" % (float(vals.min()), float(vals.max())))

    res = {"arm": "reasoning_chain", "design": "four named step learners, no hidden layer",
           "input_mode": "pair", "seeds": SEEDS, "lr": lr, "epochs": epochs, "batch": bs,
           "train_sums": n_tr, "heldout_sums": n_va,
           "metric": "exact 4-digit accuracy, model's own carries chained",
           "exact_4digit_per_seed": {str(r["seed"]): r["exact_4digit_own_carries"] for r in rows},
           "mean": mean, "std": std, "std_ddof": 0,
           "runs": rows,
           "numbers": {"src": "generated in-process per seed; nothing downloaded"}}
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "REASONING-CHAIN-SEEDS-ep%d.json" % epochs)
    json.dump(res, open(path, "w"), indent=1)
    print("\nsaved %s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
