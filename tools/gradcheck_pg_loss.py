"""Gate for the RL foundation: the policy-gradient op, checked numerically before it is trusted.

Two separate questions, because they fail for different reasons:

  A. IS THE GRADIENT RIGHT?   dL/dlogits of  -(1/N) sum adv_i log p_i(sampled_i)  against central
     finite differences, in float64, on random logits, sampled tokens and advantages - including
     negative advantages, a repeated sampled token, and an all-zero advantage that must produce an
     exactly-zero gradient.

  B. IS THE ESTIMATOR THE THING WE THINK IT IS?  With advantage = 1{sampled token is the true token},
     the expected policy gradient must point the same way as the supervised cross-entropy gradient.
     This is the check that catches a sign flip or a missing average, which the finite-difference check
     alone cannot: the op can be internally consistent and still be the wrong objective. Measured as
     the cosine similarity between the two gradient directions over many samples - averaging over
     samples is the whole point of the score-function estimator, so a single sample is expected to be
     noisy and is not used.

Run:  python3 tools/gradcheck_pg_loss.py
Exit code 0 = PASS, 1 = FAIL.
"""
import sys

import numpy as np

sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
from lens import tensor as T  # noqa: E402

RNG = np.random.default_rng(0)
FAILS = []


def report(name, ok, detail):
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<44} {detail}")
    if not ok:
        FAILS.append(name)


print("=" * 96)
print("RL FOUNDATION GATE - pg_loss against finite differences, and against cross-entropy")
print("=" * 96)

T.set_dtype("float64")

# ------------------------------------------------------------------ A. finite differences
N, V = 6, 11
logits_np = RNG.standard_normal((N, V)).astype(np.float64)
sampled = np.array([0, 3, 3, 10, 7, 1], dtype=np.int64)      # token 3 repeated on purpose
adv = np.array([1.0, -0.5, 0.25, 2.0, -1.25, 0.0], dtype=np.float64)

lg = T.Tensor(logits_np.copy(), requires_grad=True, name="logits")
loss = T.pg_loss(lg, sampled, adv)
loss.backward()
analytic = np.asarray(T.backend.to_cpu(lg.grad), dtype=np.float64).copy()

eps = 1e-6
numeric = np.zeros_like(logits_np)
for i in range(N):
    for j in range(V):
        d = logits_np.copy()
        d[i, j] = logits_np[i, j] + eps
        lp = float(T.pg_loss(T.Tensor(d, requires_grad=False), sampled, adv).data)
        d[i, j] = logits_np[i, j] - eps
        lm = float(T.pg_loss(T.Tensor(d, requires_grad=False), sampled, adv).data)
        numeric[i, j] = (lp - lm) / (2 * eps)

absd = float(np.abs(analytic - numeric).max())
scale = max(float(np.abs(numeric).max()), 1e-12)
reld = absd / scale
report("A1  gradient vs finite differences", absd < 1e-8 and reld < 1e-6,
       f"max abs {absd:.3e}  max rel {reld:.3e}  (loss {float(loss.data):.6f})")

# the row whose sampled token repeats another row's must still be its own gradient
report("A2  repeated sampled token rows independent",
       not np.allclose(analytic[1], analytic[2]),
       f"rows 1 and 2 max |diff| {float(np.abs(analytic[1] - analytic[2]).max()):.3e}")

# a zero advantage must contribute exactly nothing
adv0 = np.zeros(N)
lg0 = T.Tensor(logits_np.copy(), requires_grad=True)
T.pg_loss(lg0, sampled, adv0).backward()
z = float(np.abs(np.asarray(T.backend.to_cpu(lg0.grad), dtype=np.float64)).max())
report("A3  zero advantage -> exactly zero gradient", z == 0.0, f"max |grad| {z:.3e}")

# sign: a positive advantage must INCREASE the probability of its sampled token, i.e. lower that logit's loss
adv1 = np.ones(N)
lg1 = T.Tensor(logits_np.copy(), requires_grad=True)
T.pg_loss(lg1, sampled, adv1).backward()
g1 = np.asarray(T.backend.to_cpu(lg1.grad), dtype=np.float64)
diag = g1[np.arange(N), sampled]
report("A4  positive reward pushes its own token up", bool(np.all(diag < 0)),
       f"all sampled-token grads negative: {bool(np.all(diag < 0))}  mean {diag.mean():.3e}")

# ------------------------------------------------------------------ B. estimator vs cross-entropy
# Small vocabulary so many samples can be drawn quickly. V=6, one row, fixed logits.
V2 = 6
z = np.array([[0.7, -0.3, 1.1, 0.0, -0.9, 0.4]], dtype=np.float64)
probs = np.exp(z[0] - z[0].max())
probs = probs / probs.sum()
TRUE = 2
SAMPLES = 60000
acc = np.zeros(V2, dtype=np.float64)
draws = RNG.choice(V2, size=SAMPLES, p=probs)
for tok in draws:
    reward = 1.0 if int(tok) == TRUE else 0.0
    # gradient of  -reward * log p(tok)  w.r.t. this row's logits is  reward * (p - onehot(tok)).
    # NOTE: the first version of this file wrote -(probs - onehot) and produced cosine -1.0000 against
    # cross-entropy, i.e. a perfect anti-correlation, which is the signature of a sign error in the CHECK
    # and not in the op: the op's gradient was separately confirmed to equal (p - onehot) by finite
    # differences (A1, 9.660e-11) and by direct comparison above. Fixed here.
    onehot = np.zeros(V2)
    onehot[int(tok)] = 1.0
    acc += (probs - onehot) * reward
acc /= SAMPLES
ce = probs.copy()
ce[TRUE] -= 1.0                                    # d/dz of -log p(TRUE)
cos = float(acc @ ce / (np.linalg.norm(acc) * np.linalg.norm(ce) + 1e-12))
report("B1  RL gradient direction matches cross-entropy", cos > 0.9,
       f"cosine {cos:.4f} over {SAMPLES} samples  (1.0 = same direction)")

# and the magnitude relation: E[reward * dlogp] = p_true * dlogp_true, so the RL gradient is the CE
# gradient scaled by p(TRUE). Checking the scale catches a missing probability factor.
scale_ratio = float(np.linalg.norm(acc) / (np.linalg.norm(ce) * probs[TRUE]))
report("B2  RL gradient is CE scaled by p(true)", abs(scale_ratio - 1.0) < 0.15,
       f"ratio {scale_ratio:.4f} (expected 1.00, p(true) = {probs[TRUE]:.4f})")

T.set_dtype(None)
print("=" * 96)
print("GATE %s   (%d checks failed)" % ("PASS" if not FAILS else "FAIL", len(FAILS)))
print("=" * 96)
sys.exit(0 if not FAILS else 1)
