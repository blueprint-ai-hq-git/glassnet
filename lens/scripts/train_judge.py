"""Train and gate the DATA JUDGE (task A4 on the board, never built until now).

Setup: real windows are GOOD; corrupted copies of them are BAD. Corruptions are the five kinds a real corpus actually
contains (symbol soup, shuffled word order, one-token loops, repeated boilerplate chunks, unknown floods).

GATES, written before the run:
  G1 detection  AUC >= 0.90 on held-out CONVERSATIONS (never trained on)
  G2 false alarm false-positive rate on clean held-out text <= 5%
  G3 per-kind    every corruption kind detected at >= 80% rate, so no single kind carries the score
If G1 passes but G3 fails, the judge is a symbol detector wearing a data-quality costume.
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "lens", "scripts"))
CORPUS = os.environ.get("CHAT_DATA_DIR", os.path.join(HERE, "data", "chat", "prepared_mix_ctrl_honest"))
os.environ["CHAT_DATA_DIR"] = CORPUS

import lens.tensor as T
from lens import judge as J
import chat_data as cd

W = 32
VOC = os.path.join(CORPUS, "vocab_v12000.json")
itos = J.load_vocab(VOC)
stoi = {t: i for i, t in enumerate(itos) if t is not None}
unk_id = stoi.get("<unk>", 0)
symbol_ids = np.asarray([stoi[t] for t in J.SYMBOLS if t in stoi], dtype=np.int64)

d = cd.build()
split = np.asarray(np.load(os.path.join(CORPUS, "split_matched_v1.npy")))
n_conv = len(d["bounds"]) - 1 if hasattr(d["bounds"], "__len__") else len(split)
if len(split) != (len(d["bounds"]) - 1):
    raise SystemExit("split length %d does not match conversations %d - refusing to train on the wrong corpus"
                     % (len(split), len(d["bounds"]) - 1))

Xtr, _ = cd.make_windows(d["ids"], d["bounds"], split, W, which=0, max_windows=6000, seed=101, return_index=False)
Xva, _ = cd.make_windows(d["ids"], d["bounds"], split, W, which=1, max_windows=2000, seed=202, return_index=False)
Xtr = np.asarray(Xtr, dtype=np.int64)
Xva = np.asarray(Xva, dtype=np.int64)
print("windows: %d train / %d held-out conversations" % (len(Xtr), len(Xva)))

rng = np.random.default_rng(7)
def build(X, n):
    clean = X[:n]
    bad = np.zeros_like(clean); kinds = np.zeros(len(clean), dtype=np.int64)
    for i in range(len(clean)):
        bad[i], kinds[i] = J.corrupt(clean[i], rng, len(itos), unk_id, symbol_ids)
    ids = np.concatenate([clean, bad], axis=0)
    y = np.concatenate([np.ones(len(clean)), np.zeros(len(bad))]).astype(np.int64)   # 1 = good, 0 = bad
    return ids, y, kinds

IdsTr, yTr, _ = build(Xtr, len(Xtr))
IdsVa, yVa, kindsVa = build(Xva, len(Xva))
# bigram table from CLEAN TRAIN windows only: no held-out information leaks into the features
big = J.bigram_table(Xtr, len(itos))
print("bigram table: %d distinct adjacent pairs from %d clean train windows" % (len(big[0]), len(Xtr)))
Ftr = J.features(IdsTr, itos, unk_id, big=big)
Fva = J.features(IdsVa, itos, unk_id, big=big)
mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
Ftr = (Ftr - mu) / sd
Fva = (Fva - mu) / sd
print("features: %d  (balanced classes: %d good / %d bad)" % (Ftr.shape[1], int(yTr.sum()), int((1 - yTr).sum())))

def acc_of(pred, y):
    return float((pred == y).mean())

def auc(score, y):
    """Rank-based AUC: probability a good window outscores a bad one. Ties count half."""
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    pos, neg = y == 1, y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

from lens.model import Dense
rng2 = np.random.default_rng(11)
l1 = Dense(Ftr.shape[1], 24, rng=rng2, name="judge1")
l2 = Dense(24, 2, rng=rng2, name="judge2")
params = l1.parameters() + l2.parameters()


class SGD:
    """Plain SGD with a manual learning rate - the same rule the rest of the project uses."""

    def __init__(self, ps, lr):
        self.ps, self.lr = list(ps), float(lr)

    def zero_grad(self):
        for p in self.ps:
            p.grad = None

    def step(self):
        for p in self.ps:
            if p.grad is None:
                raise RuntimeError("parameter %r has no gradient" % p.name)
            p.data = p.data - self.lr * p.grad


opt = SGD(params, lr=0.15)

best = {"auc": -1, "epoch": -1}
for ep in range(1, 121):
    idx = rng.permutation(len(Ftr))
    tot = 0.0
    for i in range(0, len(idx), 256):
        b = idx[i:i + 256]
        x = T.Tensor(Ftr[b], requires_grad=False)
        out = l2(T.relu(l1(x)))
        loss = T.softmax_ce(out, yTr[b])
        opt.zero_grad(); loss.backward(); opt.step()
        tot += float(np.asarray(T.backend.to_cpu(loss.data)))
    if ep % 10 == 0:
        lg = np.asarray(T.backend.to_cpu(l2(T.relu(l1(T.Tensor(Fva, requires_grad=False)))).data), dtype=np.float64)
        prob_good = np.exp(lg[:, 1] - lg.max(1)) / np.exp(lg - lg.max(1)[:, None]).sum(1)
        pred = lg.argmax(1)
        a = auc(prob_good, yVa)
        fp = float((pred[yVa == 1] == 0).mean())
        good_recall = float((pred[yVa == 0] == 0).mean())
        print("epoch %3d  loss %.4f  val acc %.4f  AUC %.4f  false-alarm %.4f  bad caught %.4f"
              % (ep, tot / max(len(idx) / 256, 1), acc_of(pred, yVa), a, fp, good_recall), flush=True)
        if a > best["auc"]:
            best = {"auc": a, "epoch": ep, "fp": fp, "catch": good_recall, "pred": pred, "prob": prob_good}

# ------------------------------------------------------------------ operating point
# First judge run: AUC 0.98 and every corruption kind above 99%, but 29.4% of CLEAN held-out windows were flagged. The
# ranking was fine and the 0.5 threshold was wrong. So: pick the threshold on one split to hit a 5% false-alarm budget,
# then report detection on a DIFFERENT split. Stratified by class - an earlier version of this code took "the first half"
# of a validation array that is all-clean-then-all-bad, which made the calibration split 100% clean and the test split
# 100% corrupt (AUC came back nan). Caught by the nan, fixed here.
lg = np.asarray(T.backend.to_cpu(l2(T.relu(l1(T.Tensor(Fva, requires_grad=False)))).data), dtype=np.float64)
p_good = np.exp(lg[:, 1] - lg.max(1)) / np.exp(lg - lg.max(1)[:, None]).sum(1)

idx_good = np.flatnonzero(yVa == 1)
idx_bad = np.flatnonzero(yVa == 0)
cal_idx = np.concatenate([idx_good[: len(idx_good) // 2], idx_bad[: len(idx_bad) // 2]])
test_idx = np.concatenate([idx_good[len(idx_good) // 2:], idx_bad[len(idx_bad) // 2:]])
bad_test_kinds = kindsVa[len(idx_bad) // 2:]
assert len(bad_test_kinds) == int((yVa[test_idx] == 0).sum()), "kind list out of step with bad test rows"

clean_cal = p_good[cal_idx][yVa[cal_idx] == 1]
thr = float(np.quantile(clean_cal, 0.05))
print("\ncalibrated threshold %.6f (5th percentile of %d clean calibration windows)" % (thr, len(clean_cal)))

def report(sel, name):
    y = yVa[sel]; p = p_good[sel]
    pred = (p >= thr).astype(np.int64)
    fp = float((pred[y == 1] == 0).mean())
    det = float((pred[y == 0] == 0).mean())
    a = auc(p, y)
    print("%-5s n=%d  AUC %.4f  false-alarm %.4f  corrupt caught %.4f" % (name, len(y), a, fp, det))
    return a, fp, det, pred

a_cal, fp_cal, det_cal, _ = report(cal_idx, "calib")
a_tst, fp_tst, det_tst, pred_tst = report(test_idx, "TEST")

kind_ok = True
bad_pred_test = pred_tst[(yVa[test_idx] == 0)]
print("\nper-kind detection on the TEST split:")
for k, name in enumerate(J.KINDS):
    m = bad_test_kinds == k
    if m.sum() == 0:
        continue
    caught = float((bad_pred_test[m] == 0).mean())
    print("  %-14s caught %.1f%%  (%d windows)" % (name, 100 * caught, int(m.sum())))
    if caught < 0.80:
        kind_ok = False

g1 = a_tst >= 0.90
g2 = fp_tst <= 0.05
print("\nG1 detection AUC >= 0.90        : %.4f -> %s" % (a_tst, "PASS" if g1 else "FAIL"))
print("G2 false alarm <= 5%%            : %.4f -> %s" % (fp_tst, "PASS" if g2 else "FAIL"))
print("G3 every kind >= 80%%            : %s -> %s" % ("yes" if kind_ok else "no", "PASS" if kind_ok else "FAIL"))
print("VERDICT:", "JUDGE GATE PASS" if (g1 and g2 and kind_ok) else "JUDGE GATE FAIL")

np.savez(os.path.join(HERE, "lens", "runs", "judge_v1.npz"),
         W1=np.asarray(T.backend.to_cpu(l1.W.data)), b1=np.asarray(T.backend.to_cpu(l1.b.data)),
         W2=np.asarray(T.backend.to_cpu(l2.W.data)), b2=np.asarray(T.backend.to_cpu(l2.b.data)),
         mu=mu, sd=sd, names=np.asarray(J.FEATURE_NAMES), auc=float(a_tst), fp=float(fp_tst), thr=float(thr),
         epoch=best["epoch"])
print("saved lens/runs/judge_v1.npz with threshold %.6f" % thr)
