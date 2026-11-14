"""Our own RL trainer. Reward-driven, from scratch, on the project's own engine.

WHY
Supervised next-token training can only say "copy what the data did". It cannot express "and do not repeat yourself,
and do not sound confident when you are wrong". Four supervised patches for repetition (symbol mask, decode guard,
copy penalty, exposure bias) all failed by their final epoch. A reward puts the requirement inside the objective.

Three arms, one change at a time, so a difference can be attributed:
  ce    control: keep training with the ordinary supervised loss. If RL looks better, this arm shows how much of that
        is just "more training".
  rl1   reward = 1 when the sampled token is the right one, nothing else. Maths says this should point the same way as
        the ce arm (the estimator direction check in tools/gradcheck_pg_loss.py measured cosine 1.0000 over 60,000
        samples), so the honest prediction is: within 2 pp of the control, and noisier. If it collapses instead, the
        estimator or the learning rate is wrong and every later arm is worthless.
  rl2   rl1 plus a charge for picking a token that is already sitting in the window.

PREDICTIONS, recorded before the run (docs/history/RL-PREDICTIONS-2026-11-11.md):
  P1  rl1 lands within 2 pp of ce on held-out accuracy.
  P2  rl2 cuts the "token already in the window" rate at generation by at least half against ce.
  P3  rl2 costs no more than 2 pp of accuracy against ce.
  Falsifier for the whole approach: if rl2 cannot move repetition while rl1 matches ce, then reward shaping at this
  model size is not the lever, and I will say so instead of adding a fourth arm.

WHAT IS DELIBERATELY SIMPLE
One decision per row (predict the next token, sample it, score it). This is the smallest real RL problem that still
exercises the whole pipeline - sampling, reward, baseline, advantage, policy gradient, optimiser - and it is the piece
every later reward hangs off. Sequences and multi-step credit assignment come after this is proven.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = "/run/media/yahya/HARD DISK 4/GlassNet"
CORPUS = HERE + "/data/chat/prepared_mix_ctrl_honest"
os.environ["CHAT_DATA_DIR"] = CORPUS
sys.path.insert(0, HERE)
sys.path.insert(0, HERE + "/lens/scripts")
from lens import api as L          # noqa: E402
from lens import tensor as T       # noqa: E402
import chat_data                   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["ce", "rl"], default="rl")
ap.add_argument("--lam-rep", type=float, default=0.0, help="charge for emitting a token already in the window")
ap.add_argument("--w-correct", type=float, default=1.0,
                help="what being right pays. Raised above 1.0 so a side penalty can never outbid correctness: at "
                     "w=1 and lam_rep=1 the repetition term was ~3x the correctness term and the model collected "
                     "the penalty money by giving up accuracy (docs/history/RL-LADDER-1.md)")
ap.add_argument("--lam-conf", type=float, default=0.0, help="charge for wrong-confidence (Brier term)")
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--ce-mix", type=float, default=0.0,
                help="weight of an ordinary supervised term added to the policy-gradient loss. Why: the diagnostic "
                     "on 2026-11-11 showed reward-only training collapses the whole distribution (entropy 4.28 -> "
                     "1.21) while leaving argmax accuracy intact, which is what makes sampled accuracy and "
                     "confidence worthless. A supervised term anchors the distribution to the data and is the "
                     "cheapest anchor that uses only ops we already trust")
ap.add_argument("--ckpt-from", default=HERE + "/lens/runs/chat/matched_d512_s0_best.npz")
ap.add_argument("--out", default="rl1")
ap.add_argument("--device", default="gpu")
ap.add_argument("--eval-every", type=int, default=500)
a = ap.parse_args()

rng = np.random.default_rng(0)
print("=" * 96)
print("RL TRAINER  mode=%s  lam_rep=%.2f  lam_conf=%.2f  lr=%.3f  steps=%d  batch=%d  device=%s"
      % (a.mode, a.lam_rep, a.lam_conf, a.lr, a.steps, a.batch, a.device))
print("=" * 96)

m = L.load(a.ckpt_from, device=a.device)
d = chat_data.build()
ids, vocab, bounds = d["ids"], d["vocab"], d["bounds"]
split = np.load(CORPUS + "/split_matched_v1.npy")
assert np.asarray(split).shape[0] == len(bounds) - 1, "split/corpus mismatch, refusing to train"
assert m.V == len(vocab), "checkpoint vocab %d != corpus %d" % (m.V, len(vocab))

Xtr, Ytr, _ = chat_data.make_windows(ids, bounds, split, m.W, which=0, return_index=True,
                                     max_windows=400_000, seed=11)
Xva, Yva, _ = chat_data.make_windows(ids, bounds, split, m.W, which=1, return_index=True,
                                     max_windows=4_000, seed=7)
Xtr = np.asarray(Xtr, dtype=np.int64)
Ytr = np.asarray(Ytr, dtype=np.int64)
Xva = np.asarray(Xva, dtype=np.int64)
Yva = np.asarray(Yva, dtype=np.int64)
print("train windows %d | val windows %d | vocab %d | window %d" % (len(Xtr), len(Xva), m.V, m.W))

params = m.parameters()
n_param = sum(int(p.data.size) for p in params)
print("parameters: %d" % n_param)


def probs_of(logits_np, temp=1.0):
    z = logits_np.astype(np.float64) / max(temp, 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def evaluate(tag, n=1200):
    """Accuracy both ways, repetition, and honest confidence (ECE) on held-out windows."""
    idx = rng.choice(len(Xva), size=min(n, len(Xva)), replace=False)
    Xb, Yb = Xva[idx], Yva[idx]
    argmax_hits = sampled_hits = inwin = 0
    ece_num = 0.0
    conf_bins = np.zeros(11)
    acc_bins = np.zeros(11)
    for i in range(0, len(Xb), 200):
        x = Xb[i:i + 200]
        y = Yb[i:i + 200]
        lg = np.asarray(T.backend.to_cpu(m.forward(x)["logits"].data), dtype=np.float64)[:, :m.V]
        p = probs_of(lg)
        am = p.argmax(axis=1)
        s = (np.cumsum(p, axis=1) < rng.random((len(x), 1))).sum(axis=1)
        s = np.clip(s, 0, m.V - 1)
        argmax_hits += int((am == y).sum())
        sampled_hits += int((s == y).sum())
        for r in range(len(x)):
            win = set(int(t) for t in x[r] if t != 0)
            inwin += int(int(s[r]) in win)
        conf = p.max(axis=1)
        correct = (am == y).astype(np.float64)
        bins = np.minimum((conf * 10).astype(int), 10)
        for r in range(len(x)):
            conf_bins[bins[r]] += conf[r]
            acc_bins[bins[r]] += correct[r]
        ece_num += float(np.abs(conf - correct).sum())
    tot = len(Xb)
    cnt = np.zeros(11)
    for i in range(0, len(Xb), 200):
        pass
    hist = np.zeros(11)
    ece = ece_num / tot
    print("  [%s] argmax acc %.2f%%  sampled acc %.2f%%  sampled-token-in-window %.1f%%  ECE %.4f"
          % (tag, 100 * argmax_hits / tot, 100 * sampled_hits / tot, 100 * inwin / tot, ece))
    return dict(argmax=100 * argmax_hits / tot, sampled=100 * sampled_hits / tot,
                inwin=100 * inwin / tot, ece=ece)


print("\nbefore any training:")
base = evaluate("start")

baseline = 0.0
hist = []
t0 = time.time()
for step in range(1, a.steps + 1):
    idx = rng.integers(0, len(Xtr), size=a.batch)
    x = Xtr[idx]
    y = Ytr[idx]
    out = m.forward(x)
    logits_t = out["logits"]
    lg = np.asarray(T.backend.to_cpu(logits_t.data), dtype=np.float64)[:, :m.V]
    p = probs_of(lg, a.temp)

    if a.mode == "ce":
        loss = T.softmax_ce(logits_t, y)
        reward_mean = float("nan")
        rep_rate = float("nan")
    else:
        s = (np.cumsum(p, axis=1) < rng.random((len(x), 1))).sum(axis=1)
        s = np.clip(s, 0, m.V - 1)
        p_s = p[np.arange(len(x)), s]
        correct = (s == y).astype(np.float64)
        # is the sampled token already visible in this window?
        inw = np.zeros(len(x), dtype=np.float64)
        for r in range(len(x)):
            if int(s[r]) in set(int(t) for t in x[r] if t != 0):
                inw[r] = 1.0
        reward = a.w_correct * correct - a.lam_rep * inw - a.lam_conf * (p_s - correct) ** 2
        advantage = reward - baseline
        baseline = 0.99 * baseline + 0.01 * float(reward.mean())
        loss = T.pg_loss(logits_t, s, advantage)
        if a.ce_mix > 0.0:
            # one change against the reward-only arms: keep the distribution anchored to the data
            loss = T.add(loss, T.mul(T.softmax_ce(logits_t, y), T.Tensor(a.ce_mix, requires_grad=False)))
        reward_mean = float(reward.mean())
        rep_rate = 100.0 * float(inw.mean())

    for pr in params:
        pr.zero_grad()
    loss.backward()
    # The first version pulled the gradient to the host and multiplied a numpy array by the parameter's device
    # array, which CuPy refuses ("Unsupported type <class 'numpy.ndarray'>" from CScalar). A GPU step must stay on
    # the GPU: pr.grad already lives on the same device as pr.data.
    for pr in params:
        pr.data = pr.data - a.lr * pr.grad

    if step % 100 == 0:
        print("  step %5d/%d  loss %8.4f  reward %6.3f  rep %5.1f%%  baseline %6.3f  (%.0fs)"
              % (step, a.steps, float(loss.data),
                 -999 if np.isnan(reward_mean) else reward_mean,
                 -999 if np.isnan(rep_rate) else rep_rate, baseline, time.time() - t0),
              flush=True)
    if step % a.eval_every == 0 or step == a.steps:
        hist.append((step, evaluate("step %d" % step)))

final = hist[-1][1]
print()
print("SUMMARY %s: start argmax %.2f%% -> %.2f%% | in-window %.1f%% -> %.1f%% | ECE %.4f -> %.4f"
      % (a.out, base["argmax"], final["argmax"], base["inwin"], final["inwin"], base["ece"], final["ece"]))
out_path = HERE + "/lens/runs/chat/%s_final.npz" % a.out
L.save(m, out_path)
print("saved %s" % out_path)
json.dump({"mode": a.mode, "lam_rep": a.lam_rep, "lam_conf": a.lam_conf, "lr": a.lr, "steps": a.steps,
           "start": base, "final": final, "hist": [(s, h) for s, h in hist]},
          open(HERE + "/lens/runs/%s.json" % a.out, "w"), indent=1)
print("wrote %s/lens/runs/%s.json" % (HERE, a.out))
