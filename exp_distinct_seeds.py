"""REPLICATION: is "more distinct data" real, or was 0.0437 a single-seed accident?

WHY THIS RUN EXISTS. exp_distinct_data.py produced a clean monotonic trend:
    2,000 windows   held-out 4.2517
   20,000 windows   held-out 4.2426   (-0.0091)
  200,000 windows   held-out 4.2080   (-0.0437)
That LOOKS like a win, but the project's own rule says a single-seed difference below ~0.08 is uninterpretable. 0.0437 is
below that bar. So the honest status is SUGGESTIVE, NOT ESTABLISHED, and the only way to settle it is seeds.

WHAT THIS DOES: 2 arms (2k vs 200k), 3 seeds each, identical everything else. Reports mean +/- std per arm AND the paired
per-seed delta, because arms compared on the same seed are the only fair comparison (the project's paired-statistics rule).

GATE (written before running): the 200k arm must beat the 2k arm on the PAIRED delta in at least 2 of 3 seeds, and the
mean paired delta must be at least 0.03 with the standard deviation smaller than the mean. Falsifier: if the paired deltas
flip sign across seeds, the effect is noise and I will say so and drop the claim.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from lens.glass_lm import GlassLM, Momentum  # noqa: E402

CAP, WIN, STEPS, BATCH, EVAL_EVERY, EVAL_N = 2000, 64, 600, 8, 150, 32
SEEDS = [0, 1, 2]
ARMS = [2000, 200000]

ids = np.load("data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
data = np.asarray(ids[:600000], dtype=np.int64)
data = np.where(data < CAP, data, 1)

rng_pool = np.random.default_rng(1234)
held_starts = rng_pool.integers(500000, len(data) - WIN - 2, size=200)
big_starts = rng_pool.integers(0, 500000 - WIN - 2, size=max(ARMS))


def batch_of(starts, idxs):
    xs, ys = [], []
    for i in idxs:
        s = starts[int(i)]
        xs.append(data[s:s + WIN])
        ys.append(data[s + 1:s + WIN + 1])
    return np.stack(xs), np.stack(ys)


def heldout_loss(lm):
    tot = 0.0
    for i in range(0, EVAL_N, BATCH):
        x, y = batch_of(held_starts, range(i, min(i + BATCH, EVAL_N)))
        lg, _ = lm.forward(x)
        z = lg - lg.max(axis=-1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
        tot += -np.take_along_axis(logp, y[:, :, None], axis=-1).mean()
    return float(tot / (EVAL_N / BATCH))


def run(pool_size, seed):
    starts = big_starts[:pool_size]
    rng = np.random.default_rng(seed)
    lm = GlassLM(CAP, d=128, layers=2, n_heads=4, d_mlp=512, T=WIN, seed=seed, emb_rank=0)
    opt = Momentum(lm.p, lr=0.02, momentum=0.9)
    for step in range(1, STEPS + 1):
        idxs = rng.integers(0, pool_size, size=BATCH)
        x, y = batch_of(starts, idxs)
        loss, acc, grads = lm.loss_and_grads(x, y, unk=-1)
        opt.step(grads)
    return heldout_loss(lm)


print("=== REPLICATION: is more distinct data real? %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
print("2 arms x %d seeds, %d steps each, same held-out %d windows. paired on seed." % (len(SEEDS), STEPS, EVAL_N))
print()
res = {}
for seed in SEEDS:
    row = {}
    for pool in ARMS:
        t0 = time.time()
        hl = run(pool, seed)
        row[pool] = hl
        print("  seed %d  pool %8s  held-out %.4f   (%.0fs)" % (seed, format(pool, ","), hl, time.time() - t0), flush=True)
    res[seed] = row
    print("          paired delta (200k - 2k): %+.4f" % (row[200000] - row[2000]), flush=True)
    print()

deltas = [res[s][200000] - res[s][2000] for s in SEEDS]
mean_d = float(np.mean(deltas))
std_d = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
wins = sum(1 for d in deltas if d < 0)
print("=== VERDICT ===")
print("  per-seed paired deltas : %s" % ["%+.4f" % d for d in deltas])
print("  mean paired delta      : %+.4f  (std %.4f)" % (mean_d, std_d))
print("  200k better in         : %d of %d seeds" % (wins, len(SEEDS)))
if wins >= 2 and mean_d < -0.03 and abs(std_d) < abs(mean_d):
    print("\nOUTCOME: DISTINCT_DATA_CONFIRMED - 200k beats 2k on the paired delta in %d of %d seeds, mean %+.4f (std %.4f)"
          % (wins, len(SEEDS), mean_d, std_d))
elif wins >= 2:
    print("\nOUTCOME: DIRECTION_CONSISTENT_BUT_SMALL - %d of %d seeds favour 200k, mean %+.4f but std %.4f is too large "
          "to call it established. Report as suggestive only." % (wins, len(SEEDS), mean_d, std_d))
else:
    print("\nOUTCOME: NOT_REPRODUCED - the paired deltas flip sign across seeds (mean %+.4f). The earlier 0.0437 was noise. "
          "Claim dropped." % mean_d)
json.dump({"seeds": {str(s): {str(k): v for k, v in r.items()} for s, r in res.items()},
           "deltas": deltas, "mean": mean_d, "std": std_d, "wins": wins},
          open("lens/runs/DISTINCT-DATA-SEEDS.json", "w"), indent=1)
print("\nsaved lens/runs/DISTINCT-DATA-SEEDS.json")
