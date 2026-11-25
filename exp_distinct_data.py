"""WHY IT LEARNED SLOWLY: is the lever DATA VOLUME/DISTINCTNESS, or how we pick examples?

WHAT THE SELF-SENSE RUN PROVED (just measured, lens/runs/SELF-SENSE.out): picking examples cleverly changed held-out
loss by 0.004 at 600 steps. That is noise. Selection is not the lever.

WHY IT COULD NOT HAVE BEEN THE LEVER, in one line: at 600 steps with batch 8 the model consumed 4,800 examples out of a
20,000-window pool, so it never exhausted fresh data. Deduplication had nothing to do. The pool was the ceiling.

WHAT THE PROJECT ALREADY MEASURED SEPARATELY (from the run logs): held-out accuracy moved 4.7 -> 11.7 -> 18.2 -> 27.0%
as the number of DISTINCT windows went 2k -> 2M. Width, depth, passes, attention and tokens-per-example all failed to
move it. So the hypothesis to test directly is: distinct data volume is the lever, and it should show up as a lower
held-out loss at a FIXED step count.

THIS EXPERIMENT: identical model, identical seed, identical 600 steps, identical held-out set. The ONLY thing that changes
is how many distinct windows the sampler may draw from: 2,000 vs 20,000 vs 200,000.

GATE (written before running): if distinct volume is the lever, held-out loss must fall monotonically as the pool grows,
with the 200k arm clearly better than the 2k arm. Falsifier: if all three land within ~0.02, the pool size is NOT the
lever either at 600 steps, and the honest conclusion is that 600 steps is simply too few to see it - which would tell us
the real blocker is step count (the GPU port), not data selection.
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

CAP = 2000
WIN = 64
STEPS = 600
BATCH = 8
EVAL_EVERY = 150
EVAL_N = 32
SEED = 0
POOLS = [2000, 20000, 200000]

ids = np.load("data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
data = np.asarray(ids[:600000], dtype=np.int64)
data = np.where(data < CAP, data, 1)

rng_pool = np.random.default_rng(1234)
held_starts = rng_pool.integers(500000, len(data) - WIN - 2, size=200)
# one big pool, sliced differently per arm so the 2k arm is a strict subset of the 200k arm
big_starts = rng_pool.integers(0, 500000 - WIN - 2, size=max(POOLS))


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
    return tot / (EVAL_N / BATCH)


def run(pool_size):
    starts = big_starts[:pool_size]
    rng = np.random.default_rng(SEED)
    lm = GlassLM(CAP, d=128, layers=2, n_heads=4, d_mlp=512, T=WIN, seed=SEED, emb_rank=0)
    opt = Momentum(lm.p, lr=0.02, momentum=0.9)
    t0 = time.time()
    curve = []
    for step in range(1, STEPS + 1):
        idxs = rng.integers(0, pool_size, size=BATCH)
        x, y = batch_of(starts, idxs)
        loss, acc, grads = lm.loss_and_grads(x, y, unk=-1)
        opt.step(grads)
        if step % EVAL_EVERY == 0:
            hl = heldout_loss(lm)
            curve.append((step, float(loss), float(acc), float(hl)))
            print("  pool %7s  step %4d  train %.4f  tok acc %5.1f%%  HELD-OUT %.4f  %.0fs"
                  % (format(pool_size, ","), step, loss, 100 * acc, hl, time.time() - t0), flush=True)
    return curve


print("=== IS DISTINCT DATA THE LEVER? %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
print("same model, same seed, same %d steps, same %d held-out windows. only the pool size changes."
      % (STEPS, EVAL_N))
print("random-guess loss: %.3f (ln %d)" % (np.log(CAP), CAP))
print()
res = {}
for p in POOLS:
    print("--- pool %s ---" % format(p, ","), flush=True)
    res[p] = run(p)
    print()

print("=== VERDICT ===")
print("  distinct pool   final held-out loss   vs 2k pool")
base = res[POOLS[0]][-1][3]
for p in POOLS:
    hl = res[p][-1][3]
    print("  %-13s   %.4f              %+.4f" % (format(p, ","), hl, hl - base))
worst = max(res[p][-1][3] for p in POOLS)
best = min(res[p][-1][3] for p in POOLS)
spread = worst - best
mono = res[POOLS[0]][-1][3] > res[POOLS[1]][-1][3] > res[POOLS[2]][-1][3]
if mono and (base - res[POOLS[-1]][-1][3]) > 0.02:
    print("\nOUTCOME: DISTINCT_DATA_IS_THE_LEVER - 200k pool beat 2k by %.4f held-out loss at equal steps"
          % (base - res[POOLS[-1]][-1][3]))
elif spread <= 0.02:
    print("\nOUTCOME: POOL_SIZE_NOT_THE_LEVER_AT_600_STEPS - all arms within %.4f. At this step count the model"
          " never exhausts even the small pool, so the blocker is STEP COUNT, not data selection." % spread)
else:
    print("\nOUTCOME: MIXED - spread %.4f but not monotonic in pool size. Report as inconclusive, do not claim a win." % spread)
json.dump({str(k): v for k, v in res.items()}, open("lens/runs/DISTINCT-DATA.json", "w"), indent=1)
print("\nsaved lens/runs/DISTINCT-DATA.json")
