"""FAIR DATA COMPARISON: equal EPOCHS, not equal steps. Built on the harness so the split cannot be rewired.

WHY. lens/runs/DATA-SCALE.out compared two pools at equal STEPS: 200k at 2.05 epochs (3.79662) against 1M at 0.41 epochs
(3.73593). The 1M pool already won while seeing each window 5x less, which is suggestive but NOT the fair test - a bigger
pool is penalised at equal steps because it has barely started.

THE FAIR TEST: give each pool the same number of PASSES over its own data, and see which reaches the lower held-out loss.
  200k pool, 2 epochs = 51,200 steps
    1M pool, 2 epochs = 256,000 steps
Both use the harness's single fixed held set, so the two numbers ARE comparable - unlike this morning's cross-experiment
comparisons, which were not, and that is the specific bug the harness exists to prevent.

PREDICTION (written before running): at equal epochs the 1M pool beats 200k. Reason: same amount of exposure per window,
but five times as many distinct windows, and distinctness is the lever the earlier controlled test identified.
FALSIFIER: if the 1M arm does NOT beat 200k when both get 2 epochs, then extra data beyond 200k stops paying once exposure
is matched, and the data-volume lever has saturated - in which case the honest next move is data QUALITY (verifiable
maths/code), not more text.
"""
import os
import sys
import time

ROOT = os.environ.get("GLASSNET_ROOT") or "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, ROOT)
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != os.path.join(ROOT, "lens")]
os.chdir(ROOT)

from lens.harness import Corpus, Model, write_result  # noqa: E402

EPOCHS = 2
BATCH = 8
ARMS = [200000, 1000000]

print("=== FAIR DATA COMPARISON: equal epochs %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
print("batch %d, %d epochs per arm, one fixed held set owned by the harness" % (BATCH, EPOCHS))
print()
results = {}
for n_train in ARMS:
    c = Corpus(vocab=2000, window=64, seed=1234, n_train=n_train, n_held=256)
    steps = int(EPOCHS * n_train / BATCH)
    m = Model(vocab=2000, window=64, d=128, hidden=512, seed=0, backend="cupy")
    t0 = time.time()
    m.train_steps(c.train, steps=steps, batch=BATCH)
    hl = m.evaluate(c.held)
    dt = time.time() - t0
    print("  pool %9s  %d steps (%.2f epochs)  held-out %.5f   %s params  %.0fs"
          % (format(n_train, ","), steps, EPOCHS, hl, format(m.n_params(), ","), dt), flush=True)
    results[n_train] = {"steps": steps, "heldout": hl, "seconds": dt, "params": m.n_params()}
    write_result("lens/runs/EPOCH-FAIR_%d.json" % n_train, m.to_json(c, hl, {"steps": steps, "epochs": EPOCHS}))

print()
print("=== VERDICT ===")
a, b = results[ARMS[0]]["heldout"], results[ARMS[1]]["heldout"]
print("  200k @2 epochs : %.5f  (%d steps)" % (a, results[ARMS[0]]["steps"]))
print("   1M @2 epochs : %.5f  (%d steps)" % (b, results[ARMS[1]]["steps"]))
print("  difference     : %+.5f  (negative = the bigger pool wins)" % (b - a))
if b < a - 0.02:
    print("\nOUTCOME: DISTINCT_DATA_STILL_PAYS_AT_EQUAL_EPOCHS - the 1M pool wins by %.5f with the same exposure. "
          "The data lever had NOT saturated at 200k; keep scaling the corpus." % (a - b))
elif abs(b - a) <= 0.02:
    print("\nOUTCOME: DATA_SATURATED_AT_200K - at equal exposure the bigger pool buys nothing (%.5f). The lever is now "
          "data QUALITY, not volume: self-verified maths/code with labels checkable by execution." % (b - a))
else:
    print("\nOUTCOME: BIGGER_POOL_IS_WORSE - %+.5f. Extra distinct windows actively hurt at equal epochs; report as a "
          "failure of the data-volume hypothesis." % (b - a))
write_result("lens/runs/EPOCH-FAIR.json", {"arms": {str(k): v for k, v in results.items()}, "epochs": EPOCHS,
                                           "batch": BATCH, "held": "harness fixed split (seed 1234)"})
print("\nsaved lens/runs/EPOCH-FAIR.json")
