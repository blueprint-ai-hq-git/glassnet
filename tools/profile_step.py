ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
"""Where do the 10.5 seconds of a run-9 step actually go?

Last wake proved the recurrent loop is only 0.024 s of it. This profiles ONE real train_step with the arm's own config and attributes the time by function, so the
next change is aimed at the measured cost instead of at whatever looks expensive.

Also measures the float64 question directly: the hot file casts to float64 in ten places, including the vocab-sized readout, and float64 is typically 2x the
arithmetic of float32. Whether that matters is a question for a timer, not an opinion.
"""
import sys, os, time, cProfile, pstats, io
sys.path.insert(0, ROOT)
import numpy as np
from lens import scan_direct as SD
import lens.scan_direct_batched as B

V, D, H, CHUNK, V_BATCH, SCORE_N = 12002, 128, 256, 128, 32, 64
IDS = "data/chat/prepared_mix_ctrl_honest/ids_v12000.npy"
ids = np.load(IDS, mmap_mode="r")
UNK = 0

def make_batch(start=0):
    return np.stack([np.asarray(ids[start + b * CHUNK: start + (b + 1) * CHUNK + 1], dtype=np.int64)
                     for b in range(V_BATCH)])

p = SD.init(V, D, H, seed=0)
p = B.add_readout_gain(p)
ch = make_batch(0)
pos = np.arange(CHUNK, dtype=np.int64)

# warm up (page in memory, build caches) so the profile is the arithmetic and not the first-touch cost
t0 = time.perf_counter(); B.train_step(p, ch, pos, UNK, 0.03, 1.0, readout_norm=True); t_warm = time.perf_counter() - t0
print("one step, wall clock (warm): %.2f s" % t_warm)

pr = cProfile.Profile()
pr.enable()
B.train_step(p, ch, pos, UNK, 0.03, 1.0, readout_norm=True)
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(12)
out = s.getvalue()
print("\n".join([l for l in out.split("\n") if l.strip()][:20]))
