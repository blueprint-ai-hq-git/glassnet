ROOT = os.path.dirname(os.path.abspath(__file__))  # resolved from this file; no machine path
import os
"""A/B the real train_step: same inputs, current code vs the optimize=True change. Loss and gradient norm must match, and the timing must improve."""
import sys, time, numpy as np
sys.path.insert(0, ROOT)
from lens import scan_direct as SD
import lens.scan_direct_batched as B
V, D, H, CHUNK, V_BATCH = 12002, 128, 256, 128, 32
ids = np.load("data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
ch = np.stack([np.asarray(ids[b*CHUNK:(b+1)*CHUNK+1], dtype=np.int64) for b in range(V_BATCH)])
pos = np.arange(CHUNK, dtype=np.int64)
p = SD.init(V, D, H, seed=0); p = B.add_readout_gain(p)
t0 = time.perf_counter(); loss, acc, gnorm, _ = B.train_step(p, ch, pos, 0, 0.03, 1.0, readout_norm=True); dt = time.perf_counter() - t0
print("RESULT loss %.10f acc %.10f gnorm %.10f time %.2fs" % (loss, acc, gnorm, dt))
