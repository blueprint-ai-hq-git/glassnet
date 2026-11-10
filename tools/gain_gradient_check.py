"""Will the readout gain actually learn anything?

Run 9 adds a per-hidden-unit learned gain to the readout. The prediction F4 (trained readout beats a noise
readout by 2x) depends on that gain being reachable by the optimiser. This measures the gradient that reaches
each parameter group at initialisation and after a few real steps, so a starved gain is visible BEFORE a full
run spends two hours confirming it.

Reports the RMS gradient per parameter group. A group whose gradient is orders of magnitude smaller than the
rest is not going to move under plain gradient descent.
"""
import json, sys
import numpy as np
sys.path.insert(0, "/run/media/yahya/HARD DISK 4/GlassNet")
from lens import scan_direct as SD
from lens.scan_direct_batched import train_step, add_readout_gain
from lens.scan_batched import renorm_recurrent

W = "/run/media/yahya/HARD DISK 4/GlassNet/data/chat/prepared_mix_ctrl_honest"
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
CHUNK, POS, B = 128, np.arange(64, 128), 2
D, H = 128, 256
V = int(np.load(W + "/ids_v12000.npy", mmap_mode="r").max()) + 1


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


p = SD.init(V, D, H, seed=0)
p = add_readout_gain(p)
p = {k: v.astype(np.float64) for k, v in p.items()}
p["emb"] = p["emb"].astype(np.float32)
rng = np.random.default_rng(0)
print("parameter gradient RMS at three points (readout normalisation ON)")
print("%-10s %12s %12s %12s" % ("step", "gain_ro", "Wa", "emb"))
for step in range(1, 13):
    i = int(rng.integers(0, ids.shape[0] - CHUNK * B - 2))
    ch = np.stack([np.asarray(ids[i + b * CHUNK:i + (b + 1) * CHUNK + 1], dtype=np.int64) for b in range(B)])
    loss, acc, gn, g = train_step(p, ch, POS, 0, 0.0, dec_lambda=0.0, readout_norm=True)
    if step in (1, 6, 12):
        print("%-10d %12.3e %12.3e %12.3e" % (step, rms(g["gain_ro"]), rms(g["Wa"]), rms(g["emb"])))
    loss, acc, gn, g = train_step(p, ch, POS, 0, 0.03, dec_lambda=0.0, readout_norm=True)
    for k in p:
        if k in g:
            p[k] = p[k] - 0.03 * g[k]
    renorm_recurrent(p, 0.9)
print()
print("ratio gain_ro/Wa at the last step: %.4f  (a value near 1 means the gain is as reachable as the readout"
      % (rms(g["gain_ro"]) / max(rms(g["Wa"]), 1e-12)))
print("weights; a very small value predicts the gain will never learn and F4 will fail)")
