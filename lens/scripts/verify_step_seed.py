"""Verify the per-step sampler seed: the draws for step S must be identical whether the
run arrives at S sequentially or starts fresh at S (a resume). Mirrors the 4 draw calls in
train_pool.py (choice over tracks, random < SHORT_P, integers over rows, integers over chunks).
"""
import numpy as np

SEED = 1
tracks = ["chat", "math", "code", "book"]
wt = np.array([0.45, 0.15, 0.20, 0.20])
NROWS = {"chat": 20, "math": 40, "code": 30, "book": 50}
SHORT_P = 0.8
NSHORT = 12
NCHUNKS = 9
CHUNKS_PER_STEP = 2


def draw(step):
    sr = np.random.default_rng([SEED, step])
    tr = tracks[int(sr.choice(len(tracks), p=wt))]
    if tr == "chat" and SHORT_P > 0.0 and sr.random() < SHORT_P:
        row = ("short", int(sr.integers(0, NSHORT)))
    else:
        row = (tr, int(sr.integers(0, NROWS[tr])))
    if NCHUNKS > CHUNKS_PER_STEP:
        k0 = int(sr.integers(0, NCHUNKS - CHUNKS_PER_STEP + 1))
    else:
        k0 = 0
    return tr, row, k0


# sequential run 0..199
seq = [draw(s) for s in range(200)]
# resume at 150
res = {s: draw(s) for s in range(150, 200)}
mism = [s for s in range(150, 200) if seq[s] != res[s]]
print("sequential vs resume(150) mismatches:", len(mism))
# also show the stream differs from a plain sequential generator (the old buggy behaviour)
g = np.random.default_rng(SEED)
old = []
for s in range(200):
    tr = tracks[int(g.choice(len(tracks), p=wt))]
    old.append(tr)
print("old-style continuous generator vs new per-step: first step where track differs:",
      next((s for s in range(200) if old[s] != seq[s][0]), None))
print("short-row share in 200 steps: %.2f" % (sum(1 for s in seq if s[1][0] == "short") / 200))
print("track counts:", {t: sum(1 for s in seq if s[0] == t) for t in tracks})
print("VERIFY_STEP_SEED", "PASS" if not mism else "FAIL")
