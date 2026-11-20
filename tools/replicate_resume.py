"""Does the resume's step 8025 loss (4.7916) or the original's (4.7316) reproduce offline?

Everything needed is on disk: ep8000's weights, ep8000's sampler state, the corpus, and the same train_step the trainer uses.
If an offline replay of 25 steps from ep8000 lands on one of the two numbers, then that number is the one the checkpoint
actually implies, and the other run did something different.

This matters because the trainer used to claim a resume is bit-exact. Weights and the learning rate are provably equal
between the two runs, so if the batches are also equal the losses MUST be equal. They are not, so exactly one of those
three is false. This script tests the batch.
"""
import os, sys, json
import numpy as np

P = "/run/media/yahya/HARD DISK 4/GlassNet"
sys.path.insert(0, P)
import lens.scan_direct_batched as S
from lens.scan_batched import renorm_recurrent

IDS = P + "/data/chat/prepared_mix_ctrl_honest/ids_v12000.npy"
VOCAB = P + "/data/chat/prepared_mix_ctrl_honest/vocab_v12000.json"
VAL_TOKENS = 500_000
D, H, CHUNK, SCORE_N = 128, 256, 128, 64
V_BATCH = 32
LR0, CLIP, DEC_LAMBDA = 0.03, 1.0, 0.5
TARGET_RADIUS, TGT_DELAY = 0.9, 4

ids = np.load(IDS, mmap_mode="r")
N = ids.shape[0]
train_hi = N - VAL_TOKENS
pos = np.arange(CHUNK - SCORE_N, CHUNK)
bound = max(1, train_hi - CHUNK * V_BATCH - 2)

words = json.load(open(VOCAB))
UNK = words.index("<unk>") if "<unk>" in words else 0

z = np.load(P + "/lens/runs/chat/td4x_r090_ep8000.npz", allow_pickle=False)
p = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
meta = json.loads(str(z["__meta__"]))

rng = np.random.default_rng(0)
rng.bit_generator.state = meta["rng_state"]

print("  corpus N=%d  train_hi=%d  draw bound=%d  CHUNK=%d  V_BATCH=%d  UNK=%d" % (N, train_hi, bound, CHUNK, V_BATCH, UNK))
print("  replaying steps 8001..8025 from ep8000's OWN weights and sampler state")
ema = None
for st in range(8001, 8026):
    i = int(rng.integers(0, bound))
    ch = np.stack([np.asarray(ids[i + b * CHUNK: i + (b + 1) * CHUNK + 1], dtype=np.int64) for b in range(V_BATCH)])
    _idx = np.maximum(np.arange(ch.shape[1]) - TGT_DELAY, 0)
    _tgt = ch[:, _idx]
    lr = LR0 * (1.0 - 0.9 * (st - 7000 - 1) / max(1, 8500 - 7000 - 1))
    loss, acc, gnorm, _ = S.train_step(p, ch, pos, UNK, lr, CLIP,
                                       dec_lambda=DEC_LAMBDA, readout_norm=1, tgt_chunks=_tgt)
    renorm_recurrent(p, TARGET_RADIUS)
    ema = loss if ema is None else 0.9 * ema + 0.1 * loss
    if st % 25 == 0:
        print("  offline step %d  loss %.4f  ema %.4f  acc %.2f%%  gnorm %.2f  lr %.4f"
              % (st, loss, ema, acc * 100, gnorm, lr))

print()
print("  original run  @8025 : loss 4.7316  ema 4.0703  acc 44.12%  lr 0.0116")
print("  resumed run   @8025 : loss 4.7916  ema 4.0391  acc 42.43%  lr 0.0116")
