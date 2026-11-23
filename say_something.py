"""CAN IT SAY WORDS? Train a small model on real text for a few minutes, then let it speak.

Vocabulary capped at the 2,000 most frequent tokens, window 64, d=128, 2 layers. Small enough to converge in minutes on one core.
Then greedy-decode 24 tokens from a real prompt and print the actual ids and whether they are real vocabulary entries.
"""
import json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from lens.glass_lm import GlassLM, Momentum

ids = np.load("data/chat/prepared_mix_ctrl_honest/ids_v12000.npy", mmap_mode="r")
CAP, WIN, D, L, H = 2000, 64, 128, 2, 4
rng = np.random.default_rng(0)
N = 400000
data = np.asarray(ids[:N], dtype=np.int64)
data = np.where(data < CAP, data, 1)          # rarer -> token 1, so adjacency survives
lm = GlassLM(CAP, d=D, layers=L, n_heads=H, d_mlp=4*D, T=WIN, seed=0, emb_rank=0)
print("model %s params | vocab %d | window %d" % (format(lm.n_params(), ","), CAP, WIN))
opt = Momentum(lm.p, lr=0.02, momentum=0.9)
t0 = time.time()
STEPS = 4000
for step in range(1, STEPS+1):
    s = rng.integers(0, len(data)-WIN-2, size=16)
    x = np.stack([data[i:i+WIN] for i in s]); y = np.stack([data[i+1:i+WIN+1] for i in s])
    loss, acc, grads = lm.loss_and_grads(x, y, unk=-1)
    opt.step(grads)
    if step % 1000 == 0:
        print("  step %4d  loss %.4f  ppl %.1f  token acc %.1f%%  %.0fs" % (step, loss, np.exp(loss), 100*acc, time.time()-t0), flush=True)
print()
print("random-guess loss for this vocabulary: %.2f (ln %d)" % (np.log(CAP), CAP))
# let it speak
prompt = list(data[1000:1000+WIN])
ctx = list(prompt); out = []
for _ in range(24):
    lg, _ = lm.forward(np.array(ctx[-WIN:], dtype=np.int64)[None, :])
    nxt = int(np.argmax(lg[0, -1, :]))
    out.append(nxt); ctx.append(nxt)
print()
print("prompt ids      :", prompt[-10:])
print("generated ids   :", out)
print("in vocabulary   : %d/%d are real entries (not padding)" % (sum(1 for t in out if t < CAP), len(out)))
print("repeats itself  : %s" % ("YES" if len(set(out)) <= 3 else "no"))
