"""Count every token in the TRAINING region once, chunked, and cache it.

The rarity-weighted training method needs per-token frequencies. Loading the 294M-token array whole costs ~2.3 GB, which is too much while trainers
are running, so this reads it in bounded chunks and accumulates. Counts are taken over the training region only (everything below the held-out tail),
so the weighting cannot borrow information from the held-out split.

Output: lens/runs/token_counts_v12000.npy  (int64, one count per vocabulary id)
"""
import json, os
import numpy as np

P = "/run/media/yahya/HARD DISK 4/GlassNet"
W = P + "/data/chat/prepared_mix_ctrl_honest"
ids = np.load(W + "/ids_v12000.npy", mmap_mode="r")
words = json.load(open(W + "/vocab_v12000.json"))
V = len(words)
hi = len(ids) - 500_000          # same boundary the trainer uses for train_hi

cnt = np.zeros(V, dtype=np.int64)
STEP = 20_000_000
seen = 0
for a in range(0, hi, STEP):
    b = min(a + STEP, hi)
    chunk = np.asarray(ids[a:b]).astype(np.int64)
    cnt += np.bincount(chunk, minlength=V)
    seen += len(chunk)
    print("  counted %s / %s" % (format(seen, ","), format(hi, ",")), flush=True)

np.save(P + "/lens/runs/token_counts_v12000.npy", cnt)
order = np.argsort(-cnt)
print("  total tokens %s | vocab %d" % (format(int(cnt.sum()), ","), V))
print("  most frequent : %-12r %s" % (words[order[0]], format(int(cnt[order[0]]), ",")))
print("  least frequent: %-12r %s" % (words[order[-1]], format(int(cnt[order[-1]]), ",")))
rare = cnt[order[1000:]]
print("  tokens ranked 1000+ : %d of %d | their share of positions %.2f%%" % (len(rare), V, 100.0 * rare.sum() / cnt.sum()))
print("TOKEN-COUNTS COMPLETE")
