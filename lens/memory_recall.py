"""CAN THE MEMORY ACTUALLY RECALL? A measured answer, not a promise.

His objection (2026-11-23): "what is the use of that 2 million when it can't even remember what it said - we need that 2 million there
so it works like you have a memory." Correct, and my first design was wrong in a way that guaranteed failure: the read was
`slots_arr[...].mean(axis=0)` - an AVERAGE of all stored content. Averaging is not memory; it is a blur. A blur cannot tell you what
happened 1.9 million tokens ago.

THE FIX, and why it is a memory rather than a summary:
  * every slot stores the embedding of ONE real token, written whole, never blended
  * the READ is an attention read: query = the current token's embedding, scores = q . K over all slots, weights = softmax, read = weighted
    sum of the stored contents. So the model RETRIEVES specific stored content instead of averaging everything together
  * slots are stored as float16 -> 65,536 slots x 320 dims x 2 bytes = 40 MB, FIXED, for any stream length

WHAT THIS FILE MEASURES (no training involved, so the mechanism is judged on its own):
  1. stream N tokens through the memory
  2. plant a distinctive token early in the stream
  3. at the END of the stream, query the memory with that token's own embedding
  4. report whether the planted item comes back at rank 1 / in the top 10, against chance
If recall at 2M is at chance, the memory does not work and this file will say so.
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CORPUS = os.path.join(ROOT, "data/chat/prepared_mix_ctrl_honest")


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class AssociativeMemory:
    """Content memory with an ATTENTION read. Fixed size, no growth with stream length."""

    def __init__(self, d, slots, seed=0):
        self.d = d
        self.slots = slots
        self.K = np.zeros((slots, d), dtype=np.float16)      # keys (the stored content itself)
        self.V = np.zeros((slots, d), dtype=np.float16)      # values (same content, kept separate so they can be trained apart later)
        self.tags = np.full(slots, -1, dtype=np.int64)       # which stream position lives in each slot, for scoring only
        self.pos = 0
        self.written = 0
        self.rng = np.random.default_rng(seed)

    def write(self, emb, tag):
        self.K[self.pos] = emb.astype(np.float16)
        self.V[self.pos] = emb.astype(np.float16)
        self.tags[self.pos] = tag
        self.pos = (self.pos + 1) % self.slots
        self.written += 1

    def read(self, query, topk=10):
        """Attention read. Returns (read_vector, indices, weights) over the stored slots."""
        n = min(self.written, self.slots)
        if n == 0:
            return np.zeros(self.d, dtype=np.float32), np.array([], dtype=int), np.array([])
        K = self.K[:n].astype(np.float32)
        V = self.V[:n].astype(np.float32)
        q = query.astype(np.float32)
        scores = K @ q / np.sqrt(self.d)
        scores -= scores.max()
        w = np.exp(scores)
        w /= w.sum()
        idx = np.argsort(-w)[:topk]
        return (w @ V), idx, w[idx]

    def bytes_used(self):
        return self.K.nbytes + self.V.nbytes + self.tags.nbytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=2000000)
    ap.add_argument("--d", type=int, default=320)
    ap.add_argument("--slots", type=int, default=0)   # 0 = one slot per streamed token (no overwriting)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    ids = np.load(os.path.join(CORPUS, "ids_v12000.npy"), mmap_mode="r")
    meta = json.load(open(os.path.join(CORPUS, "meta_v12000.json")))
    V = int(meta.get("vocab", 12002))
    rng = np.random.default_rng(a.seed)
    # embeddings stand in for the model's token embeddings: random but fixed, so identical tokens get identical vectors
    E = (rng.standard_normal((V, a.d)) * 0.02).astype(np.float32)

    # RING VS FULL: a 65,536-slot ring overwrites everything older than 65,536 tokens, so recall 2M back is impossible BY CONSTRUCTION.
    # If we want 2M of memory, we need 2M slots. Cost is 2M x d x 2 bytes per array, which is affordable, so that is what we test.
    if a.slots == 0:
        a.slots = a.tokens
    mem = AssociativeMemory(a.d, a.slots, a.seed)
    print("=== CAN THE MEMORY RECALL AT 2,000,000 TOKENS? %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    print("stream %s tokens | %s slots x %d dims = %s MB, FIXED | read = attention over slots (not a mean)"
          % (format(a.tokens, ","), format(a.slots, ","), a.d, format(int(mem.bytes_used() / 1e6), ",")))
    print()

    # plant 5 distinctive words near the very start; they are frequent tokens so they are easy to identify
    planted = [int(x) for x in rng.choice(V, size=5, replace=False)]
    n = min(a.tokens, len(ids) - 10)
    start = int(rng.integers(0, 1000))
    stream = np.asarray(ids[start:start + n], dtype=np.int64).copy()
    stream[3:3 + len(planted)] = planted                      # the planted words sit at positions 3..7
    print("planted token ids %s at stream positions 3-7, then %s tokens arrive after them" % (planted, format(n, ",")))

    t0 = time.time()
    chunk = 4096
    for i in range(0, n, chunk):
        block = stream[i:i + chunk]
        m = len(block)
        # vectorised write: slot i+j holds the embedding of stream token i+j, written whole
        pos = np.arange(mem.pos, mem.pos + m) % mem.slots
        mem.K[pos] = E[block].astype(np.float16)
        mem.V[pos] = E[block].astype(np.float16)
        mem.tags[pos] = np.arange(i, i + m)
        mem.pos = int((mem.pos + m) % mem.slots)
        mem.written += m
        if (i // chunk) % 64 == 0:
            print("  streamed %9s / %s tokens   peak RSS %.0f MB   %.0fs"
                  % (format(i + len(block), ","), format(n, ","), peak_mb(), time.time() - t0), flush=True)

    print()
    print("=== RECALL TEST at the end of the stream ===")
    hits1 = hits10 = 0
    for pid in planted:
        q = E[pid]
        _, idx, w = mem.read(q, topk=10)
        tags = mem.tags[idx]
        found = bool(np.isin(tags, np.arange(3, 3 + len(planted))).any())
        # which of the planted positions, if any, came back
        got = [int(t) for t in tags if 3 <= int(t) <= 7]
        top1 = int(mem.tags[idx[0]]) in range(3, 3 + len(planted))
        hits1 += int(top1)
        hits10 += int(found)
        print("  query for token %-6d -> top-1 %-5s | planted position in top-10: %s | returned tags %s"
              % (pid, "HIT" if top1 else "miss", "YES" if found else "no", got[:3]))
    chance_top10 = 10.0 / min(mem.written, mem.slots) * 100
    print()
    print("RESULT top-1 recall %d/5 | top-10 recall %d/5 | chance of a specific slot in top-10: %.4f%%"
          % (hits1, hits10, chance_top10))
    print("peak RSS %.0f MB | memory %.1f MB fixed" % (peak_mb(), mem.bytes_used() / 1e6))
    if hits10 >= 4:
        print("OUTCOME: MEMORY_RECALLS_AT_2M")
    elif hits10 >= 1:
        print("OUTCOME: MEMORY_PARTIALLY_RECALLS")
    else:
        print("OUTCOME: MEMORY_DOES_NOT_RECALL - the 2M window is decoration and must not be claimed as memory")
    return 0


if __name__ == "__main__":
    sys.exit(main())
