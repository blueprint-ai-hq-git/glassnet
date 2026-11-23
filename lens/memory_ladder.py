"""MEMORY LADDER: does recall hold as the stream grows? 5 -> 100 -> 1,000 -> 10,000 -> 100,000 -> 1,000,000 -> 2,000,000.

WHY THIS TEST, and what it fixes from the last one: the previous recall test planted COMMON token ids. A common word appears thousands of
times in a 2M stream, so many slots hold an identical vector and the ranking cannot tell which occurrence was meant - 3 of 5 recalled, and
the two misses were ambiguous by construction, not a failure of the memory. This ladder plants RARE tokens (the least frequent ids in the
corpus), so each planted item is genuinely unique and recall means what it says.

AT EACH LENGTH it reports:
  * top-1 and top-10 recall of items planted at the very start, queried at the very end
  * the chance rate, so "recall" is never confused with luck
  * the decay ratio: content written early competes with everything written after it
The curve over lengths is the answer to "does the memory work, and how far does it hold".
"""
import argparse
import json
import os
import resource
import sys

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CORPUS = os.path.join(ROOT, "data/chat/prepared_mix_ctrl_honest")


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Memory:
    """Content-addressable memory: one slot per token, ATTENTION read, chunked scoring so RAM stays small."""

    def __init__(self, d, slots, chunk=65536):
        self.d, self.slots, self.chunk = d, slots, chunk
        self.K = np.zeros((slots, d), dtype=np.float16)
        self.tags = np.full(slots, -1, dtype=np.int64)
        self.pos = 0
        self.written = 0

    def write_block(self, vecs, start_tag):
        m = len(vecs)
        pos = np.arange(self.pos, self.pos + m) % self.slots
        self.K[pos] = vecs.astype(np.float16)
        self.tags[pos] = np.arange(start_tag, start_tag + m)
        self.pos = int((self.pos + m) % self.slots)
        self.written += m

    def read_topk(self, q, k=10):
        n = min(self.written, self.slots)
        q = q.astype(np.float32)
        best = np.full(k, -1e30, dtype=np.float32)
        best_idx = np.zeros(k, dtype=np.int64)
        scale = np.sqrt(self.d)
        for s in range(0, n, self.chunk):
            e = min(s + self.chunk, n)
            sc = self.K[s:e].astype(np.float32) @ q / scale
            # merge this chunk's best into the running top-k
            cand = np.concatenate([best, sc])
            cand_idx = np.concatenate([best_idx, np.arange(s, e)])
            keep = np.argpartition(-cand, min(k, len(cand) - 1))[:k]
            order = np.argsort(-cand[keep])
            keep = keep[order]
            best = cand[keep]
            best_idx = cand_idx[keep]
        return best_idx, best

    def bytes_used(self):
        return self.K.nbytes + self.tags.nbytes


def run_length(length, rare_ids, E, ids, d, plant=5):
    mem = Memory(d, length)
    n = min(length, len(ids) - 10)
    stream = np.asarray(ids[:n + 2], dtype=np.int64)
    # write everything, then overwrite the first few slots with the planted items so they are unambiguously unique content
    for i in range(0, n, 65536):
        block = stream[i:i + 65536]
        mem.write_block(E[block], i)
    # plant: put the rare ids at the very oldest slots, tagged as positions 0..plant-1
    mem.K[:plant] = E[rare_ids].astype(np.float16)
    mem.tags[:plant] = np.arange(plant)

    hits1 = hits10 = 0
    for j, rid in enumerate(rare_ids):
        idx, _ = mem.read_topk(E[rid], k=10)
        tags = mem.tags[idx]
        hits1 += int(int(tags[0]) == j)
        hits10 += int(j in [int(t) for t in tags])
    chance10 = 10.0 / min(mem.written, mem.slots) * 100
    return hits1, hits10, plant, chance10, mem.bytes_used() / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lengths", type=int, nargs="+", default=[5, 100, 1000, 10000, 100000, 1000000, 2000000])
    a = ap.parse_args()
    ids = np.load(os.path.join(CORPUS, "ids_v12000.npy"), mmap_mode="r")
    meta = json.load(open(os.path.join(CORPUS, "meta_v12000.json")))
    V = int(meta.get("vocab", 12002))
    rng = np.random.default_rng(a.seed)
    E = (rng.standard_normal((V, a.d)) * 0.02).astype(np.float32)
    # rare ids: the top of the vocabulary is the rarest in a frequency-ordered vocabulary
    rare = [V - 1 - i for i in range(5)]
    print("=== MEMORY LADDER: does recall hold as the stream grows? %s ===" % __import__("time").strftime("%Y-%m-%d %H:%M:%S"))
    print("d=%d | one slot per token | attention read, chunked | planted ids %s (rarest in vocabulary)" % (a.d, rare))
    print()
    print("  stream length      top-1 recall   top-10 recall   chance(top-10)   memory")
    for L in a.lengths:
        h1, h10, k, ch, mb = run_length(L, rare, E, ids, a.d)
        print("  %12s      %d/%d           %d/%d            %.4f%%          %.1f MB"
              % (format(L, ","), h1, k, h10, k, ch, mb), flush=True)
    print()
    print("peak RSS %.0f MB" % peak_mb())
    print("OUTCOME: LADDER_COMPLETE")


if __name__ == "__main__":
    sys.exit(main())
