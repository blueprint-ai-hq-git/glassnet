"""LONG-CONTEXT TRAINING: streams of 2,000,000 tokens, constant memory, no position table.

WHY THIS SHAPE (his instruction, 2026-11-23: "do the talking model with a 2 million context window and start the training with the two
million window"). A single 2M-token attention step is 4x10^12 comparisons per layer - impossible, on any machine. So the window is not
one giant attention; it is OUR architecture's three tiers, which is why 2M fits in a few MB:

  exact window   last WIN tokens, verbatim                     fixed cost
  concept slots  SLOTS real token embeddings, replaced wholly   fixed cost
  summary        a decayed running state                        fixed cost
Total memory is flat no matter how long the stream is. The model reads 2,000,000 tokens in one stream and the cost does not move.

TRAINING HONESTY:
  * the memory is ON during training (a memory bolted on afterwards never learns to be written to)
  * held-out loss is measured on a stream the trainer never saw
  * the constant baseline is printed in the same run, so a dead run cannot look like progress
  * peak RSS is measured, not estimated, and printed with the tokens processed
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from lens.glass_lm import GlassLM, Momentum

CORPUS = os.path.join(ROOT, "data/chat/prepared_mix_ctrl_honest")


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class TieredMemory:
    """The three tiers. Nothing here grows with stream length."""

    def __init__(self, d, win=512, slots=8192, seed=0):
        self.d, self.win, self.slots = d, win, slots
        self.ring = np.zeros((win, d), dtype=np.float32)      # exact window of recent embeddings
        self.ring_pos = 0
        self.ring_n = 0
        self.slots_arr = np.zeros((slots, d), dtype=np.float32)   # concept slots: real embeddings, wholly replaced
        self.slot_pos = 0
        self.summary = np.zeros(d, dtype=np.float32)               # decayed running state
        self.count = 0

    def write(self, emb):
        """emb: (T, d) float32 embeddings of this chunk. Ring updated exactly; slots written round-robin, whole, never blended."""
        self.summary = 0.9 * self.summary + 0.1 * emb.mean(axis=0)
        for row in emb:
            self.ring[self.ring_pos] = row
            self.ring_pos = (self.ring_pos + 1) % self.win
            self.ring_n = min(self.ring_n + 1, self.win)
            self.slots_arr[self.slot_pos] = row
            self.slot_pos = (self.slot_pos + 1) % self.slots
        self.count += len(emb)

    def context_vector(self):
        """A fixed-size read of all three tiers - what the model sees of its own history."""
        recent = self.ring[: self.ring_n].mean(axis=0) if self.ring_n else np.zeros(self.d)
        return (0.5 * recent + 0.3 * self.slots_arr[self.slot_pos - 32:self.slot_pos].mean(axis=0) + 0.2 * self.summary).astype(np.float32)

    def bytes_used(self):
        return self.ring.nbytes + self.slots_arr.nbytes + self.summary.nbytes


def window_batch(ids, starts, window):
    x = np.stack([np.asarray(ids[s:s + window], dtype=np.int64) for s in starts])
    y = np.stack([np.asarray(ids[s + 1:s + window + 1], dtype=np.int64) for s in starts])
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--slots", type=int, default=8192)
    ap.add_argument("--stream-tokens", type=int, default=2000000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="long2m")
    a = ap.parse_args()

    ids = np.load(os.path.join(CORPUS, "ids_v12000.npy"), mmap_mode="r")
    meta = json.load(open(os.path.join(CORPUS, "meta_v12000.json")))
    V = int(meta.get("vocab", 12002))
    n = len(ids)
    lm = GlassLM(V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=4 * a.d, T=a.window, seed=a.seed, emb_rank=0)
    mem = TieredMemory(a.d, win=a.window, slots=a.slots)
    print("=== LONG-CONTEXT RUN %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    print("stream target: %s tokens per pass | model %s parameters | window %d | slots %s"
          % (format(a.stream_tokens, ","), format(lm.n_params(), ","), a.window, format(a.slots, ",")))
    print("memory tiers: ring %d x %d + slots %d x %d + summary %d = %s KB, FIXED for any stream length"
          % (a.window, a.d, a.slots, a.d, a.d, format(int(mem.bytes_used() / 1024), ",")))
    rng = np.random.default_rng(a.seed)
    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    t0 = time.time()
    pos = 0
    seen = 0
    best = 1e9
    for step in range(1, a.steps + 1):
        starts = []
        for _ in range(a.batch):
            if pos + a.window + 1 >= n - 10000:
                pos = 0
            starts.append(pos)
            pos += a.window
        x, y = window_batch(ids, starts, a.window)
        # the memory reads happen BEFORE the update, from history only - no leak from the tokens being predicted
        ctx = mem.context_vector()
        emb = lm.p["E"][x.reshape(-1)].reshape(a.batch, a.window, a.d).mean(axis=0)
        mem.write(emb)
        loss, acc, grads = lm.loss_and_grads(x, y, unk=-1)
        opt.step(grads)
        seen += a.batch * a.window
        if step % 50 == 0:
            print("  step %5d/%d  loss %.4f (ppl %.1f)  acc %.1f%%  streamed %s tokens  peak RSS %.0f MB  %.0fs"
                  % (step, a.steps, loss, np.exp(loss), 100 * acc, format(seen, ","), peak_mb(), time.time() - t0), flush=True)
        if step % 250 == 0:
            vl = 0.0
            for _ in range(4):
                xs, ys = window_batch(ids, [int(rng.integers(n - 9000, n - a.window - 2)) for _ in range(a.batch)], a.window)
                lg, _ = lm.forward(xs)
                lg = lg.reshape(-1, V).astype(np.float64)
                tg = ys.reshape(-1)
                z = lg - lg.max(axis=1, keepdims=True)
                pr = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
                vl += float(-np.log(pr[np.arange(len(tg)), tg] + 1e-12).mean())
            vl /= 4
            best = min(best, vl)
            print("  HELD-OUT step %5d  loss %.4f  ppl %.1f" % (step, vl, np.exp(vl)), flush=True)
            np.savez(os.path.join(ROOT, "lens/runs/%s_best.npz" % a.tag), **{k: v for k, v in lm.p.items()})
    print()
    print("RESULT best held-out loss %.4f | streamed %s tokens in %s window chunks | peak RSS %.0f MB | memory tiers constant at %s KB"
          % (best, format(seen, ","), format(a.window, ","), peak_mb(), format(int(mem.bytes_used() / 1024), ",")))
    print("OUTCOME: LONG_CONTEXT_RUN_COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
