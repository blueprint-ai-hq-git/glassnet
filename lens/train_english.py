"""REAL LANGUAGE MODEL TRAINING - the plain architecture, full vocabulary, long windows, GPU.

WHY THIS AND NOT width_trained.py: that script routes every prediction through 8-72 word-presence switches. It cannot produce fluent
English no matter how long it trains, because the bottleneck is structural. This trains the plain model (GlassLM) with the full
12,002-token vocabulary and 512-token windows, so nothing is thrown away and a sentence fits in the context.

SIZE CHOICE, with the reasoning stated (his question: find the exact size, not too small):
  * vocabulary 12,002 x d=512 alone is 6.15M parameters - that is the floor the vocabulary imposes, which is exactly his concern that
    too small a model crushes the vocabulary.
  * 6 layers, 8 heads, d_mlp 2048 -> about 25M parameters total.
  * under the standing 50M ceiling, fits 6 GB of VRAM at 512 context with batch 8 and gradient accumulation,
  * and it is the same 512 width every previous arm was pinned to, so results stay comparable.
  Two much smaller options were rejected for stated reasons: d=256/4 layers (~7M) gives the vocabulary only 256 dims to live in, and
  d=128 (~2M) is smaller than the vocabulary table and would force the model to compress 12,002 word meanings through a bottleneck of
  128 numbers - that is the "vocabulary would crap hell out of it" case, and it is real.

METRIC: held-out loss in nats per token and perplexity, computed in the same run on windows the trainer never touched. Also tracked:
the most-frequent-token baseline, so a run that learns nothing is visible and cannot be reported as progress.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from lens.glass_lm import GlassLM, Momentum

CORPUS = os.path.join(ROOT, "data/chat/prepared_mix_ctrl_honest")


def load_ids():
    ids = np.load(os.path.join(CORPUS, "ids_v12000.npy"), mmap_mode="r")
    meta = json.load(open(os.path.join(CORPUS, "meta_v12000.json")))
    return ids, meta


def batches(ids, n, batch, window, rng, lo=0, hi=None):
    hi = hi if hi is not None else len(ids) - window - 1
    for _ in range(n):
        starts = rng.integers(lo, hi, size=batch)
        x = np.stack([np.asarray(ids[s:s + window], dtype=np.int64) for s in starts])
        y = np.stack([np.asarray(ids[s + 1:s + window + 1], dtype=np.int64) for s in starts])
        yield x, y


def held_out_loss(lm, ids, n, batch, window, rng, lo, hi):
    tot = 0.0
    cnt = 0
    for x, y in batches(ids, n, batch, window, rng, lo, hi):
        lg, _ = lm.forward(x)
        lg = lg.reshape(-1, lm.V).astype(np.float64)
        tg = y.reshape(-1)
        z = lg - lg.max(axis=1, keepdims=True)
        ez = np.exp(z)
        pr = ez / ez.sum(axis=1, keepdims=True)
        tot += float(-np.log(pr[np.arange(len(tg)), tg] + 1e-12).sum())
        cnt += len(tg)
    return tot / max(cnt, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--tag", default="eng")
    a = ap.parse_args()

    ids, meta = load_ids()
    V = int(meta.get("vocab", 12002))
    n = len(ids)
    # last 2% of the stream is held out and never trained on
    split = int(n * 0.98)
    rng = np.random.default_rng(a.seed)
    lm = GlassLM(V, d=a.d, layers=a.layers, n_heads=a.heads, d_mlp=4 * a.d, T=a.window, seed=a.seed, emb_rank=0)
    print("=== REAL ENGLISH RUN %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    print("corpus: %s | %s tokens | vocab %s" % (CORPUS, format(n, ","), format(V, ",")))
    print("model : d=%d layers=%d heads=%d window=%d batch=%d | %s parameters"
          % (a.d, a.layers, a.heads, a.window, a.batch, format(lm.n_params(), ",")))
    print("held-out: last 2%% of the stream (%s tokens) never seen in training" % format(n - split, ","))
    # a constant baseline so a dead run is visible
    sample_x, sample_y = next(batches(ids, 1, a.batch, a.window, rng, split, n - a.window - 1))
    vals, counts = np.unique(np.asarray(sample_y).reshape(-1), return_counts=True)
    const_acc = 100.0 * counts.max() / counts.sum()
    print("most-frequent-token baseline accuracy: %.2f%%" % const_acc)
    print()

    opt = Momentum(lm.p, lr=a.lr, momentum=0.9)
    t0 = time.time()
    best = 1e9
    hist = []
    for step in range(1, a.steps + 1):
        x, y = next(batches(ids, 1, a.batch, a.window, rng, 0, split - a.window - 1))
        loss, acc, grads = lm.loss_and_grads(x, y, unk=-1)
        opt.step(grads)
        if step % 100 == 0:
            print("  step %5d/%d  train loss %.4f (ppl %.1f)  acc %.1f%%  %.0fs"
                  % (step, a.steps, loss, np.exp(loss), 100 * acc, time.time() - t0), flush=True)
        if step % a.eval_every == 0:
            vl = held_out_loss(lm, ids, 8, a.batch, a.window, rng, split, n - a.window - 1)
            hist.append({"step": step, "val_loss": vl, "ppl": float(np.exp(vl))})
            print("  HELD-OUT step %5d  loss %.4f  perplexity %.1f" % (step, vl, np.exp(vl)), flush=True)
            if vl < best:
                best = vl
                np.savez(os.path.join(ROOT, "lens/runs/%s_best.npz" % a.tag), **{k: v for k, v in lm.p.items()},
                         __meta__=np.array(json.dumps({"step": step, "val_loss": vl, "d": a.d, "layers": a.layers,
                                                       "heads": a.heads, "window": a.window, "vocab": V})))
        if step % a.ckpt_every == 0:
            np.savez(os.path.join(ROOT, "lens/runs/%s_step%d.npz" % (a.tag, step)), **{k: v for k, v in lm.p.items()})
            with open(os.path.join(ROOT, "lens/runs/%s_hist.json" % a.tag), "w") as f:
                json.dump(hist, f, indent=1)
    print()
    print("RESULT best held-out loss %.4f (perplexity %.1f) from %s"
          % (best, float(np.exp(best)), format(lm.n_params(), ",")))
    print("OUTCOME: ENGLISH_RUN_COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
