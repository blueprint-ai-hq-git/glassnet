"""twin_k_sweep.py - 2026-12-28: does the top-k=1024 cap alone explain the 0.54 CE gap?

CPU-only, read-only inference probe on lens/runs/roll-CLEAN-100M/best.pt (GlassLayer, 8 layers,
f=6144, trained with k=1024, best_val 4.12109 at step 11749). No training, no weight edits.

For k in {1024, 1536, 2048, 3072, 6144} (6144 = dense, every feature) set ffn.k at inference
on the SAME held-out val batch the trainer's val loop uses
(test split, seq 512, bs 4, seed 1 = 2048 positions) and measure masked CE + accuracy.
k=1024 must reproduce the checkpoint's best_val - that is the sanity check.
This tells us whether the cost sits at the arithmetic cap at inference, or is baked into weights.

Writes lens/runs/TWIN-K-SWEEP.json.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJ)
os.environ["GLASSNET_PLAIN_FFN"] = "0"
from glassnet_ctx import GlassNetCtx  # noqa: E402
from train_ctx import load_corpus, sample_batch  # noqa: E402

RUNS = os.path.join(PROJ, "lens", "runs")
VOCAB, SEQ, BS, SEED = 5656, 512, 4, 1
KS = [1024, 2048, 6144]


def main():
    corpus = load_corpus()
    x, y, mask = sample_batch(corpus["test"], SEQ, BS, np.random.default_rng(SEED))
    x, y, mask = x.cpu(), y.cpu(), mask.cpu().float()
    m = GlassNetCtx(VOCAB, "100M")
    ckpt = torch.load(os.path.join(RUNS, "roll-CLEAN-100M", "best.pt"),
                      map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict") or ckpt.get("model")
    m.load_state_dict(sd)
    m.eval()
    out = {"ckpt": "roll-CLEAN-100M/best.pt", "step": ckpt.get("step"),
           "ckpt_best_val": ckpt.get("best_val"),
           "data": {"split": "test", "seq": SEQ, "bs": BS, "seed": SEED,
                    "positions": int(x.numel())}, "rows": []}
    denom = mask.sum()
    with torch.no_grad():
        for k in KS:
            for blk in m.blocks:
                blk.ffn.k = int(k)
            logits, _ = m.forward_train(x)
            ls = F.cross_entropy(logits.reshape(-1, VOCAB).float(), y.reshape(-1),
                                 reduction="none")
            ce = ((ls * mask.reshape(-1)).sum() / denom).item()
            acc = (((logits.argmax(-1) == y) & mask.bool()).sum().item() / denom).item()
            row = {"k": k, "val_ce": round(ce, 4), "val_acc": round(acc, 4)}
            out["rows"].append(row)
            print(row, flush=True)
    with open(os.path.join(RUNS, "TWIN-K-SWEEP.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", os.path.join(RUNS, "TWIN-K-SWEEP.json"))


if __name__ == "__main__":
    main()
