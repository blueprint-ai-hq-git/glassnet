"""twin_k_norm_probe.py - 2026-12-28: why does widening k at inference hurt the 100M glass ckpt?

CPU-only, read-only inference probe on lens/runs/roll-CLEAN-100M/best.pt (GlassLayer, k=1024
in training, best_val 4.12109 @ step 11749). Same held-out val batch as twin_k_sweep.py
(test split, seq 512, bs 4, seed 1 = 2048 positions).

GlassLayer.forward: u[ids] = sigmoid(g_scale*vals)*vals; y = W2(u) with NO normalisation.
So raising k adds features AND raises the output magnitude. This probe separates the two:
  raw         : k as-is (reproduces TWIN-K-SWEEP.json rows)
  match_norm  : k as-is, then per-token L2 of u rescaled to the L2 of the k=1024 top-k u
                (same direction, matched magnitude) - i.e. only the k=1024 subset decides scale
If match_norm recovers CE towards k=1024, the damage is a magnitude shift and a retrained
k=2048 arm needs normalisation; if not, extra features themselves add harmful signal.

Writes lens/runs/TWIN-K-NORM-PROBE.json.
"""
import json
import os
import sys
import types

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
K_BASE = 1024
KS = [1024, 1536, 2048]
MODES = ["raw", "match_norm"]


def fwd_factory(ffn, mode):
    def forward(self, x, ablate=None):
        pre = self.W1(x)
        k = min(self.k, pre.shape[-1])
        vals, ids = pre.topk(k, dim=-1)
        gate = torch.sigmoid(self.g_scale * vals)
        active = gate * vals
        u = torch.zeros_like(pre)
        u.scatter_(-1, ids, active)
        if mode == "match_norm" and k > K_BASE:
            v0, i0 = pre.topk(K_BASE, dim=-1)
            u0 = torch.zeros_like(pre)
            u0.scatter_(-1, i0, torch.sigmoid(self.g_scale * v0) * v0)
            n0 = torch.linalg.norm(u0, dim=-1, keepdim=True) + 1e-9
            nk = torch.linalg.norm(u, dim=-1, keepdim=True) + 1e-9
            u = u * (n0 / nk)
        return self.W2(u), None
    return forward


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
        for mode in MODES:
            for k in KS:
                if mode == "match_norm" and k == K_BASE:
                    continue
                for blk in m.blocks:
                    blk.ffn.k = int(k)
                    blk.ffn.forward = types.MethodType(fwd_factory(blk.ffn, mode), blk.ffn)
                # clear the per-instance forward override before next iteration
                logits, _ = m.forward_train(x)
                ls = F.cross_entropy(logits.reshape(-1, VOCAB).float(), y.reshape(-1),
                                     reduction="none")
                ce = ((ls * mask.reshape(-1)).sum() / denom).item()
                acc = (((logits.argmax(-1) == y) & mask.bool()).sum().item() / denom).item()
                row = {"mode": mode, "k": k, "val_ce": round(ce, 4), "val_acc": round(acc, 4)}
                out["rows"].append(row)
                print(row, flush=True)
                for blk in m.blocks:
                    del blk.ffn.forward          # restore class method
    with open(os.path.join(RUNS, "TWIN-K-NORM-PROBE.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", os.path.join(RUNS, "TWIN-K-NORM-PROBE.json"))


if __name__ == "__main__":
    main()
