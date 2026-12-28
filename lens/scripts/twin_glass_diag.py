"""twin_glass_diag.py - 2026-12-28: WHY does the GlassLayer cost 0.54 CE on the 100M chat line?

CPU-only, read-only diagnostic on the two finished 100M chat checkpoints:
  glass : lens/runs/roll-CLEAN-100M/best.pt  (GlassLayer, top-k=1024 of f=6144, step 11749, best_val 4.12109)
  twin  : lens/runs/roll-TWIN-100M/best.pt   (PlainFFN, dense GELU,   step 11999, best_val 3.58075)

Both are fed the SAME first held-out val batch the trainer's val loop uses
(sample_batch(corpus["test"], seq=512, bs=4, seed 1) -> 2048 token positions).

For every FFN layer, per token, a feature's contribution to the output is
    c_i = |activation_i| * ||W2[:, i]||   (contribution norm it sends to the residual stream)
Measured on the same 2048 tokens:
  - unique features with c_i > 1e-4 anywhere in the batch (of 6144) - how much of the table is ever used
  - participation ratio  PR = (sum c)^2 / sum(c^2)   (effective number of contributing features)
  - n90 = smallest number of top features holding 90% of sum(c)
  - glass only: g_scale (learned gate scalar), mean gate, mean |activation| of the k active features
  - twin only: same contribution stats over the dense GELU (dense = all 6144 fire)

Writes lens/runs/TWIN-GLASS-DIAG.json. Not an arm, no training, no GPU.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJ)
os.environ.setdefault("GLASSNET_PLAIN_FFN", "0")
from glassnet_ctx import GlassNetCtx, CONFIGS  # noqa: E402
from train_ctx import load_corpus, sample_batch  # noqa: E402

RUNS = os.path.join(PROJ, "lens", "runs")
VOCAB = 5656
SEQ, BS, SEED = 512, 4, 1


def contrib_stats(c):
    """c: (N, F) per-token contribution norms (>=0). Returns dict of effective-dimension stats."""
    c = c.float()
    s = c.sum(-1)                                    # (N,)
    s2 = (c * c).sum(-1)
    pr = (s * s / (s2 + 1e-12)).mean().item()
    cs, _ = torch.sort(c, dim=-1, descending=True)
    cum = torch.cumsum(cs, dim=-1)
    tot = cum[:, -1:] + 1e-12
    n90 = (cum < 0.90 * tot).sum(-1).float().mean().item() + 1.0
    used = (c > 1e-4).any(0).sum().item()
    return {"pr_mean": round(pr, 1), "n90_mean": round(float(n90), 1),
            "features_used_batch": int(used), "of_features": int(c.shape[-1])}


def run(model, x, mode):
    # capture each FFN's input (pre-FFN normalised hidden) via a forward hook
    cap = {}

    def mk(li):
        def hook(mod, inp, out):
            cap[li] = inp[0].detach().float()
        return hook

    hs = [b.ffn.register_forward_hook(mk(i)) for i, b in enumerate(model.blocks)]
    with torch.no_grad():
        model.forward_train(x)
    for h in hs:
        h.remove()

    rows = []
    for li, blk in enumerate(model.blocks):
        h = cap[li].reshape(-1, blk.ffn.d)        # (N, d)
        f = blk.ffn
        if mode == "glass":
            pre = F.linear(h, f.W1.weight, f.W1.bias)
            vals, ids = pre.topk(f.k, dim=-1)
            gate = torch.sigmoid(f.g_scale * vals)
            act = gate * vals
            cn = torch.linalg.norm(f.W2.weight, dim=0)       # (F,)
            c = torch.zeros_like(pre)
            c.scatter_(-1, ids, act.abs() * cn[ids])
            st = contrib_stats(c)
            st.update({"layer": li, "g_scale": round(float(f.g_scale), 4),
                       "gate_mean_active": round(float(gate.mean()), 4),
                       "abs_act_mean_active": round(float(act.abs().mean()), 4),
                       "topk": int(f.k), "f": int(f.n_feat)})
        else:
            act = F.gelu(F.linear(h, f.W1.weight, f.W1.bias))
            cn = torch.linalg.norm(f.W2.weight, dim=0)
            c = act.abs() * cn
            st = contrib_stats(c)
            st.update({"layer": li, "abs_act_mean": round(float(act.abs().mean()), 4),
                       "f": int(f.n_feat)})
        rows.append(st)
    return rows


def main():
    corpus = load_corpus()
    x, y, mask = sample_batch(corpus["test"], SEQ, BS, np.random.default_rng(SEED))
    x = x.cpu()                                     # CPU-only diagnostic; sample_batch puts it on DEV
    out = {"data": {"split": "test", "seq": SEQ, "bs": BS, "seed": SEED,
                    "positions": int(x.numel())}}
    for mode, ck in (("glass", "roll-CLEAN-100M/best.pt"), ("twin", "roll-TWIN-100M/best.pt")):
        os.environ["GLASSNET_PLAIN_FFN"] = "1" if mode == "twin" else "0"
        import importlib
        import glassnet_ctx as gc
        m = gc.GlassNetCtx(VOCAB, "100M")
        ckpt = torch.load(os.path.join(RUNS, ck), map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        out[mode] = {"ckpt": ck, "step": ckpt.get("step"), "best_val": ckpt.get("best_val"),
                     "layers": run(m, x, mode)}
        del m
    with open(os.path.join(RUNS, "TWIN-GLASS-DIAG.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for mode in ("glass", "twin"):
        print("==", mode, out[mode]["ckpt"], "step", out[mode]["step"])
        for r in out[mode]["layers"]:
            print("  ", r)
    print("wrote", os.path.join(RUNS, "TWIN-GLASS-DIAG.json"))


if __name__ == "__main__":
    main()
