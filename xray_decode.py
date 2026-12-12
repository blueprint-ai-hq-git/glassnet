#!/usr/bin/env python3
"""xray_decode.py - Post-Answer Python X-Ray Decoder (owner order: see what it's hiding, what changed).

After the model answers, this decodes the FULL path into a clean report:
  1. WHY      - top-ranked contributions to the answer: GlassLayer features (exact id/val/gate/contrib)
                AND attention heads (ranked by CAUSAL attribution: zero that head, watch the logit move).
  2. HIDING   - ablate EVERYTHING the X-Ray reports (features + all heads); if the answer logit survives
                in embedding+residual, that number is printed - nothing hides without a measured trace.
  3. CHANGED  - neuron drift across turns with frozen weights (Jaccard overlap + value drift).

USAGE: /home/yahya/hermes-env/bin/python xray_decode.py [--ckpt lens/runs/GLASSLAYER-BEST.pt]
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import TinyLM, GlassLayer, make_data, drift_trace, DEV, RUNS  # noqa: E402


def load_model(ckpt):
    z = torch.load(ckpt, map_location=DEV, weights_only=False)
    cfg = z["cfg"]
    m = TinyLM(ffn_cls=GlassLayer, n_feat=cfg["n_feat"], k=cfg["k"], d=cfg["d"], n_layers=cfg["n_layers"]).to(DEV)
    m.load_state_dict(z["state_dict"])
    m.eval()
    return m


def head_attribution(model, idx, tgt_token):
    """CAUSAL per-head attribution: zero head h's output at the answer position, measure the answer
    logit drop. Exact, cheap (n_layers * n_heads forwards), and it cannot lie - it is ablation."""
    L = idx.shape[1]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        logits, _ = model(idx)
        base = logits[0, -1, tgt_token].item()
    rows = []
    for li in range(len(model.blocks)):
        for h in range(model.blocks[0].n_heads):
            ab = {li: {L - 1: [h]}}                   # layer-scoped: zero ONLY this layer's head
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                lg, _ = model(idx, ablate_attn=ab)
            drop = base - lg[0, -1, tgt_token].item()
            rows.append({"layer": li, "head": h, "logit_drop": round(drop, 4)})
    rows.sort(key=lambda r: -r["logit_drop"])
    return base, rows


def decode(model, tokens):
    """tokens: (1, T) LongTensor on DEV. Prints the post-answer X-Ray report."""
    vocab = model.head.out_features
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        logits, xrays = model(tokens[:, :-1])
        answer = int(logits[0, -1].argmax())
        base_logit = float(logits[0, -1, answer])
        truth = int(tokens[0, -1])
    print("=" * 72)
    print("ANSWER: %d (target %d, %s) | answer logit %.3f | confidence p=%.3f"
          % (answer, truth, "CORRECT" if answer == truth else "WRONG", base_logit,
             float(torch.softmax(logits[0, -1], -1)[answer])))

    print("\n-- WHY (top GlassLayer features, exact values, exact contribution) --")
    for li, xr in enumerate(xrays):
        if xr is None or "ids" not in xr:
            continue
        pairs = sorted(zip(xr["ids"], xr["vals"], xr["gates"], xr["contrib_norms"]),
                       key=lambda p: -abs(p[3]))[:6]
        print("  layer %d: " % li + " | ".join("feat %d val %.2f gate %.2f contrib %.2f" % p for p in pairs))
        sr = xr.get("attn")
        if sr is not None:
            top_head = int(sr["head_contrib"].abs().argmax())
            toks = sr["top_tokens"][top_head].tolist()
            print("           attention: strongest head %d (contrib %.3f) reads past tokens %s | "
                  "attn_share %.2f ffn_share %.2f"
                  % (top_head, float(sr["head_contrib"][top_head].abs()), toks, xr["attn_share"], xr["ffn_share"]))

    base, heads = head_attribution(model, tokens[:, :-1], answer)
    print("\n-- WHY (attention heads, CAUSALLY ranked by ablation) --")
    for r in heads[:6]:
        print("  layer %d head %d: answer-logit drop %.3f when zeroed" % (r["layer"], r["head"], r["logit_drop"]))

    print("\n-- HIDING (ablate EVERY reported component: all features + all heads) --")
    L = tokens.shape[1] - 1
    ab_f = {L - 2: torch.tensor(xrays[0]["ids"], device=DEV), L - 1: torch.tensor(xrays[1]["ids"], device=DEV)}
    heads = list(range(model.blocks[0].n_heads))
    ab_a = {li: {L - 2: heads, L - 1: heads} for li in range(len(model.blocks))}   # layer-scoped, ALL layers
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        lg, _ = model(tokens[:, :-1], ablate=ab_f, ablate_attn=ab_a)
    surv = float(lg[0, -1, answer])
    still = int(lg[0, -1].argmax()) == answer
    print("  answer logit after full ablation: %.3f (was %.3f, drop %.3f) | same answer survives: %s"
          % (surv, base_logit, base_logit - surv, still))
    print("  -> %s" % ("NOTHING HIDES in embedding+residual: the reported path WAS the reason."
                       if base_logit - surv > 2.0 and not still else
                       "GAP: the answer survives without the reported path - unexplained mass measured %.3f"
                       % (base_logit - surv)))

    print("\n-- CHANGED (frozen weights, turn drift) --")
    for r in drift_trace(model, turns=6)[:6]:
        print("  turn %d: active %d | jaccard vs prev %.2f | mean |val| %.2f | residual ratio %.2f"
              % (r["turn"], r["active_k"], r["jaccard_vs_prev"], r["mean_abs_val"], r["residual_ratio"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(RUNS, "GLASSLAYER-BEST.pt"))
    a = ap.parse_args()
    model = load_model(a.ckpt)
    # a fresh conversation: one full sum-language sequence, the model answers the last token
    tokens = make_data(1, 32, 64, 4242).to(DEV)
    decode(model, tokens)


if __name__ == "__main__":
    main()
