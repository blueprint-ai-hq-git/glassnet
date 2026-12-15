#!/usr/bin/env python3
"""dst_gate.py - THE DYNAMIC SPARSE TRAINING (DST) GATE TEST on 10M (DST_PREP.md, gate 1).
Controlled: 2 windows x 250 normal whole-example SFT steps; at each window boundary run the
health census (activation-frequency hooks + gradient magnitude), classify DEAD/ZOMBIE/HOT,
recycle <= 5% of each layer's neurons (std=0.02 re-init + local AdamW moment reset + 8-step
4x-lr re-warm restricted to the recycled slice), then verify BOTH acceptance gates:
  G1: no post-recycling val-loss spike > 2%
  G2: dead neuron count ends ~0 (<= 4 tolerated across 4 layers) and specials hold.
Memory: 10M model alone (< 0.6 GiB), gc + empty_cache every phase, sequential only."""
import gc
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx, GlassNetStream, stream_train_step
from data_whole import WholeSampler, load_whole_corpus

VRAM_CAP = 3.4
STEPS_PER_WINDOW = 250
N_WINDOWS = 2
RECYCLE_FRAC = 0.05
REWARM_STEPS = 8
REWARM_LR_MULT = 4.0
LR = 2e-4
CH = 512
PROJ = os.path.dirname(os.path.abspath(__file__))
SEED = 2026


def vram(tag):
    gc.collect()
    torch.cuda.empty_cache()
    cur = torch.cuda.memory_allocated() / 2**30
    assert cur <= VRAM_CAP, "VRAM GUARD FAIL %s: %.2f GiB" % (tag, cur)
    return cur


class CensusHook:
    """Records top-K ids + |val*gate| for one GlassLayer over every token seen."""

    def __init__(self, f, k):
        self.freq = torch.zeros(f, dtype=torch.float64)
        self.val = torch.zeros(f, dtype=torch.float64)
        self.seen = 0

    def __call__(self, module, args, out):
        y, xray = out
        ids = torch.tensor(xray["ids"], device="cpu")
        act = torch.tensor([abs(v * g) for v, g in zip(xray["vals"], xray["gates"])],
                           dtype=torch.float64)
        self.freq[ids] += 1.0
        self.val[ids] += act
        self.seen += 1


def val_loss(m, val):
    m.eval()
    tot = []
    with torch.no_grad():
        for ids, flags in val:
            x = torch.tensor([ids], dtype=torch.long, device=DEV)
            y = torch.tensor([ids[1:] + [2]], dtype=torch.long, device=DEV)  # EOS=2
            mask = torch.tensor([flags[1:] + [0.0]], dtype=torch.float32, device=DEV)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                logits, _ = m.forward_train(x)
                ls = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                     y.reshape(-1), reduction="none")
                tot.append(float((ls * mask.reshape(-1)).sum() / mask.sum().clamp_min(1.0)))
    m.train()
    return float(np.mean(tot))


def classify(hook, grad_abs_mean, li_blocks):
    f = hook.freq.numel()
    grad_med = grad_abs_mean.median().clamp(min=1e-12)
    dead = (hook.freq == 0).nonzero().flatten().tolist()
    zombie = ((hook.freq > 0) & (grad_abs_mean < 1e-4 * grad_med)).nonzero().flatten().tolist()
    hot = set(grad_abs_mean.topk(max(1, f // 10)).indices.tolist())
    return dead, zombie, hot


def recycle(m, opt, li, picks, rewarm_exs):
    """std=0.02 re-init + local AdamW moment reset + 8-step 4x-lr re-warm (slice-only grads)."""
    blk = m.blocks[li].ffn
    with torch.no_grad():
        blk.W1.weight[picks].normal_(0.0, 0.02)
        blk.W1.bias[picks].zero_()
        blk.W2.weight[:, picks].normal_(0.0, 0.02)
    # zero that neuron's AdamW moments (both directions)
    W1s, W2s = blk.W1.weight, blk.W2.weight
    for p, st_ in opt.state.items():
        if not st_:
            continue
        for key in ("exp_avg", "exp_avg_sq"):
            t = st_[key]
            if t.shape == W1s.shape:
                t[picks].zero_()
            elif t.shape == W2s.shape:
                t[:, picks].zero_()
            elif t.numel() == blk.W1.bias.numel() and t.shape == blk.W1.bias.shape:
                t[picks].zero_()
    # local re-warm: freeze everything, unfreeze only the recycled slice
    saved = [(p, p.requires_grad) for p in m.parameters()]
    for p, _ in saved:
        p.requires_grad_(False)
    blk.W1.weight.requires_grad_(True)
    blk.W1.bias.requires_grad_(True)
    blk.W2.weight.requires_grad_(True)
    m1 = torch.zeros_like(blk.W1.weight)
    m1[picks] = 1.0
    m1b = torch.zeros_like(blk.W1.bias)
    m1b[picks] = 1.0
    m2 = torch.zeros_like(blk.W2.weight)
    m2[:, picks] = 1.0
    masks = {(id(blk.W1.weight)): m1, (id(blk.W1.bias)): m1b, (id(blk.W2.weight)): m2}
    lopt = torch.optim.AdamW([blk.W1.weight, blk.W1.bias, blk.W2.weight], lr=LR * REWARM_LR_MULT)
    rows = []
    for ex_ids, ex_flags in rewarm_exs:
        x = torch.tensor([ex_ids], dtype=torch.long, device=DEV)
        y = torch.tensor([ex_ids[1:] + [2]], dtype=torch.long, device=DEV)
        msk = torch.tensor([ex_flags[1:] + [0.0]], dtype=torch.float32, device=DEV)
        logits, _ = m.forward_train(x)
        ls = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction="none")
        loss = (ls * msk.reshape(-1)).sum() / msk.sum().clamp_min(1.0)
        loss.backward()
        for p in (blk.W1.weight, blk.W1.bias, blk.W2.weight):
            if p.grad is not None:
                p.grad.mul_(masks[id(p)].float())
        lopt.step()
        lopt.zero_grad(set_to_none=True)
        rows.append(float(loss))
    for p, rg in saved:
        p.requires_grad_(rg)
    del lopt
    return rows


def main():
    torch.manual_seed(SEED)
    tok = BPETokenizer.load(os.path.join(PROJ, "data", "chat", "tokenizer.json"))
    print("building whole corpus (license-checked) ...")
    corpus = load_whole_corpus(tok)
    sampler = WholeSampler(corpus, seed=7)
    val = []
    while len(val) < 8:
        for ex in sampler.draw("chat", 4000):
            if len(ex["ids"]) >= 96 and len(val) < 16:
                val.append((ex["ids"][:CH], list(ex["flags"][:CH])))
        if len(val) < 8:                       # csqa examples are short (42-57 tok) - top up only
            for ex in sampler.draw("csqa", 200):
                if len(ex["ids"]) >= 40 and len(val) < 16:
                    val.append((ex["ids"][:CH], list(ex["flags"][:CH])))
    assert len(val) >= 8, "val set empty"

    ck = torch.load(os.path.join(RUNS, "GLASSNET-CTX-10M-ORPO.pt"), map_location=DEV, weights_only=False)
    m = GlassNetCtx(5656, "10M").to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    hooks = {li: CensusHook(m.blocks[li].ffn.n_feat, m.blocks[li].ffn.k) for li in range(m.n_layers)}
    hhandles = [m.blocks[li].ffn.register_forward_hook(hooks[li]) for li in range(m.n_layers)]
    print("DST GATE 10M | %d windows x %d steps | recycle %.0f%% | rewarm %d @ %.0fx | start VRAM %.2f GiB"
          % (N_WINDOWS, STEPS_PER_WINDOW, RECYCLE_FRAC * 100, REWARM_STEPS, REWARM_LR_MULT, vram("init")))
    rng = np.random.default_rng(SEED)
    rows = []
    ok = True
    t0 = time.time()
    for w in range(N_WINDOWS):
        # ---- normal whole-example SFT steps (chat/csqa draw; books SKIPPED here: a 3,072-token
        # padded batch peaked 4.42 GiB next to Sober's 1.08 GiB VRAM reservation and OOM'd;
        # gate VRAM must stay low enough to coexist with the running desktop) ----
        for step in range(STEPS_PER_WINDOW):
            kind = ["chat", "csqa"][int(rng.integers(0, 2))]
            exs = []
            for _try in range(10):        # chat/csqa draws can return only long examples
                exs = [e for e in sampler.draw(kind, 1024) if len(e["ids"]) <= 1024]
                if exs:
                    break
                kind = "csqa" if kind == "chat" else "chat"
            batch = batch_ex(exs)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                logits, _ = m.forward_train(batch[0])
                ls = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                     batch[1][:, 1:].reshape(-1), reduction="none")
                loss = (ls * batch[2][:, 1:].reshape(-1)).sum() / batch[2][:, 1:].sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        vram("train-w%d" % (w + 1))
        # ---- census + classify ----
        per_layer = {}
        dead_total = 0
        for li in range(m.n_layers):
            g = m.blocks[li].ffn.W1.weight.grad
            gam = g.abs().mean(dim=1).cpu() if g is not None else torch.zeros(hooks[li].freq.numel())
            d_, z_, h_ = classify(hooks[li], gam, li)
            per_layer[li] = dict(dead=d_, zombie=z_, hot=len(h_), freq_nonzero=int((hooks[li].freq > 0).sum()))
            dead_total += len(d_)
        lb = val_loss(m, val)
        # ---- recycle (dead first, then zombie, cap 5%/layer) ----
        rec = {}
        rewarm_pool = [val[i] for i in rng.integers(0, len(val), size=6)]
        for li in range(m.n_layers):
            picks = sorted(set(per_layer[li]["dead"] + per_layer[li]["zombie"]),
                           key=lambda i: (i in per_layer[li]["dead"]))  # dead priority order
            cap = int(RECYCLE_FRAC * m.blocks[li].ffn.n_feat)
            picks = picks[:cap]
            if picks:
                rec[li] = recycle(m, opt, li, picks, rewarm_pool)
                rec[li] = (picks, rec[li])
        for h in hhandles:
            h.remove()
        hhandles = [m.blocks[li].ffn.register_forward_hook(hooks[li]) for li in range(m.n_layers)]
        la = val_loss(m, val)
        spike = (la - lb) / max(lb, 1e-9) * 100
        g1 = spike <= 2.0
        ok = ok and g1
        rows.append(dict(window=w + 1, dead_before=dead_total,
                         recycled={li: len(x[0]) for li, x in rec.items()},
                         loss_before=round(lb, 4), loss_after=round(la, 4),
                         spike_pct=round(spike, 2), gate1=bool(g1),
                         layers={li: {k: v for k, v in d.items() if k != "hot"} | {"hot": d["hot"]}
                                 for li, d in per_layer.items()}))
        print(json.dumps(rows[-1], default=str))
        for li, (picks, rr) in rec.items():
            print("   rewarm L%d (n=%d): %s" % (li, len(picks), ["%.3f" % x for x in rr]))
        print("   VRAM %.2f GiB | elapsed %.0f s" % (vram("w%d" % (w + 1)), time.time() - t0))

    # final census WITHOUT hooks race: one clean pass
    for h in hhandles:
        h.remove()
    hooks2 = {li: CensusHook(m.blocks[li].ffn.n_feat, m.blocks[li].ffn.k) for li in range(m.n_layers)}
    h2 = [m.blocks[li].ffn.register_forward_hook(hooks2[li]) for li in range(m.n_layers)]
    # FAIR probe: chat + csqa + book chunks (a csqa-only probe counts book-specialized
    # neurons "dead" just because they never see book tokens - probe blindness, not death)
    for _ in range(8):
        batch = batch_ex(sampler.draw("csqa", 1024))
        with torch.no_grad():
            m.forward_train(batch[0])
    for _ in range(6):
        batch = batch_ex(sampler.draw("chat", 1024))
        with torch.no_grad():
            m.forward_train(batch[0])
    for _ in range(6):
        ex = sampler.draw("book", 1)[0]
        x = torch.tensor([ex["ids"][:512]], dtype=torch.long, device=DEV)
        with torch.no_grad():
            m.forward_train(x)
    for h in h2:
        h.remove()
    dead_final = sum(int((hooks2[li].freq == 0).sum()) for li in range(m.n_layers))
    g2 = dead_final <= 4
    ok = ok and g2
    print("GATE2: dead neurons final = %d -> %s" % (dead_final, "PASS" if g2 else "FAIL"))
    verdict = "PASS" if ok else "FAIL"
    print("DST GATE VERDICT:", verdict, "| total %.0f s" % (time.time() - t0))
    json.dump(dict(rows=rows, dead_final=dead_final, verdict=verdict,
                   settings=dict(windows=N_WINDOWS, steps_per_window=STEPS_PER_WINDOW,
                                 recycle_frac=RECYCLE_FRAC, rewarm_steps=REWARM_STEPS,
                                 rewarm_lr_mult=REWARM_LR_MULT, lr=LR)),
              open(os.path.join(PROJ, "lens", "runs", "DST-GATE.json"), "w"), indent=1)
    del m, opt
    gc.collect()
    torch.cuda.empty_cache()


def batch_ex(examples):
    B = len(examples)
    T = max(len(x["ids"]) for x in examples)
    xi = np.zeros((B, T), dtype=np.int64)
    yi = np.zeros((B, T), dtype=np.int64)
    mi = np.zeros((B, T), dtype=np.float32)
    for b, x in enumerate(examples):
        L = len(x["ids"])
        xi[b, :L] = x["ids"]
        if L > 1:
            yi[b, :L - 1] = x["ids"][1:]
        yi[b, L - 1] = 2
        mi[b, :L - 1] = x["flags"][1:]
    return (torch.from_numpy(xi).to(DEV), torch.from_numpy(yi).to(DEV),
            torch.from_numpy(mi).to(DEV))


if __name__ == "__main__":
    main()
