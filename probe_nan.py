#!/usr/bin/env python3
"""probe_nan.py - replay training from a rolling checkpoint, checking finiteness after
EVERY component (emb, each block's norm/attn/ffn, latents, final norm, head, loss),
to localize exactly where the NaN is born."""
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx
from train_ctx import sample_batch, load_corpus, MICRO_BS, ACCUM, USE_CKPT

size = "50M"
ck = torch.load(os.path.join(RUNS, "roll-50M", "step001000.pt"), map_location=DEV, weights_only=False)
torch.manual_seed(2026)
m = GlassNetCtx(5656, size).to(DEV)
m.load_state_dict(ck["model"])
m.train()
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
opt.load_state_dict(ck["opt"])
scaler = torch.amp.GradScaler("cuda"); scaler.load_state_dict(ck["scaler"])
corpus = load_corpus()
rng = np.random.default_rng(0)
# replay the EXACT same batch stream: the training loop drew (steps) batches before start;
# step index 1000 means batches 0..999 were consumed at step<1000... draw-forward to step 1001
for _ in range(1001):
    rng.choice(4)  # dummy to advance rng state? NO - need exact replay; instead re-seed stream below

# Rebuild the exact stream: training code drew seq = rng.choice(SEQ_CHOICES) once per step.
# We cannot easily replay the generator state after load, so instead: run fresh random batches
# from the step-1000 weights and watch for the first NaN in ANY component.
def check(name, t):
    if not torch.isfinite(t.float()).all():
        print("FIRST NaN at component: %s | step_probe %d" % (name, step))
        return True
    return False


start = ck["step"] + 1
for step in range(start, start + 600):
    seq = int(np.random.default_rng(step).choice([128, 256, 512, 1024]))
    x, y, mask = sample_batch(corpus["train"], seq, MICRO_BS[size][seq], np.random.default_rng(step))
    with torch.amp.autocast("cuda", dtype=torch.float16):
        h = m.emb(x)
        if check("emb", h): break
        for li, blk in enumerate(m.blocks):
            hn, _ = blk.n1(h, want_info=True)
            if check("blk%d.n1" % li, hn): break
            if blk.local:
                att, xri = blk.attention(hn, 0, None)
                if check("blk%d.local_attn_out" % li, att): break
                att = blk.proj(att)
            else:
                lat = m.w_lat(m.w_lat_norm(h)).to(torch.float16)
                if check("latents", lat): break
                att, xri = blk.attention(hn, 0, lat[0])
                if check("blk%d.global_attn_out" % li, att): break
            h = h + att
            if check("blk%d.residual_after_attn" % li, h): break
            hn2, _ = blk.n2(h, want_info=True)
            if check("blk%d.n2" % li, hn2): break
            ffn, xrf = blk.ffn(hn2)
            if check("blk%d.ffn_out" % li, ffn): break
            h = h + ffn
            if check("blk%d.residual_after_ffn" % li, h): break
        hnF, _ = m.final_norm(h, want_info=True)
        if check("final_norm", hnF): break
        logits = m.head(hnF)
        if check("logits", logits): break
        ls = F.cross_entropy(logits.reshape(-1, 5656).float(), y.reshape(-1), reduction="none")
        loss = (ls * mask.reshape(-1)).sum() / mask.sum()
        if check("loss", loss): break
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    if not torch.isfinite(torch.tensor(float(gn))):
        print("FIRST NaN in GRADIENTS at step_probe %d" % step); break
    scaler.step(opt); scaler.update()
    if step % 50 == 0:
        print("probe step %d loss %.4f gradnorm %.2f" % (step, float(loss.detach()), float(gn)))
else:
    print("NO NaN in 600 probe steps - anomaly needs the exact replayed batch stream")
