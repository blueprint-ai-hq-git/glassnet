#!/usr/bin/env python3
"""night_checks.py - 3 quick READ-ONLY diagnostics on tonight's b08 (user night order).
All probes torch.no_grad(), outside all losses; VRAM guarded <=3.8 GiB with cache clears.
Honest scope notes: (1) xray_decode.py targets v1 ctx models - for v2 the router/gate
X-Ray is read from forward hooks here; (2) the 1,024 B/token latent-bank N/S check needs
the bank, which v2 Part-D does not wire yet - Test 2 measures ROUTING necessity/sufficiency
(causal counterfactuals on expert gates) instead and says so."""
import gc
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import DEV, RUNS
from offload_train import build_b08, expert_param_iter
from bpe import BPETokenizer

CKPT_DIR = os.path.join(RUNS, "distill-b08-s1")
OUT = {"night": time.strftime("%Y-%m-%d %H:%M")}
tok = BPETokenizer.load("data/chat/tokenizer.json")


def guard():
    a = torch.cuda.memory_allocated() / 2**30
    assert a <= 3.8, "VRAM GUARD %.2f" % a
    return a


def load_b08():
    m, cfg = build_b08(vocab=5656)
    ck_path = os.path.join(CKPT_DIR, "latest.pt")
    for pool in m.experts:                 # offload first (stages fp16 host, casts biases)
        for e in pool:
            e.evict()
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)   # 3.3 GB stays off the GPU
        m.load_state_dict(ck["shared"], strict=False)
        masters = {tuple(int(x) if x.isdigit() else x for x in k.split("|")): v
                   for k, v in ck["masters"].items()}
        ck_step = ck["step"]
        del ck
        for (li, ei, tag), _ in expert_param_iter(m):
            if tag not in ("w1", "w2"):
                continue                    # weights only - biases must not hijack host slots
            e = m.experts[li][ei]
            keys = e.keys()
            e.offload.host[keys[0 if tag == "w1" else 1]] = \
                masters[(li, ei, tag)].to("cpu", dtype=torch.float16).pin_memory()
        OUT["loaded_step"] = ck_step
        print("loaded checkpoint step", ck_step)
    else:
        OUT["loaded_step"] = None
        print("NO CHECKPOINT - fresh-init b08 (honest)")
    m.eval()   # read-only: disable checkpoint-recompute path
    return m, cfg


def csqa_prompt():
    """First item of the CSQA VALIDATION split (real eval prompt, MIT-verified data)."""
    import pyarrow.parquet as pq
    tbl = pq.read_table("data/csqa/validation-00000-of-00001.parquet").to_pylist()
    r = tbl[0]
    ch = r["choices"]
    lines = "\n".join("%s. %s" % (l, t) for l, t in zip(ch["label"], ch["text"]))
    return "%s\n%s\nAnswer:" % (r["question"], lines)


PROBES = {
    "fact-lookup": "The capital of France is",
    "arithmetic": "12 + 7 =",
    "csqa-eval": csqa_prompt(),
    "short-chat": "<user> hi, how are you today?<assistant>",
    "explain": "<user> Explain in one sentence what water is.<assistant>",
}
MAX_NEW = 128


def collect(m):
    """Read-only hooks: per-layer router picks + GlassLayer gate activity."""
    acts = {li: [] for li in range(m.cfg.n_layers)}
    picks = {li: [] for li in range(m.cfg.n_layers)}
    hooks = []
    for li, blk in enumerate(m.blocks):
        def hk(mod, inp, out, li=li):
            a, b = out.chunk(2, dim=-1)                  # g outputs [a || b]
            acts[li].append((a * torch.sigmoid(b) * b).detach().abs().mean(dim=(0, 1)).float().cpu())
        hooks.append(blk.g.register_forward_hook(hk))
    for li, r in enumerate(m.routers):
        def rk(mod, inp, out, li=li):
            picks[li].append(out[0].detach().cpu())     # idx (B,T,K)
        hooks.append(r.register_forward_hook(rk))
    return acts, picks, hooks


def test1(m, acts, picks):
    print("\n=== TEST 1: ROUTER DISTRIBUTION + GLASSLAYER CENSUS (read-only) ===")
    res = {}
    for name, text in PROBES.items():
        ids = torch.tensor([tok.encode(text)], device=DEV)
        with torch.no_grad():
            m.forward_train(ids)
        torch.cuda.synchronize()
    for li in range(m.cfg.n_layers):
        idx = torch.cat([p.reshape(-1) for p in picks[li]])   # flattened (P*T*K)
        flat = idx.reshape(-1)
        hist = torch.bincount(flat, minlength=m.cfg.n_experts).float()
        share = hist / hist.sum()
        p = share[share > 0]
        ent = float(-(p * p.log()).sum())
        maxent = float(np.log(m.cfg.n_experts))
        act = torch.cat(acts[li])                        # (d,)
        dead = int((act == 0).sum())
        zomb = int(((act > 0) & (act < act[act > 0].quantile(0.25))).sum()) if (act > 0).any() else 0
        hot = int((act >= act.quantile(0.9)).sum())
        top = torch.topk(act, 3).indices.tolist()
        res[li] = {"expert_share": [round(float(x), 3) for x in share],
                   "entropy": round(ent, 3), "entropy_max": round(maxent, 3),
                   "entropy_ratio": round(ent / maxent, 3), "max_expert_share": round(float(share.max()), 3),
                   "dead": dead, "zombie": zomb, "hot": hot, "top_neurons": top}
        print("layer %d | ent %.2f/%.2f (%.0f%% of max, collapse=%.0f%%) | DEAD %d ZOMBIE %d HOT %d | top %s"
              % (li, ent, maxent, 100 * ent / maxent, 100 * float(share.max()), dead, zomb, hot, top))
    OUT["test1"] = res


def test2(m):
    print("\n=== TEST 2: ROUTING NECESSITY/SUFFICIENCY (causal counterfactuals, no_grad) + LIVE REPLIES ===")
    res = {}
    ids = torch.tensor([tok.encode(PROBES["short-chat"])], device=DEV)

    def full_fwd(zero_layer=None, only_top=None):
        with torch.no_grad():
            h = m.emb(ids)
            for lj in range(m.cfg.n_layers):
                h = m.blocks[lj](h)
                ie, g, _ = m.routers[lj](h)
                if zero_layer is not None and lj == zero_layer:
                    g = torch.zeros_like(g)
                if only_top is not None and lj == only_top:
                    ie = ie[..., :1]                       # keep only each token's top expert
                    g = g[..., :1]
                h = h + m.experts_forward(m.experts[lj], h, ie, g)
            lg = m.head(m.final_norm(h))
        return F.softmax(lg[0, -1].float(), -1)

    base = full_fwd()
    necc, suff = [], []
    for li in range(m.cfg.n_layers):
        cut = full_fwd(zero_layer=li)
        necc.append(round(float((base - cut).abs().mean()), 4))
        top = full_fwd(only_top=li)
        suff.append(round(float((top / base.clamp_min(1e-9)).mean()), 4))
    print("necessity (mean |P drop| when a layer's experts fully gated off):", necc)
    print("sufficiency (P ratio with ONLY top-1 expert per token, per layer):", suff)
    res["necessity_layer_drop"] = necc
    res["sufficiency_top1_ratio"] = suff
    res["note_bank_ns"] = ("1,024 B/token bank N/S not applicable to v2 Part-D yet "
                           "(bank not wired into v2 forward); routing counterfactuals used")
    reps = []
    for name, text in PROBES.items():
        gen = torch.tensor([tok.encode(text)], device=DEV)
        n_in = gen.shape[1]
        seen = []
        for _ in range(MAX_NEW):
            with torch.no_grad():
                lg, _ = m.forward_train(gen)
            nl = lg[0, -1].float().clone()
            for t in seen[-8:]:                            # 8-cycle repeat-breaker
                nl[t] /= 1.15
            nl = torch.softmax(nl / 0.7, -1)               # temp 0.7
            nt = int(torch.multinomial(nl, 1))
            if nt == 2:                                    # <eos>
                break
            seen.append(nt)
            gen = torch.cat([gen, torch.tensor([[nt]], device=DEV)], dim=1)
        out = tok.decode(gen[0].tolist())
        reps.append({name: out})
        print("  [%s] +%d new tokens: %r" % (name, len(seen), out))
    print("live replies (%d-token cap, temp 0.7, rep 1.15, 8-cycle breaker):" % MAX_NEW)
    for r in reps:
        print("  ", r)
    res["replies"] = reps
    OUT["test2"] = res


def test3():
    print("\n=== TEST 3: ENCODERS + 1,024 B/TOKEN BANK SMOKE ===")
    from glassnet_chat import SiglipVisionProjector, WhisperAudioProjector
    from glassnet_ctx import GlassNetCtx, GlassNetStream
    from PIL import Image
    import numpy as np
    v = SiglipVisionProjector().encode(Image.new("RGB", (224, 224)))
    a = WhisperAudioProjector().encode(np.zeros(16000, dtype=np.float32))
    print("siglip:", v.shape, v.dtype, "| whisper:", a.shape, a.dtype)
    m1 = GlassNetCtx(5656, size="1M").to(DEV).eval()   # smallest v1 model just to host the bank
    st = GlassNetStream(m1, capacity=200_000)
    st.ingest_latents(v)
    st.ingest_latents(a)
    n = int(st.n)
    print("bank: n=%d slots | exact bytes=%d (1,024 B/token law)" % (n, n * 1024))
    OUT["test3"] = {"siglip": list(v.shape), "whisper": list(a.shape),
                    "bank_slots": n, "bank_bytes": n * 1024}


def main():
    m, cfg = load_b08()
    guard()
    acts, picks, hooks = collect(m)
    test1(m, acts, picks)
    for h in hooks:
        h.remove()
    torch.cuda.empty_cache(); gc.collect(); guard()
    test2(m)
    del m
    torch.cuda.empty_cache(); gc.collect()
    test3()
    guard()
    json.dump(OUT, open(os.path.join(RUNS, "NIGHT-CHECKS.json"), "w"), indent=1, default=str)
    print("\nNIGHT-CHECKS.json written")


if __name__ == "__main__":
    main()
