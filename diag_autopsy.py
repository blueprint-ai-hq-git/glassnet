#!/usr/bin/env python3
"""diag_autopsy.py - open the pool-SFT model and find WHY answers drift/loop.

Checks
  1. EOS: does the model EVER emit <eos> (id 2)? (pool data had 0 EOS tokens)
  2. prompt-sensitivity: does the answer change with the question?
  3. attention: how much mass generated tokens put on prompt vs themselves (local layers)
  4. entropy / top-1 prob along a generation (where does it collapse into a loop)
  5. special tokens appearing mid-generation (<user> id3 / <assistant> id4)
"""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx, N_HEADS, WINDOW, BASE, cs, _rope
from bpe import BPETokenizer
import rl4_dense as R

tok = BPETokenizer.load("data/chat/tokenizer.json")
CKPT = os.environ.get("AUTOPSY_CK", "lens/runs/roll-CLEAN-POOL-100M/final.pt")
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
m = GlassNetCtx(5656, os.environ.get("AUTOPSY_SIZE", "100M"))
m.load_state_dict(ck["state_dict"])
m = m.to("cuda").eval()
print("autopsy of", CKPT, "step", ck.get("step"))

QS = ["What is the capital of France?", "What is 2 + 2?", "Tell me about dogs",
      "hi, how are you today?"]
MAXGEN = 64

# ---------------- 1+4+5: greedy generation with per-token stats ----------------
print("\n=== 1. greedy generation (entropy = how unsure; top1p = prob of chosen token) ===")
for q in QS:
    ids = tok.encode("<user> " + q + "<assistant>", add_bos=False)
    bc = R.BatchCached(m, 1)
    logits = bc.prefill(ids)
    gen, ent, top1 = [], [], []
    specials = {}
    ended = False
    for step in range(MAXGEN):
        lg = logits[0].float()
        p = torch.softmax(lg, -1)
        nt = int(p.argmax())
        top1.append(float(p[nt]))
        ent.append(float(-(p * torch.log(p + 1e-9)).sum()))
        if nt == 2:
            ended = True
            break
        gen.append(nt)
        specials[nt] = specials.get(nt, 0) + 1
        logits = bc.step(torch.tensor([nt], device="cuda"))
    txt = tok.decode(gen).replace("\n", " ")
    print("Q:", q)
    print("   A:", txt[:150])
    print("   len=%d ended_by_eos=%s special_ids=%s | top1p mean %.2f (first8 %.2f last8 %.2f)"
          % (len(gen), ended, {k: v for k, v in specials.items() if k in (2, 3, 4)},
             float(np.mean(top1)),
             float(np.mean(top1[:8])), float(np.mean(top1[-8:]))))
    print("   entropy: first8 %.2f last8 %.2f | top1p curve: %s"
          % (float(np.mean(ent[:8])), float(np.mean(ent[-8:])),
             " ".join("%.2f" % x for x in top1[::4])))

# ---------------- 2: prompt sensitivity ----------------
print("\n=== 2. prompt sensitivity: do different questions give different answers? ===")
firsts = {}
with torch.no_grad():
    for q in QS:
        ids = tok.encode("<user> " + q + "<assistant>", add_bos=False)
        bc = R.BatchCached(m, 1)
        lg = bc.prefill(ids)[0].float()
        p = torch.softmax(lg, -1)
        # top-5 next tokens
        tp = torch.topk(p, 5)
        firsts[q] = (int(tp.indices[0]), [round(float(x), 3) for x in tp.values])
        print("Q: %-34s top1=%d (%r) top5p=%s" % (q[:34], int(tp.indices[0]),
                                                  tok.decode([int(tp.indices[0])]),
                                                  [round(float(x), 3) for x in tp.values]))
vals = [v[0] for v in firsts.values()]
print("distinct top-1 next tokens across %d questions: %d" % (len(vals), len(set(vals))))

# ---------------- 3: attention map (local layers) ----------------
print("\n=== 3. attention mass on prompt vs generated tokens (local layers, all heads) ===")


def local_attn_profile(ids, n_prompt, layers=(0, 1)):
    """for each layer: mean attention mass of generated queries (pos>=n_prompt) onto
    prompt positions (pos<n_prompt), averaged over heads and generated positions."""
    with torch.no_grad():
        x = torch.tensor(ids, device="cuda").unsqueeze(0)
        h = m.emb(x)
        T = len(ids)
        out = {}
        for li in range(m.n_local):
            blk = m.blocks[li]
            hn, _ = blk.n1(h, want_info=True)
            q, k, v = blk.qkv(hn).chunk(3, -1)
            c, s = cs(0, T, m.d, BASE, "cuda")
            q, k = _rope(q, c, s), _rope(k, c, s)
            hd = m.d // N_HEADS
            q = q.view(1, T, N_HEADS, hd).transpose(1, 2)[0].float()   # H,T,hd
            k = k.view(1, T, N_HEADS, hd).transpose(1, 2)[0].float()
            sc = torch.einsum("htd,hkd->htk", q, k) / math.sqrt(hd)
            qp = torch.arange(T, device="cuda")
            mask = (qp[None, :] <= qp[:, None]) & ((qp[:, None] - qp[None, :]) < WINDOW)
            sc = sc.masked_fill(~mask[None], float("-inf"))
            att = torch.softmax(sc, -1)                              # H,T,T
            gen_rows = att[:, n_prompt:, :]                          # H,G,T
            p_mass = gen_rows[..., :n_prompt].sum(-1).mean().item()
            s_mass = gen_rows[..., n_prompt:].sum(-1).mean().item()
            # self-attention diagonal (last token to itself?)
            selflast = att[:, -1, -1].mean().item()
            out[li] = (p_mass, s_mass, selflast)
            h, _ = blk(h, 0)
    return out


for q in QS[:2]:
    ids = tok.encode("<user> " + q + "<assistant>", add_bos=False)
    with torch.no_grad():
        gens, _ = R.sample_rows(m, ids, 1, 24, 0.0, greedy=True)
    seq = ids + gens[0]
    prof = local_attn_profile(seq, len(ids))
    for li, (pm, sm, sl) in prof.items():
        print("Q: %-30s layer %d: prompt-mass %.2f self-mass %.2f last-token-self %.2f"
              % (q[:30], li, pm, sm, sl))

print("\n=== 4. what training data says after an assistant answer ===")
import json
rows = [json.loads(l) for l in open("data/pool10M/pool.jsonl")]
chat = [r for r in rows if r["src"] in ("smol-magpie-ultra", "oasst2")]
# after the LAST assistant answer of a chat row, what follows?
sample = chat[0]["text"]
print("example chat row tail:", repr(sample[-120:]))
n_multi = sum(1 for r in chat if r["text"].count("<assistant>") > 1)
print("chat rows: %d | multi-turn (>1 assistant): %d (%.0f%%) | with <eos>: %d"
      % (len(chat), n_multi, 100.0 * n_multi / len(chat),
         sum(1 for r in chat if "<eos>" in r["text"])))
