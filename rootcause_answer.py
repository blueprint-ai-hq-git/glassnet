#!/usr/bin/env python3
"""rootcause_answer.py - root-cause verification for the answer() generation loop, on 50M-ORPO.
(1) single-step teacher-forced vs multi-step answer() rollout on the SAME prompt, logging exact
    pos_ids, local ring slots, global bank slot ranges per step;
(2) bare vs training-wrapped prompt format (training used '<user> Q\\n<assistant>');
(3) incremental-vs-full-forward logit equality check (fp32 tolerance) at each step.
READ-ONLY for weights."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx, GlassNetStream

Q = "What is 4,721 + 838? Give just the final sum."
WRAP = "<user> " + Q + "\n<assistant>"


def full_forward_logits(m, stream, ids):
    """Teacher-forced full forward over ids (exactly the answer() prefill math)."""
    x = torch.tensor(ids, dtype=torch.long, device=DEV).unsqueeze(0)
    T = x.shape[1]
    h = m.emb(x)
    for li in range(m.n_local):
        h = h + stream._run_local(li, h, 0, T)
    lat = m.w_lat(m.w_lat_norm(h))[0].to(torch.float16)
    stream._write_lat(0, lat)
    for li in range(m.n_local, m.n_layers):
        h = h + m.blocks[li](h, 0, None, base=stream.ntk_base, bank_get=stream._bank)[0]
    return m.head(m.final_norm(h)[0])[-1].float().detach()


def rollout(m, stream, ids, n_steps=6, temperature=0.0):
    gen, xrs, _ = stream.answer(ids, max_new=n_steps, temperature=temperature)
    return gen


def main():
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ck = torch.load(os.path.join(RUNS, "GLASSNET-CTX-50M-ORPO.pt"), map_location=DEV, weights_only=False)
    m = GlassNetCtx(5656, "50M").to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    torch.manual_seed(0)
    for name, q in (("BARE", Q), ("WRAPPED", WRAP)):
        ids = tok.encode(q, add_bos=False)
        print("=== %s (%d tokens) ===" % (name, len(ids)))
        # (a) full teacher-forced logits, zero context
        s0 = GlassNetStream(m, capacity=len(ids) + 512, gpu_keep=len(ids) + 512)
        tf = full_forward_logits(m, s0, ids)
        del s0
        torch.cuda.empty_cache()
        # (b) answer() rollout with per-step state logging
        s = GlassNetStream(m, capacity=len(ids) + 512, gpu_keep=len(ids) + 512)
        pos0 = s.n
        x = torch.tensor(ids, dtype=torch.long, device=DEV)
        T = len(x)
        h = m.emb(x.unsqueeze(0))
        for li in range(m.n_local):
            h = h + s._run_local(li, h, pos0, T)
        lat_new = m.w_lat(m.w_lat_norm(h))[0].to(torch.float16)
        s._write_lat(pos0, lat_new)
        for li in range(m.n_local, m.n_layers):
            h = h + m.blocks[li](h, pos0, None, base=s.ntk_base, bank_get=s._bank)[0]
        inc_logits = m.head(m.final_norm(h)[0])[-1].float().detach()
        print("step0 prefill: pos0=%d bank_seen=%d | tf-vs-incremental maxdiff %.5f"
              % (pos0, s.n + T, float((tf - inc_logits).abs().max())))
        gen = []
        step = 0
        while step < 6:
            nt = int(inc_logits.argmax())
            gen.append(nt)
            print("  step%d pos=%d ring_slot=%d bank_slots<=%d | token=%r | top5=%s"
                  % (step, pos0 + T + step, (pos0 + T + step) % 1024, pos0 + T + step,
                     tok.decode([nt]), [tok.decode([i]) for i in inc_logits.topk(5).indices.tolist()]))
            # full teacher-forced re-forward over prompt + gen[:t+1]
            s2 = GlassNetStream(m, capacity=len(ids) + len(gen) + 64, gpu_keep=len(ids) + len(gen) + 64)
            tf2 = full_forward_logits(m, s2, ids + gen)
            del s2
            torch.cuda.empty_cache()
            print("    full-fwd-vs-incremental maxdiff %.5f" % float((tf2 - inc_logits).abs().max()))
            if nt == 2:
                break
            hnew = m.emb(torch.tensor([[nt]], device=DEV))
            for li in range(m.n_local):
                hnew = hnew + s._run_local(li, hnew, pos0 + T + step, 1)
            lat1 = m.w_lat(m.w_lat_norm(hnew))[0].to(torch.float16)
            s._write_lat(pos0 + T + step, lat1)
            for li in range(m.n_local, m.n_layers):
                hnew = hnew + m.blocks[li](hnew, pos0 + T + step, None, base=s.ntk_base, bank_get=s._bank)[0]
            inc_logits = m.head(m.final_norm(hnew)[0])[-1].float().detach()
            step += 1
        del s
        torch.cuda.empty_cache()
        # (c) full answer() on the same stream semantics (fresh)
        s3 = GlassNetStream(m, capacity=len(ids) + 512, gpu_keep=len(ids) + 512)
        g3, _, _ = s3.answer(ids, max_new=24)
        print("  answer() full rollout: %r" % tok.decode(g3))
        del s3
        torch.cuda.empty_cache()
    # (d) wrapped + short ingested recall context sanity
    rec = "My zephyr-7 check number is 4821. "
    q = "What is my zephyr-7 check number?"
    ctx = tok.encode(rec, add_bos=False)
    qq = tok.encode("<user> " + q + "\n<assistant>", add_bos=False)
    s4 = GlassNetStream(m, capacity=len(ctx) + 512, gpu_keep=len(ctx) + 512)
    s4.ingest(ctx, verbose_every=0)
    g4, _, _ = s4.answer(qq, max_new=24)
    print("RECALL wrapped teacher-forced-format rollout: %r" % tok.decode(g4))
    del s4, m
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
