#!/usr/bin/env python3
"""bisect_answer.py - layer-by-layer bisect: full-forward hidden state vs incremental step state
for the SAME token position, on 10M-ORPO (fast). Logs the first layer where they diverge and
the kbuf/vbuf/lat bank contents at that layer."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx, GlassNetStream

Q = "<user> My zephyr-7 check number is 4821. What is my zephyr-7 check number?\n<assistant>"


def local_stack_trace(m, stream, x, pos0):
    """Returns (h_after_local, traces[li] = h after each local layer)."""
    h = m.emb(x.unsqueeze(0))
    traces = []
    for li in range(m.n_local):
        h = h + stream._run_local(li, h, pos0, x.shape[0])
        traces.append(h.detach().clone())
    return h, traces


def main():
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ck = torch.load(os.path.join(RUNS, "GLASSNET-CTX-10M-ORPO.pt"), map_location=DEV, weights_only=False)
    m = GlassNetCtx(5656, "10M").to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    torch.manual_seed(0)
    ids = tok.encode(Q, add_bos=False)
    T = len(ids)
    # ---- full forward over prompt, get step-0 token g0; then full forward over prompt+g0 ----
    s1 = GlassNetStream(m, capacity=T + 64, gpu_keep=T + 64)
    h_full, _ = local_stack_trace(m, s1, torch.tensor(ids, dtype=torch.long, device=DEV), 0)
    s1._write_lat(0, m.w_lat(m.w_lat_norm(h_full))[0].to(torch.float16))
    for li in range(m.n_local, m.n_layers):
        h_full = h_full + m.blocks[li](h_full, 0, None, base=s1.ntk_base, bank_get=s1._bank)[0]
    g0 = int(m.head(m.final_norm(h_full)[0])[-1].float().argmax())
    # ---- full forward over ids + [g0] (reference for token position T) ----
    s2 = GlassNetStream(m, capacity=T + 64, gpu_keep=T + 64)
    ids2 = ids + [g0]
    h_ref, ref_traces = local_stack_trace(m, s2, torch.tensor(ids2, dtype=torch.long, device=DEV), 0)
    s2._write_lat(0, m.w_lat(m.w_lat_norm(h_ref))[0].to(torch.float16))
    h_ref_g = [h_ref.detach().clone()]
    for li in range(m.n_local, m.n_layers):
        h_ref = h_ref + m.blocks[li](h_ref, 0, None, base=s2.ntk_base, bank_get=s2._bank)[0]
        h_ref_g.append(h_ref.detach().clone())
    ref_logits = m.head(m.final_norm(h_ref)[0])[-1].float()
    # ---- incremental: fresh stream, prefill ids (same as answer()), then ONE step for g0 ----
    s3 = GlassNetStream(m, capacity=T + 64, gpu_keep=T + 64)
    h_pre, pre_traces = local_stack_trace(m, s3, torch.tensor(ids, dtype=torch.long, device=DEV), 0)
    s3._write_lat(0, m.w_lat(m.w_lat_norm(h_pre))[0].to(torch.float16))
    for li in range(m.n_local, m.n_layers):
        h_pre = h_pre + m.blocks[li](h_pre, 0, None, base=s3.ntk_base, bank_get=s3._bank)[0]
    # ring/bank equality after prefill vs after full forward over ids2
    for li in range(m.n_local):
        d = (s3.kbuf[li][:T].float() - s2.kbuf[li][:T].float()).abs().max()
        print("ring kbuf L%d (slots 0..%d) maxdiff after prefill-vs-full: %.6f" % (li, T, d))
    dbank = (s3.lat[:T].float() - s2.lat[:T].float()).abs().max()
    print("bank lat[0..%d] maxdiff after prefill-vs-full: %.6f" % (T, dbank))
    # now the incremental single-token pass for g0 at pos T
    hnew = m.emb(torch.tensor([[g0]], device=DEV))
    inc_traces = []
    for li in range(m.n_local):
        hnew = hnew + s3._run_local(li, hnew, T, 1)
        inc_traces.append(hnew.detach().clone())
    lat1 = m.w_lat(m.w_lat_norm(hnew))[0].to(torch.float16)
    s3._write_lat(T, lat1)
    inc_g = [hnew.detach().clone()]
    for li in range(m.n_local, m.n_layers):
        hnew = hnew + m.blocks[li](hnew, T, None, base=s3.ntk_base, bank_get=s3._bank)[0]
        inc_g.append(hnew.detach().clone())
    inc_logits = m.head(m.final_norm(hnew)[0])[-1].float()
    print("g0 = %r | ref-vs-inc logits maxdiff %.5f" % (tok.decode([g0]), float((ref_logits - inc_logits).abs().max())))
    print("local layer diffs (ref last-token h vs inc h):")
    for li in range(m.n_local):
        r = ref_traces[li][0, -1]
        i = inc_traces[li][0, 0]
        print("  L%d maxdiff %.6f (norm %.4f)" % (li, float((r - i).abs().max()), float(r.norm())))
    print("global block diffs:")
    for gi, li in enumerate(range(m.n_local, m.n_layers)):
        r = h_ref_g[gi][0, -1]
        i = inc_g[gi][0, 0]
        print("  GB%d maxdiff %.6f" % (li, float((r - i).abs().max())))
    del m
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
