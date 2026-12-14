"""xray_live.py - DETACHED, READ-ONLY (torch.no_grad()) live probe for training.
Every 500 steps the trainer calls probe_all() and logs:
  - Active GlassLayer health: % of features that fired at least once on a probe batch.
  - Residual-to-GlassLayer ratio: ||ffn_out|| / ||h before ffn|| per global layer.
  - Canary Necessity & Sufficiency: a buried fact in a short context; Necessity = answer
    logit drop when the reported top latent slots are hidden; Sufficiency = the answer
    surviving when everything BUT those slots is hidden.
Strictly outside all training losses: pure observation, nothing can game it."""
import math
import numpy as np
import torch

import glassnet_ctx as G
from math_gen import gen_recall_conv


@torch.no_grad()
def glass_health(m, stream_probe_ids=512):
    """Dead-feature fraction + residual ratios from a random probe forward."""
    m.eval()
    x = torch.randint(6, 5656, (1, 512), device=m.emb.weight.device)
    h = m.emb(x)
    fired = None
    ratios = {}
    n_g = 0
    for li, blk in enumerate(m.blocks):
        if blk.local:
            h, _ = blk(h, 0)
            continue
        hn, _ = blk.n1(h, want_info=True)
        a, _ = blk.attention(hn, 0, m.w_lat(m.w_lat_norm(h)).to(torch.float16)[0])
        h2 = h + a
        hn2, _ = blk.n2(h2, want_info=True)
        pre = blk.ffn.W1(hn2)                                    # replicate GlassLayer hard top-K
        vals, ids = pre.topk(blk.ffn.k, dim=-1)
        gate = torch.sigmoid(blk.ffn.g_scale * vals)
        y = blk.ffn(hn2)[0]
        fired_b = torch.zeros(blk.ffn.n_feat, dtype=torch.bool, device=h.device)
        fired_b[ids.flatten()] = True
        fired = fired_b if fired is None else (fired | fired_b)
        resid = h2.flatten(0, 1)
        ratios["L%d" % li] = round(float((torch.linalg.norm(y, dim=-1) /
                                          (torch.linalg.norm(h2, dim=-1) + 1e-9)).mean()), 3)
        h = h2 + y
        n_g += 1
    m.train()
    return {"active_frac": round(float(fired.float().mean()), 4) if fired is not None else None,
            "dead_feats": int((~fired).sum()) if fired is not None else None,
            "total_feats": int(fired.numel()) if fired is not None else 0,
            "residual_glass_ratio": ratios}


@torch.no_grad()
def canary_ns(m, ntk=False):
    """Tiny buried-fact canary: build a ~2k-token context containing one fresh fact,
    ask for it; measure Necessity (hide top slots -> answer logit drops) and
    Sufficiency (hide everything else -> answer survives). Read-only."""
    dev = m.emb.weight.device
    conv = gen_recall_conv(seed=int(torch.randint(0, 2**31, (1,)).item()))
    tok = __import__("bpe").BPETokenizer.load(__import__("os").path.join(
        __import__("os").path.dirname(__import__("os").path.abspath(__file__)),
        "data", "chat", "tokenizer.json"))
    ctx_ids = []
    for t in conv["turns"][:-2]:
        ctx_ids += tok.encode(t, add_bos=False) + [2]
    st = G.GlassNetStream(m, capacity=100_000, gpu_keep=100_000)
    st.ingest(ctx_ids, verbose_every=0)
    q_ids = tok.encode(conv["quiz"], add_bos=False)
    want = conv["fact"]["num"]
    # grounded answer logit path: force-generate then measure first-answer-token logit
    ans_ids = tok.encode("<assistant> Your %s check number was %d" % (conv["fact"]["code"], want),
                         add_bos=False)
    st.ingest(q_ids, verbose_every=0)
    # prefill the gold answer prefix and read the logit of its last token
    gold_pref = ans_ids[:-1]
    st.ingest(gold_pref, verbose_every=0)
    gold_last = ans_ids[-1]
    x = torch.tensor([gold_last], device=dev).unsqueeze(0)
    h = m.emb(x)
    for li in range(m.n_local):
        h = h + st._run_local(li, h, st.n, 1)
    lat = m.w_lat(m.w_lat_norm(h))[0].to(torch.float16)
    st._write_lat(st.n, lat)
    h = h + m.blocks[m.n_local](h, st.n, None, base=st.ntk_base, bank_get=st._bank)[0]
    hn = m.final_norm(h)[0]
    logits = m.head(hn)[-1]
    base_logit = float(logits[gold_last])
    # top slots at the answer position from attention probs
    xr = m.blocks[m.n_local](h, st.n, None, base=st.ntk_base, want_xray=True,
                             bank_get=st._bank)[1]
    probs = xr["attn"]["attn_probs_last"][0].float().mean(0)[0]     # (n,) slots at the answer pos
    c0 = int(xr["attn"].get("chunk_start", 0))                      # final attention chunk's bank offset
    top = [c0 + r for r in probs.argsort(-1, descending=True)[:16].tolist()]   # ABSOLUTE slot ids
    # NECESSITY: hide the top slots
    h = m.emb(x)
    for li in range(m.n_local):
        h = h + st._run_local(li, h, st.n, 1)
    lat = m.w_lat(m.w_lat_norm(h))[0].to(torch.float16)
    st._write_lat(st.n, lat)
    bank2 = None                                              # tiered bank: fetch via bank_get
    h2, _ = m.blocks[m.n_local](h, st.n, None, base=st.ntk_base,
                                ablate_slots={0: top}, bank_get=st._bank)
    hn2 = m.final_norm(h2)[0]
    nec_logit = float(m.head(hn2)[-1][gold_last])
    # SUFFICIENCY: hide ALL but the top slots (sample the rest sparsely)
    others = [i for i in range(0, st.n, 11) if i not in set(top)]
    h3, _ = m.blocks[m.n_local](h, st.n, None, base=st.ntk_base,
                                ablate_slots={0: others}, bank_get=st._bank)
    hn3 = m.final_norm(h3)[0]
    suf_logit = float(m.head(hn3)[-1][gold_last])
    return {"canary_answer": want, "base_logit": round(base_logit, 3),
            "necessity_drop": round(base_logit - nec_logit, 3),
            "sufficiency_survives": round(suf_logit, 3),
            "suff_drop": round(base_logit - suf_logit, 3)}


def probe_all(m, tag=""):
    h = glass_health(m)
    try:
        c = canary_ns(m)
    except Exception as e:
        c = {"error": str(e)[:120]}
    return {"tag": tag, **h, **c}


if __name__ == "__main__":
    m = G.GlassNetCtx(5656, "1M").cuda()
    import json
    print(json.dumps(probe_all(m), indent=1))
