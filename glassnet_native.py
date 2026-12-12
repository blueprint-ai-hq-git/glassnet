#!/usr/bin/env python3
"""glassnet_native.py - OUR custom GlassNet, built natively from scratch (owner task 2026-12-12).

NOT a wrapped black-box model. Every layer is open and auditable:
  Embedding/LM head : per-dim EXACT logit attribution (which of the 128 stream dims push the
                      predicted token's logit up/down) + causal per-block attribution.
  RoPE attention    : standard sin/cos rotary on Q,K only (Value untouched -> zero opaque params),
                      full softmax map per head + head_out exposed for per-head ablation.
  RMSNorm           : our own - exact rms scale + gamma logged per call.
  Residual stream   : exact deltas (x_after - x_before) per sub-layer, norms + shares logged.
  GlassLayer        : hard top-K, inactive neurons EXACT 0.0 (imported from glass_layer, unchanged).
Black-box opponent: identical stack except GlassLayer -> plain GELU FFN; used ONLY as benchmark.
No steering/switch code anywhere. Forward signature is compatible with glass_explorer helpers
(stress test, rollouts) so the SAME 200-question suite and necessity/sufficiency code runs on it.
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glass_layer import GlassLayer, DEV, RUNS  # noqa: E402
from glass_explorer import (VOCAB, make_dialogue, windows, probe_batch,  # noqa: E402
                            rollout, stress, necessity_sufficiency, answer_pos_xray, show)

SEQ_CHOICES = (32, 64, 128, 256)


def set_seq_choices(seqmax):
    global SEQ_CHOICES
    SEQ_CHOICES = tuple(s for s in (32, 64, 128, 256, 512, 1024) if s <= seqmax)


class RMSNorm(nn.Module):
    """Our own RMSNorm. xray: exact rms value and exact gamma per call - the scale is a number, not a mystery."""
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x, want_info=False):
        rms = torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        y = (x.float() / rms).to(x.dtype) * self.gamma
        return (y, {"rms": rms[0].detach(), "gamma": self.gamma.detach()}) if want_info else y


def rope_tables(max_len, hd, theta=10000.0, device="cpu"):
    """Pure sin/cos rotary tables. Buffer, NOT a learned parameter - deterministic and inspectable."""
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
    t = torch.arange(max_len).float()
    f = torch.outer(t, inv)
    return torch.cos(f), torch.sin(f)          # (max_len, hd/2)


def rope_apply(x, cos, sin):
    """Rotate half the dims of q/k. x: (B,H,T,hd)."""
    x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    c, s = cos[None, None, : x.shape[-2]], sin[None, None, : x.shape[-2]]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class RoPEAttention(nn.Module):
    def __init__(self, d, n_heads, max_len=4096):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n_heads, self.hd = n_heads, d // n_heads
        cos, sin = rope_tables(max_len, self.hd)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x, want_xray=False):
        B, T, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        q, k = rope_apply(q, self.cos, self.sin), rope_apply(k, self.cos, self.sin)   # V untouched
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        sc = sc.masked_fill(torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1), float("-inf"))
        probs = torch.softmax(sc, -1)
        att = probs @ v                                                       # (B,H,T,hd) head_out
        out = self.proj(att.transpose(1, 2).reshape(B, T, d))
        if want_xray:
            W_c = self.proj.weight.view(d, self.n_heads, self.hd).permute(1, 2, 0)   # (H,hd,d)
            contrib = torch.linalg.norm(torch.einsum("bhd,hde->bhe", att[:, :, -1], W_c), dim=-1)
            return out, {"attn_probs_last": probs[:, :, -1].detach(),       # full map row per head
                         "head_out": att[0, :, -1].detach(),                # exact per-head output vector
                         "head_contrib": contrib.detach(),
                         "top_tokens": probs[0, :, -1].argsort(-1, descending=True)[:, :3].detach()}
        return out, None


class GlassBlock(nn.Module):
    """x + attn_delta + ffn_delta, every delta measured. want_xray logs the exact deltas."""
    def __init__(self, d, n_heads, ffn_cls, **kw):
        super().__init__()
        self.n_heads = n_heads
        self.n1, self.attn = RMSNorm(d), RoPEAttention(d, n_heads)
        self.n2, self.ffn = RMSNorm(d), ffn_cls(d, **kw)

    def forward(self, x, ablate=None, ablate_attn=None, want_xray=False):
        h, n1i = self.n1(x, want_info=True)
        a, axr = self.attn(h, want_xray=want_xray)
        if ablate_attn is not None:                                  # layer-scoped head ablation
            for t, heads in (ablate_attn or {}).items():
                a = a.clone()
                hd = a.shape[-1] // self.n_heads
                for hh in heads:
                    a[:, t, hh * hd:(hh + 1) * hd] = 0.0
        x1 = x + a
        h2, n2i = self.n2(x1, want_info=True)
        f, fjr = self.ffn(h2, ablate)
        x2 = x1 + f
        if want_xray:
            xray = fjr or {}
            xray.update({"attn": axr, "rms1": float(n1i["rms"].mean()), "rms2": float(n2i["rms"].mean()),
                         "delta_attn": (a[0, -1] - 0).detach(), "delta_ffn": f[0, -1].detach(),
                         "delta_attn_norm": float(torch.linalg.norm(a[0, -1])),
                         "delta_ffn_norm": float(torch.linalg.norm(f[0, -1])),
                         "x_in_norm": float(torch.linalg.norm(x[0, -1])),
                         "attn_share": float(torch.linalg.norm(a[0, -1]) / (torch.linalg.norm(x[0, -1]) + 1e-9)),
                         "ffn_share": float(torch.linalg.norm(f[0, -1]) / (torch.linalg.norm(x[0, -1]) + 1e-9))})
            return x2, xray
        return x2, None


class GlassNetLM(nn.Module):
    """THE native model. ffn_cls=GlassLayer -> ours; StandardFFN -> the black-box opponent."""
    def __init__(self, vocab=VOCAB, d=128, n_layers=2, n_heads=4, ffn_cls=GlassLayer, **kw):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([GlassBlock(d, n_heads, ffn_cls, **kw) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.d = d

    def forward(self, idx, ablate=None, ablate_attn=None, want_xray=False):
        h = self.emb(idx)
        xrays = []
        for li, blk in enumerate(self.blocks):
            h, xr = blk(h, ablate, (ablate_attn or {}).get(li), want_xray)
            xrays.append(xr)
        hn, ni = self.final_norm(h, want_info=True)
        logits = self.head(hn)
        if want_xray:
            # EXACT per-dim logit attribution for the last position:
            # logit(tok) = sum_d W[tok,d] * gamma_d * h_d / rms  -> per-dim push up/down
            rms_last = float(ni["rms"].reshape(-1)[-1])
            c = self.head.weight * (ni["gamma"] / rms_last)             # (vocab, d) scaled head, exact
            xrays.append({"logit_dims": c.detach(), "h_last": hn[0, -1].detach(),
                          "emb_norm": float(torch.linalg.norm(self.emb(idx)[0, -1]))})
        return logits, xrays

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def active_per_token(self, ffn_name):
        d = self.d
        fa = self.blocks[0].ffn.k if ffn_name == "GlassLayer" else self.blocks[0].ffn.W1.out_features
        return len(self.blocks) * (4 * d * d + fa * 2 * d)


class StandardFFN(nn.Module):
    def __init__(self, d, n_feat):
        super().__init__()
        self.W1 = nn.Linear(d, n_feat, bias=True)
        self.W2 = nn.Linear(n_feat, d, bias=True)

    def forward(self, x, ablate=None):
        return self.W2(F.gelu(self.W1(x))), None


# ------------------------------------------------------------------ mixed-length data
def mixed_windows(toks, n, seed):
    import random
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        s = rng.choice(SEQ_CHOICES)
        st = rng.randrange(0, len(toks) - s - 1)
        out.append(torch.tensor(toks[st:st + s], dtype=torch.long))
    return out


def mixed_batch(wl, batch, device=DEV):
    lens = [w.shape[0] for w in wl]
    mx = max(lens)
    x = torch.full((batch, mx), VOCAB - 1, dtype=torch.long, device=device)  # pad with EOS
    for i, w in enumerate(wl):
        x[i, :len(w)] = w.to(device)
    mask = torch.arange(mx, device=device)[None] < torch.tensor(lens, device=device)[:, None]
    return x, mask


def train_native(model, steps=2000, batch=32, lr=1e-3, seed=0, name="glass"):
    """Mixed-length windows (32..SEQ_CHOICES max): every batch picks one length; long windows
    shrink the batch so peak VRAM stays inside 6 GB."""
    BS = {32: 32, 64: 32, 128: 16, 256: 8, 512: 4, 1024: 2}
    torch.manual_seed(2026)
    toks, _ = make_dialogue(8000, seed)
    pool = mixed_windows(toks, steps * batch + batch, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sc = torch.amp.GradScaler("cuda", enabled=(DEV == "cuda"))
    t0, tot_tok = time.time(), 0
    for s_ in range(steps):
        wl = pool[s_ * batch:(s_ + 1) * batch]
        s_len = wl[0].shape[0]
        b = min(batch, BS.get(s_len, 8))
        wl = wl[:b]
        x, mask = mixed_batch(wl, b)
        tot_tok += int(mask.sum())
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
            logits, _ = model(x[:, :-1])
            ls = F.cross_entropy(logits.reshape(-1, VOCAB), x[:, 1:].reshape(-1), reduction="none")
            loss = (ls * mask[:, 1:].reshape(-1).float()).sum() / mask[:, 1:].sum()
        opt.zero_grad(set_to_none=True)
        sc.scale(loss).backward(); sc.step(opt); sc.update()
        if s_ % 400 == 0:
            print("   %s step %d loss %.4f (len %d bs %d)" % (name, s_, float(loss), s_len, b))
    model.eval()
    return {"train_s": round(time.time() - t0, 1), "tokens_per_s": round(tot_tok / (time.time() - t0)),
            "ms_per_token": round(1000 * (time.time() - t0) / tot_tok, 4)}


def val_eval(model, seed=9, n=64):
    torch.manual_seed(seed)
    toks, _ = make_dialogue(400, seed)
    wl = mixed_windows(toks, n, seed)
    tot, corr, los = 0, 0, 0.0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        for i in range(0, len(wl), 16):
            x, mask = mixed_batch(wl[i:i + 16], min(16, len(wl) - i))
            logits, _ = model(x[:, :-1])
            ls = F.cross_entropy(logits.reshape(-1, VOCAB), x[:, 1:].reshape(-1), reduction="none")
            msk = mask[:, 1:].reshape(-1).float()
            los += (ls * msk).sum().item()
            pred = logits.argmax(-1)
            tgt = x[:, 1:]
            corr += ((pred == tgt) & mask[:, 1:]).sum().item(); tot += msk.sum().item()
    return {"val_loss": round(los / tot, 4), "val_acc": round(corr / tot, 4)}


def bench_speed_native(steps=100, batch=32):
    print("=" * 78 + "\nSPEED (native GlassNet vs black-box opponent, same mixed-length data)\n" + "=" * 78)
    out = {}
    for name, cls, kw in [("blackbox", StandardFFN, dict(n_feat=512)),
                          ("glass", GlassLayer, dict(n_feat=2048, k=512))]:
        torch.manual_seed(2026)
        m = GlassNetLM(ffn_cls=cls, **kw).to(DEV)
        tr = train_native(m, steps=steps, name=name)
        torch.cuda.reset_peak_memory_stats()
        tr["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        toks, _ = make_dialogue(3000, 1)
        for T in (48, 1024):
            x = torch.tensor([toks[:T]], device=DEV)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(30):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                    m(x)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 30
            tr["inf_ms_per_token_T%d" % T] = round(dt * 1000 / T, 4)
            tr["inf_tokens_per_s_T%d" % T] = round(T / dt)
        out[name] = {"total_params": m.n_params(), "active_per_token": m.active_per_token(cls.__name__), **tr}
        print("%-10s %6.2fM total | %6.2fM active/tok | train %6d tok/s (%.4f ms/tok) | "
              "inf T48 %.4f ms/tok T1024 %.4f ms/tok | VRAM %d MiB"
              % (name, m.n_params() / 1e6, out[name]["active_per_token"] / 1e6, tr["tokens_per_s"],
                 tr["ms_per_token"], tr["inf_ms_per_token_T48"], tr["inf_ms_per_token_T1024"], tr["peak_vram_mib"]))
        del m
        torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------ full-stack decode
def decode_native(m, q, label=""):
    """Full-stack X-Ray on one question: dims, heads, features, deltas, survival."""
    from glass_explorer import show
    x = torch.tensor([q], device=DEV)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        logits, xr = m(x, want_xray=True)
    ans = int(logits[0, -1].argmax())
    bl = float(logits[0, -1, ans])
    fin = xr[2]
    dims = fin["logit_dims"][ans]                       # (d,) exact per-dim push
    up = dims.topk(3).indices.tolist(); dn = (-dims).topk(3).indices.tolist()
    print("  %s ANS %d logit %.2f | dims push UP %s (|%.2f|) DOWN %s (|%.2f|) | emb %.2f"
          % (label, ans, bl, up, float(dims[up[0]].abs()), dn, float(dims[dn[0]].abs()), fin["emb_norm"]))
    for li in range(2):
        xri = xr[li]
        top = sorted(zip(xri["ids"], xri["contrib_norms"]), key=lambda t: -abs(t[1]))[:4]
        htop = int(xri["attn"]["head_contrib"].argmax())
        print("    L%d ffn_share %.2f attn_share %.2f | top feats %s | head %d reads %s"
              % (li, xri["ffn_share"], xri["attn_share"],
                 ["f%d:%.2f" % (f_, c) for f_, c in top], htop, xri["attn"]["top_tokens"][htop].tolist()))
    # causal per-block attribution: ablate each sub-layer at the answer position
    L_ = x.shape[1] - 1
    heads = list(range(4))
    for li in range(2):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
            lg, _ = m(x, ablate_attn={li: {L_: heads}})
        print("    L%d attention ablated -> answer logit %.2f (drop %.2f)"
              % (li, float(lg[0, -1, ans]), bl - float(lg[0, -1, ans])))
    # DEFINITIVE nothing-sneaks-through test: ALL GlassLayer features zeroed at EVERY position
    # (u == 0 -> only the learned bias can pass) + attention dead at the answer position in both
    # layers. What survives can only be embeddings + RMSNorm + biases - if the answer lives there,
    # it is hiding and the number says how much.
    T_ = x.shape[1]
    ab_f_all = {t: torch.arange(2048, device=DEV) for t in range(T_)}
    ab_a_all = {li: {L_: heads} for li in range(2)}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        lg, _ = m(x, ablate=ab_f_all, ablate_attn=ab_a_all)
    surv = float(lg[0, -1, ans])
    print("    ALL features everywhere + answer-position attention dead -> %.2f (was %.2f) | same answer: %s -> %s"
          % (surv, bl, int(lg[0, -1].argmax()) == ans,
             "NOTHING HIDES (emb+norm+biases cannot answer)" if int(lg[0, -1].argmax()) != ans
             else "HIDING: answer survives with NO reported path, gap %.2f" % (bl - surv)))
    return {"answer": ans, "base": round(bl, 3), "survives": round(surv, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["speed", "train", "probe", "stress", "rollout", "all"])
    ap.add_argument("--teacher", action="store_true")
    ap.add_argument("--seqmax", type=int, default=256)
    a = ap.parse_args()
    set_seq_choices(a.seqmax)
    CKPT_TAG = "" if a.seqmax == 256 else "-s%d" % a.seqmax
    res = {}
    if a.mode in ("speed", "all"):
        res["speed"] = bench_speed_native()
    if a.mode in ("train", "all"):
        print("\nTRAINING both arms, 2000 steps, mixed-length windows (32..256)")
        torch.manual_seed(2026)
        g = GlassNetLM(ffn_cls=GlassLayer, n_feat=2048, k=512).to(DEV)
        res["glass_train"] = train_native(g, name="glass")
        res["glass_val"] = val_eval(g)
        torch.save({"state_dict": g.state_dict()}, os.path.join(RUNS, "GLASSNET-NATIVE-glass%s.pt" % CKPT_TAG))
        del g; torch.cuda.empty_cache()
        torch.manual_seed(2026)
        b = GlassNetLM(ffn_cls=StandardFFN, n_feat=512).to(DEV)
        res["black_train"] = train_native(b, name="blackbox")
        res["black_val"] = val_eval(b)
        torch.save({"state_dict": b.state_dict()}, os.path.join(RUNS, "GLASSNET-NATIVE-blackbox%s.pt" % CKPT_TAG))
        print("glass val:", res["glass_val"], "| blackbox val:", res["black_val"])
        del b; torch.cuda.empty_cache()
    ck = os.path.join(RUNS, "GLASSNET-NATIVE-glass%s.pt" % CKPT_TAG)
    if a.mode in ("probe", "stress", "rollout", "all"):
        m = GlassNetLM(ffn_cls=GlassLayer, n_feat=2048, k=512).to(DEV)
        m.load_state_dict(torch.load(ck, map_location=DEV, weights_only=False)["state_dict"]); m.eval()
    if a.mode in ("probe", "all"):
        # context-accuracy boundary (the collapse table, AFTER RoPE)
        toks, recs = make_dialogue(220, 3)
        def ctx_of(n):
            o = []
            for r in recs[:n]:
                o += r["q"] + r["a"]
            return o
        res["boundary"] = []
        print("\nCONTEXT-ACCURACY TABLE (native RoPE model vs old NoPE 17/9/6/2):")
        for nhist in (0, 4, 8, 16, 32, 64, 128, 200):
            base = ctx_of(nhist); ok = 0
            for r in recs[200:220]:
                x = torch.tensor([base + r["q"]], device=DEV)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                    lg, _ = m(x)
                ans = []
                for _ in range(3):
                    nt = int(lg[0, -1].argmax()); ans.append(nt)
                    if nt == VOCAB - 1:
                        break
                    x = torch.cat([x, torch.tensor([[nt]], device=DEV)], 1)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                        lg, _ = m(x)
                ok += ans[:len(r["a"])] == r["a"]                # FULL answer match = old metric
            res["boundary"].append({"history_pairs": nhist, "ctx_tokens": len(base), "correct": ok})
            print("  history %3d pairs (ctx ~%4d tok): %2d/20 correct" % (nhist, len(base), ok))
    if a.mode in ("stress", "all"):
        res["stress"] = stress(m, teacher=a.teacher)
    if a.mode in ("rollout", "all"):
        import random
        rng = random.Random(21)
        qs = [q for q in (make_dialogue(5, 31)[1])]
        res["rollouts"] = []
        print("\nFULL-STACK X-RAY ROLLOUTS (native model):")
        for r in qs[:5]:
            res["rollouts"].append(decode_native(m, r["q"], show(r["q"])))
    json.dump(res, open(os.path.join(RUNS, "GLASSNET-NATIVE-RESULTS.json"), "w"), indent=1, default=float)
    print("\nsaved lens/runs/GLASSNET-NATIVE-RESULTS.json")


if __name__ == "__main__":
    main()
