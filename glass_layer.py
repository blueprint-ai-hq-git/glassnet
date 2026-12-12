#!/usr/bin/env python3
"""glass_layer.py - 100% Transparent Custom FFN replacement (owner order, 2026-12-12 morning).

glassnet_moe.py is FROZEN until this layer is proven on a regular small model. No MoE anywhere here.

CORE MATH (hard top-K sparse gated FFN, every non-active feature EXACTLY 0.0):
    pre   = x @ W1 + b1                       # (T, F) raw feature pre-activations
    ids   = top-K of |pre| per token          # HARD selection - everything else is zeroed
    vals  = pre[ids]                          # exact values of the active features
    gate  = sigmoid(g_scale * vals)           # gated interaction, learnable scalar g_scale
    u     = scatter(gate * vals, ids)         # (T, F) sparse: K non-zero entries per token
    y     = u @ W2 + b2                       # only active W2 columns contribute
Backward flows only through the K selected features (hard top-k, like MoE routing without routing).

X-RAY (owner rule: transparency, NOT forced honesty - if the layer sneaks info through the residual,
the X-Ray MEASURES it instead of hiding it):
    per token: exact active feature ids, exact vals, exact gates, each feature's contribution vector
    norm to the output, and residual ratio ||y|| / ||LN(x)|| - if the ratio is tiny, the layer is
    "hiding" in the residual stream and the number says so.

RUN:  /home/yahya/hermes-env/bin/python glass_layer.py        # 3 arms + lie detector + drift trace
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

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FP = {"demo": 0}.get("x", None)


def mult8(x):
    assert x % 8 == 0
    return x


class GlassLayer(nn.Module):
    def __init__(self, d, n_feat, k, g_scale=1.0):
        super().__init__()
        self.d, self.n_feat, self.k = mult8(d), mult8(n_feat), int(k)
        self.W1 = nn.Linear(d, n_feat, bias=True)
        self.W2 = nn.Linear(n_feat, d, bias=True)
        self.g_scale = nn.Parameter(torch.tensor(float(g_scale)))

    def forward(self, x, ablate=None):
        """x: (B,T,d). ablate: optional {t: ids} to FORCE those features to 0 (the lie detector).
        Returns (y_sparse, xray)."""
        B, T, d = x.shape
        pre = self.W1(x)                                     # (B,T,F)
        vals, ids = pre.topk(self.k, dim=-1)                 # (B,T,K) hard top-K by value
        gate = torch.sigmoid(self.g_scale * vals)
        active = gate * vals                                 # gated interaction val*gate
        u = torch.zeros_like(pre)
        u.scatter_(-1, ids, active)
        if ablate is not None:                               # lie detector: zero reported features
            for b in range(B):
                for t, ids_t in ablate.items():
                    bad = ids[b, t][torch.isin(ids[b, t], ids_t.to(ids.device))]
                    if bad.numel():
                        u[b, t] = u[b, t].index_fill(0, bad, 0.0)
        y = self.W2(u)
        col_norm = torch.linalg.norm(self.W2.weight, dim=0)  # (F,)
        xray = {"ids": ids[0, -1].tolist(), "vals": vals[0, -1].tolist(),
                "gates": [round(float(g), 4) for g in gate[0, -1].tolist()],
                "contrib_norms": (active[0, -1] * col_norm[ids[0, -1]]).tolist(),   # per active feature: |val*gate| * ||W2[:,id]||
                "residual_ratio": (torch.linalg.norm(y[0], dim=-1) /
                                   (torch.linalg.norm(x[0], dim=-1) + 1e-9)).mean().item()}
        return y, xray


class StandardFFN(nn.Module):
    """The matched black-box control: same block shape, plain GELU FFN, no sparsity, no X-Ray."""
    def __init__(self, d, n_feat):
        super().__init__()
        self.W1 = nn.Linear(d, mult8(n_feat), bias=True)
        self.W2 = nn.Linear(mult8(n_feat), d, bias=True)

    def forward(self, x, ablate=None):
        return self.W2(F.gelu(self.W1(x))), None


class Block(nn.Module):
    def __init__(self, d, n_heads, ffn_cls, **ffn_kw):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n_heads = n_heads
        self.ln2 = nn.LayerNorm(d)
        self.ffn = ffn_cls(d, **ffn_kw)

    def attention(self, x, want_xray=False):
        B, T, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [t.view(B, T, self.n_heads, d // self.n_heads).transpose(1, 2) for t in (q, k, v)]
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.n_heads)
        sc = sc.masked_fill(torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1), float("-inf"))
        probs = torch.softmax(sc, -1)                                   # (B,H,T,T) EXACT head weights
        att = probs @ v                                                 # (B,H,T,hd)
        out = self.proj(att.transpose(1, 2).reshape(B, T, d))
        if want_xray:
            # per-head EXACT contribution at the last token: proj columns of that head times its att vector
            hd = d // self.n_heads
            last = att[:, :, -1]                                        # (B,H,hd)
            W = self.proj.weight                                        # (d, d); columns grouped by head
            contrib = torch.einsum("ohd,ohd->oh", last,
                                   W.view(d, self.n_heads, hd).permute(1, 2, 0)[None].expand(B, -1, -1, -1))
            top_tok = probs[:, :, -1].argsort(-1, descending=True)       # which past tokens each head read
            return out, {"attn_probs_last": probs[:, :, -1].detach(), "head_contrib": contrib[0].detach(),
                         "top_tokens": top_tok[:, :, :3].detach(), "hd": hd}
        return out, None

    def forward(self, x, ablate=None, ablate_attn=None, want_xray=False):
        x_in = x
        att, axr = self.attention(self.ln1(x), want_xray=want_xray)
        if ablate_attn is not None:                                     # causal lie detector on attention
            for t, heads in ablate_attn.items():
                att = att.clone()
                hd = att.shape[-1] // self.n_heads
                for h in heads:
                    att[:, t, h * hd:(h + 1) * hd] = 0.0
        x = x + att
        f, xray = self.ffn(self.ln2(x), ablate)
        x = x + f
        if want_xray:                                                   # residual stream: who carried what
            xray = xray or {}
            xray.update({
                "attn": axr,
                "x_in_norm": torch.linalg.norm(x_in[0, -1]).item(),
                "attn_out_norm": torch.linalg.norm(att[0, -1]).item(),
                "ffn_out_norm": torch.linalg.norm(f[0, -1]).item(),
                "attn_share": (torch.linalg.norm(att[0, -1]) / (torch.linalg.norm(x_in[0, -1]) + 1e-9)).item(),
                "ffn_share": (torch.linalg.norm(f[0, -1]) / (torch.linalg.norm(x_in[0, -1]) + 1e-9)).item()})
        return x, xray


class TinyLM(nn.Module):
    """Regular small decoder-only Transformer - NO MoE, exactly what the owner asked for."""
    def __init__(self, vocab=64, d=128, n_layers=2, n_heads=4, ffn_cls=StandardFFN, **ffn_kw):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, n_heads, ffn_cls, **ffn_kw) for _ in range(n_layers)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx, ablate=None, ablate_attn=None, want_xray=False):
        """ablate_attn: {LAYER: {pos: [heads]}} - layer-scoped, so per-layer attribution cannot bleed."""
        h = self.emb(idx)
        xrays = []
        for li, blk in enumerate(self.blocks):
            h, xr = blk(h, ablate, (ablate_attn or {}).get(li), want_xray)
            xrays.append(xr)
        return self.head(self.lnf(h)), xrays

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def n_active_params_per_token(self, ffn_cls_name):
        """Active weight params touching one token: W1 rows + W2 cols actually used + attention (all)."""
        d = self.blocks[0].ffn.W1.in_features
        if ffn_cls_name == "GlassLayer":
            f_active = self.blocks[0].ffn.k
        else:
            f_active = self.blocks[0].ffn.W1.out_features
        n_layers = len(self.blocks)
        attn = n_layers * 4 * d * d
        ffn = n_layers * f_active * 2 * d
        return attn + ffn


# ---------------------------------------------------------------- data: the "sum language"
def make_data(n, seq=32, vocab=64, seed=0):
    """Token at t = (t-1 + t-2) mod vocab after a random 2-token seed - a rule the models must find.
    val loss/acc on held-out sequences; nobody is told the rule (that is the point of a fair race)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (n, 2), generator=g)
    for t in range(2, seq):
        x = torch.cat([x, (x[:, -1] + x[:, -2]) % vocab.unsqueeze(0) if False else ((x[:, -1] + x[:, -2]) % vocab).unsqueeze(1)], dim=1)
    return x


def train_arm(model, steps=400, batch=32, seq=32, vocab=64, lr=1e-3, seed=0, log_path=None):
    tr = make_data(4096, seq, vocab, seed)
    va = make_data(512, seq, vocab, seed + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEV == "cuda"))
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for step in range(steps):
        ids = tr[torch.randint(0, len(tr), (batch,), generator=g)].to(DEV)
        idx, tgt = ids[:, :-1], ids[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
            logits, _ = model(idx)
            loss = F.cross_entropy(logits.reshape(-1, vocab), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if log_path and step % 50 == 0:
            train_xray(log_path, step, {"loss": float(loss), "batch_rule_violation": int((idx[:, -1] != (idx[:, -2] + idx[:, -3]) % vocab).sum())})
    model.eval()
    va = va.to(DEV)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        logits, _ = model(va[:, :-1])
        vl = F.cross_entropy(logits.reshape(-1, vocab), va[:, 1:].reshape(-1))
        acc = (logits.argmax(-1) == va[:, 1:]).float().mean().item()
    return {"train_loss": float(loss), "val_loss": float(vl), "val_acc": acc,
            "seconds": round(time.time() - t0, 1)}


RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lens", "runs")


def train_xray(path, step, stats):
    rec = {"step": step, "ts": time.time(), **stats}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


# ---------------------------------------------------------------- causal ablation lie detector
def lie_detector(model, va, vocab=64, n=64):
    """Zero the EXACT features the X-Ray reports as active on eval samples; if the target logit barely
    moves, the X-Ray was decoration and something IS hiding. Measured, not narrated."""
    model.eval()
    ids = va[:n].to(DEV)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        logits, xrays = model(ids[:, :-1])
        base_loss = F.cross_entropy(logits.reshape(-1, vocab), ids[:, 1:].reshape(-1)).item()
        tgt_logit = logits[:, -1].gather(-1, ids[:, -1][:, None]).mean().item()
        # ablate the last token's active features in BOTH layers (the X-Ray's own report);
        # keys index the MODEL INPUT (length seq-1), not the raw sequence
        L = ids.shape[1] - 1
        ablate = {L - 2: torch.tensor(xrays[0]["ids"], device=ids.device),
                  L - 1: torch.tensor(xrays[1]["ids"], device=ids.device)}
        logits2, xrays2 = model(ids[:, :-1], ablate=ablate)
        abl_loss = F.cross_entropy(logits2.reshape(-1, vocab), ids[:, 1:].reshape(-1)).item()
        tgt_logit2 = logits2[:, -1].gather(-1, ids[:, -1][:, None]).mean().item()
        # ATTENTION lie detector: zero ALL attention output at the last two positions, per layer scoped
        heads = list(range(model.blocks[0].n_heads))
        abl_attn = {li: {L - 2: heads, L - 1: heads} for li in range(len(model.blocks))}
        logits3, _ = model(ids[:, :-1], ablate=ablate, ablate_attn=abl_attn)
        attn_only_loss = F.cross_entropy(logits3.reshape(-1, vocab), ids[:, 1:].reshape(-1)).item()
        attn_tgt = logits3[:, -1].gather(-1, ids[:, -1][:, None]).mean().item()
        # EVERYTHING X-Rayed ablated: features + attention -> what survives in residual+embedding
        everything_survives = logits3[:, -1].gather(-1, ids[:, -1][:, None]).mean().item()
        # mean loss dilutes a 2-position ablation - judge the ABLATED positions directly
        pos_loss = F.cross_entropy(logits[:, -2:].reshape(-1, vocab), ids[:, -2:].reshape(-1)).item()
        abl_pos_loss = F.cross_entropy(logits2[:, -2:].reshape(-1, vocab), ids[:, -2:].reshape(-1)).item()
        real = (tgt_logit - tgt_logit2) > 1.0 or (abl_pos_loss - pos_loss) > 0.5
        verdict = "X-RAY CAUSALLY REAL (FFN features)" if real else "FEATURES NOT CARRYING THE ANSWER"
        return {"base_loss": round(base_loss, 4), "ablated_loss": round(abl_loss, 4),
                "loss_break": round(abl_loss - base_loss, 4),
                "ablated_pos_loss": round(pos_loss, 4), "pos_loss_after_ablation": round(abl_pos_loss, 4),
                "pos_loss_break": round(abl_pos_loss - pos_loss, 4),
                "target_logit": round(tgt_logit, 4), "target_logit_ablated": round(tgt_logit2, 4),
                "logit_drop": round(tgt_logit - tgt_logit2, 4), "verdict": verdict,
                "attention_ablated_logit": round(attn_tgt, 4),
                "attention_drop": round(tgt_logit - attn_tgt, 4),
                "attention_loss": round(attn_only_loss, 4),
                "survives_after_all_reported_ablated": round(everything_survives, 4),
                "honest_note": "features + attention are X-Rayed; whatever survives THEIR ablation sits in "
                               "embedding+residual (the last hiding spot, now measured)"}


# ---------------------------------------------------------------- chat drift (frozen weights)
def drift_trace(model, vocab=64, turns=12, seq=32):
    """Frozen weights, turn-by-turn: how the active neuron set shifts while just chatting."""
    model.eval()
    x = make_data(1, seq + turns, vocab, 99).to(DEV)
    prev = None
    rows = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        for t in range(turns):
            window = x[:, t:t + seq]
            logits, xrays = model(window[:, :-1])
            ids_now = set(xrays[0]["ids"])           # last token's active features, layer 0
            vals_now = xrays[0]["vals"]
            jac = (len(ids_now & prev) / max(len(ids_now | prev), 1)) if prev is not None else float("nan")
            rows.append({"turn": t, "active_k": len(ids_now), "jaccard_vs_prev": round(jac, 3),
                         "mean_abs_val": round(sum(abs(v) for v in vals_now) / len(vals_now), 4),
                         "residual_ratio": round(xrays[0]["residual_ratio"], 4)})
            prev = ids_now
    return rows


ARMS = [
    ("blackbox_ffn", StandardFFN, dict(n_feat=512)),
    ("glass_param_matched_F512_K16", GlassLayer, dict(n_feat=512, k=16)),
    ("glass_active_matched_F2048_K512", GlassLayer, dict(n_feat=2048, k=512)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--mode", default="long", choices=["long", "sweep", "all"])
    ap.add_argument("--ckpt", default=os.path.join(RUNS, "GLASSLAYER-BEST.pt"))
    a = ap.parse_args()
    torch.manual_seed(2026)
    print("GPU: %s | fp16 autocast + GradScaler | task: sum-language (rule hidden from all arms)"
          % (torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu"))
    results = {}

    def run_arm(name, cls, kw, batch=32, steps=None, save=False):
        torch.manual_seed(2026)
        model = TinyLM(ffn_cls=cls, **kw).to(DEV)
        act = model.n_active_params_per_token(cls.__name__)
        r = train_arm(model, steps=steps or a.steps, batch=batch,
                      log_path=os.path.join(RUNS, "GLASSLAYER-TRAINING-XRAY-%s.jsonl" % name))
        r.update({"total_params": model.n_params(), "active_per_token": act})
        print("%-34s batch %3d | total %6.2fM | active/tok %6.2fM | val_loss %.4f | val_acc %.4f | %s s"
              % (name, batch, model.n_params() / 1e6, act / 1e6, r["val_loss"], r["val_acc"], r["seconds"]))
        if cls is GlassLayer:
            lie = lie_detector(model, make_data(512, 32, 64, 1))
            r["lie"] = lie
            print("   LIE DETECTOR: ffn logit drop %.3f | attention drop %.3f | after ALL reported ablated, "
                  "target logit %.3f survives | verdict: %s"
                  % (lie["logit_drop"], lie["attention_drop"],
                     lie["survives_after_all_reported_ablated"], lie["verdict"]))
            if save:
                torch.save({"state_dict": model.state_dict(),
                            "cfg": {"ffn": "GlassLayer", **kw, "d": 128, "n_layers": 2}}, a.ckpt)
                print("   checkpoint saved:", a.ckpt)
        if DEV == "cuda":
            r["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
        results[name] = r
        return model

    if a.mode in ("long", "all"):
        run_arm("blackbox_ffn_2000", StandardFFN, dict(n_feat=512), batch=32)
        run_arm("glass_active_matched_2000", GlassLayer, dict(n_feat=2048, k=512), batch=32, save=True)
    if a.mode in ("sweep", "all"):
        for b in (4, 8, 12, 16, 24, 32, 48, 64, 96, 128):
            run_arm("glass_sweep_b%d" % b, GlassLayer, dict(n_feat=2048, k=512), batch=b)
    path = os.path.join(RUNS, "GLASSLAYER-HEADTOHEAD.json")
    json.dump(results, open(path, "w"), indent=1, default=float)
    print("\nsaved", path)


if __name__ == "__main__":
    main()
