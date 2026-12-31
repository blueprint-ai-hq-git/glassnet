#!/usr/bin/env python3
"""explain_chat.py - explain() for the 100M chat model (GlassNetCtx).

Answers the question "why did it say that" with a CAUSAL test, not a story:
  1. PRE-ANSWER  what the model believed before it spoke (top-5 next tokens + probability).
  2. PATH        per layer: the GlassLayer features that fired at the answer position,
                 ranked by their contribution (|val*gate| * ||W2 column||), with gate and id.
                 Global layers also report which memory slots (earlier tokens) were read.
  3. NECESSITY   switch OFF exactly those reported features -> does the answer token's
                 logit move?  Measured drop, and the new top-1 token.
  4. CONTROL     switch OFF the same number of RANDOM active features -> drop for comparison.
  5. SUFFICIENCY keep ONLY the reported features (switch every other active feature off) ->
                 does the answer survive?
  6. VERDICT     X-RAY CAUSALLY REAL / DECORATION, printed with all the numbers.

Uses the new ablate_feats hook in glassnet_ctx.py (2026-12-28). Default path is untouched:
with ablate_feats=None the logits are byte-identical to before the edit (sha 141e8bda...).

Usage:
  python explain_chat.py [--ckpt lens/runs/roll-BIG2-100M/best.pt] [--size 100M]
                         [--q "What is 2 + 2?"] [--top 4]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glassnet_ctx import GlassNetCtx

EOS, USER, ASSIST = 2, 3, 4
QS_DEFAULT = ["What is 2 + 2?", "What is the capital of France?", "hi, how are you today?"]
NAMES_PATH = "lens/runs/CTX-FEATURE-NAMES-VERIFIED.json"  # 2026-12-31: 26,293 of 49,152 (53.5%)
if not os.path.exists(NAMES_PATH):                        # names that SURVIVED fresh text
    NAMES_PATH = "lens/runs/CTX-FEATURE-NAMES-MERGED.json"  # candidates (42,636), unverified
if not os.path.exists(NAMES_PATH):
    NAMES_PATH = "lens/runs/CTX-FEATURE-LIFT.json"        # old 5,165-name table (BIG2 ckpt)
CTX_NAMES_PATH = "lens/runs/CTX-FEATURE-CONTEXT.json"


def _load_table(path):
    try:
        d = json.load(open(path))
    except Exception:
        return {}
    out = {}
    for li, rows in d.get("per_layer", {}).items():
        out[int(li)] = {int(r["feature"]): r for r in rows}
    return out


def load_names(path=NAMES_PATH):
    """feature NAMES measured by lift (name_features_lift.py): layer -> id -> dict."""
    return _load_table(path)


def load_ctx_names(path=CTX_NAMES_PATH):
    """context names (name_features_context.py): layer -> id -> dict with prev/cur/next offset."""
    return _load_table(path)


def name_of(names, li, fid, ctx=None):
    r = (names.get(li) or {}).get(int(fid))
    if r:
        # shift: 0 = the token itself, -1 = the token just before it, +1 = just after (2026-12-31)
        sh = int(r.get("shift", 0) or 0)
        where = ("fires mostly on token %r" if sh == 0 else
                 ("fires mostly on the token just BEFORE %r" if sh < 0 else
                  "fires mostly on the token just AFTER %r"))
        return (where + " (lift %.1fx, held-out share %.2f)") % (
            r["token_str"], r["lift"], r["check_share"])
    c = (ctx or {}).get(li, {}).get(int(fid))
    if c and c.get("stable"):
        off = {"prev": "just before", "cur": "on", "next": "just after"}.get(c["offset"], c["offset"])
        return "fires %s token %r (lift %.1fx, held-out share %.2f)" % (
            off, c["token_str"], c["lift"], c["check_share"])
    return "unnamed"


def show(tok, i):
    s = tok.decode([i]).strip()
    return repr(s) if s else ("<eos>" if i == EOS else ("<user>" if i == USER else
                                                         ("<assistant>" if i == ASSIST else "id%d" % i)))


def explain_one(m, tok, q, k_top=4, dev="cuda", seed=0, names=None, ctx_names=None):
    if names is None:
        names = load_names()
    if ctx_names is None:
        ctx_names = load_ctx_names()
    ids = tok.encode("<user> " + q + "<assistant>", add_bos=False)
    x = torch.tensor(ids, device=dev).unsqueeze(0)
    T = x.shape[1]
    last = T - 1
    with torch.no_grad():
        logits, xrays = m.forward_train(x, want_xray=True)
    lg = logits[0, last].float()
    pr = torch.softmax(lg, -1)
    top5 = torch.topk(pr, 5)
    ans = int(top5.indices[0])
    base_logit = float(lg[ans])

    print("\n" + "=" * 78)
    print("QUESTION: %s" % q)
    print("=" * 78)
    print("[1] PRE-ANSWER  top-5 next tokens:")
    for i in range(5):
        print("      %-12s %5.1f%%   (raw score %.3f)" % (
            show(tok, int(top5.indices[i])), 100 * float(top5.values[i]), float(lg[top5.indices[i]])))
    print("    -> it said %s (score %.3f)" % (show(tok, ans), base_logit))

    # ---- [2] PATH: top features per layer by contribution
    per_layer = {}
    print("\n[2] PATH  top %d features per layer at the answer position" % k_top)
    for li in range(m.n_layers):
        xr = xrays[li]
        if not xr:
            continue
        ids_l = xr.get("ids")
        gates = xr.get("gates")
        contrib = xr.get("contrib_norms")
        if ids_l is None:
            continue
        c = np.asarray(contrib[:len(ids_l)], dtype=np.float64)
        order = np.argsort(-c)[:k_top]
        rows = []
        for j in order:
            rows.append((int(ids_l[j]), float(gates[j]), float(c[j])))
        per_layer[li] = rows
        aa = xr.get("attn") or {}
        kind = aa.get("kind", "?")
        extra = ""
        pp = aa.get("attn_probs_last")
        if kind == "global" and pp is not None:
            p = pp[0].float()
            pm = p[:, last, :].mean(0) if p.dim() == 3 else p.mean(0).mean(0)
            c0 = int(aa.get("chunk_start", 0) or 0)
            tv, ti = pm.topk(min(3, pm.numel()))
            extra = " | read: " + ", ".join(
                "tok#%d %s %d%%" % (c0 + int(j), show(tok, ids[c0 + int(j)]) if 0 <= c0 + int(j) < T else "?",
                                    round(100 * float(v))) for v, j in zip(tv, ti))
        elif kind == "local" and pp is not None:
            p = pp[0].float()
            pm = p.mean(0) if p.dim() == 2 else p.mean(0).mean(0)
            tv, ti = pm.topk(min(3, pm.numel()))
            extra = " | read: " + ", ".join(
                "%s %d%%" % (show(tok, ids[int(j)]) if int(j) < T else "?", round(100 * float(v)))
                for v, j in zip(tv, ti))
        print("  L%d (%s)%s" % (li, kind, extra))
        for fid, g, cn in rows:
            print("       feature #%-5d gate %.2f  contribution %.2f  | %s"
                  % (fid, g, cn, name_of(names, li, fid, ctx_names)))

    # ---- [3] NECESSITY: ablating the reported features
    ab = {}
    for li, rows in per_layer.items():
        ab[li] = {last: torch.tensor([r[0] for r in rows], dtype=torch.long, device=dev)}
    with torch.no_grad():
        lg2 = m.forward_train(x, ablate_feats=ab)[0][0, last].float()
    nec_drop = base_logit - float(lg2[ans])
    nec_top = int(lg2.argmax())
    print("\n[3] NECESSITY  the reported features switched OFF:")
    print("    answer %s score %.3f -> %.3f   drop %.3f   new top-1 %s"
          % (show(tok, ans), base_logit, float(lg2[ans]), nec_drop, show(tok, nec_top)))

    # ---- [4] CONTROL: same count of random active features per layer
    rng = np.random.default_rng(seed)
    ctl = {}
    for li in range(m.n_layers):
        xr = xrays[li]
        if not xr or xr.get("ids") is None:
            continue
        allids = np.asarray(xr["ids"])
        k = len(per_layer.get(li, []))
        if k == 0:
            continue
        pick = rng.choice(allids, size=min(k, len(allids)), replace=False)
        ctl[li] = {last: torch.tensor(pick.tolist(), dtype=torch.long, device=dev)}
    with torch.no_grad():
        lg3 = m.forward_train(x, ablate_feats=ctl)[0][0, last].float()
    ctl_drop = base_logit - float(lg3[ans])
    print("[4] CONTROL    same number of RANDOM active features off:")
    print("    drop %.3f   (reported-features drop is %.3fx the control)"
          % (ctl_drop, (nec_drop / ctl_drop) if abs(ctl_drop) > 1e-9 else float("inf")))

    # ---- [5] SUFFICIENCY: keep ONLY the reported features
    suf = {}
    for li in range(m.n_layers):
        xr = xrays[li]
        if not xr or xr.get("ids") is None:
            continue
        allids = [int(v) for v in xr["ids"]]
        keep = {r[0] for r in per_layer.get(li, [])}
        others = [v for v in allids if v not in keep]
        if others:
            suf[li] = {last: torch.tensor(others, dtype=torch.long, device=dev)}
    with torch.no_grad():
        lg4 = m.forward_train(x, ablate_feats=suf)[0][0, last].float()
    suf_score = float(lg4[ans])
    print("[5] SUFFICIENCY  only the reported features left on:")
    print("    answer score %.3f (was %.3f) -> %s   (top-1 now %s)"
          % (suf_score, base_logit, "SURVIVES" if suf_score > 0.5 * base_logit else "dropped",
             show(tok, int(lg4.argmax()))))

    real = (nec_drop > 0.25 * abs(base_logit)) or (nec_drop > 3 * max(ctl_drop, 1e-6))
    share = 100.0 * nec_drop / base_logit if base_logit else float("nan")
    print("\n[6] VERDICT: reported top-%d-per-layer features carry %.1f%% of the answer score "
          "(drop %.3f of %.3f); control %.3f" % (k_top, share, nec_drop, base_logit, ctl_drop))
    if share >= 25.0:
        print("    -> X-RAY CAUSALLY REAL: the reported features carry a quarter or more of the score")
    elif nec_drop > 5 * max(ctl_drop, 1e-6) and share >= 1.0:
        print("    -> DIRECTIONAL: the reported features are the right ones (control ~0) but they carry"
              " only %.1f%% of the score; the magnitude is spread over the 1,024 active features"
              " (see explain_sweep.py for the sweep)" % share)
    else:
        print("    -> NOT CARRYING: switching the reported features off does not move the answer"
              " (decoration at this depth)")
    return {"q": q, "answer_token": ans, "answer": tok.decode([ans]).strip(),
            "base_logit": base_logit, "necessity_drop": nec_drop, "control_drop": float(ctl_drop),
            "share_pct": share, "verdict": bool(real),
            "top_features": {str(k): v for k, v in per_layer.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="lens/runs/roll-BIG2-100M/best.pt")
    ap.add_argument("--size", default="100M")
    ap.add_argument("--q", default=None)
    ap.add_argument("--top", type=int, default=4)       # features per layer
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = GlassNetCtx(5656, a.size)
    m.load_state_dict(ck["state_dict"])
    m = m.to(dev).eval()
    print("checkpoint %s | step %s | best_val %s | device %s"
          % (a.ckpt, ck.get("step"), ck.get("best_val"), dev))

    qs = [a.q] if a.q else QS_DEFAULT
    out = []
    for q in qs:
        out.append(explain_one(m, tok, q, k_top=a.top, dev=dev))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
        print("\nsaved", a.out)


if __name__ == "__main__":
    main()
