#!/usr/bin/env python3
"""build_short_conv24.py - 2026-12-26: cap-24-token variant of the conversational short pool.

Why: with EOS weight 1/4/16 the held-out CE improved (3.2965 -> 3.2608 -> 3.2495) but stop_by_eos
stuck at 1/5 -> 2/5 -> 2/5, and the probes that fail are the ones where the model falls into a
templated repeat loop ("Here are some of the most popular options for your friends. ..."). The two
probes that DO stop are answered in one short sentence. In this pool an <eos> is ~1 in 26 answer
tokens; capping answers at 24 tokens (rows kept only if ans_ntok <= 24) raises the <eos> share and
keeps the short single-sentence answers. Nothing is re-tokenised: rows come from
data/pool_short_conv/chat_short_conv.jsonl as built.
"""
import json, os, sys
import numpy as np

SRC = "data/pool_short_conv/chat_short_conv.jsonl"
OUT = "data/pool_short_conv24/chat_short_conv24.jsonl"
CAP = 24
rows = [json.loads(l) for l in open(SRC, encoding="utf-8")]
sub = [r for r in rows if r["ans_ntok"] <= CAP]
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    for r in sub:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
from collections import Counter
c = Counter(r["src"] for r in sub)
a = np.array([r["ans_ntok"] for r in sub])
print("rows", len(sub), "of", len(rows), "per src", dict(c))
print("answer tokens: median %.1f p90 %.1f max %d" % (np.median(a), np.percentile(a, 90), a.max()))
print("eos share of answer tokens: %.3f (was %.3f)" % (
    sum(1 for _ in sub) / a.sum(), len(rows) / np.array([r["ans_ntok"] for r in rows]).sum()))
json.dump({"rows": len(sub), "of": len(rows), "cap": CAP, "per_src": dict(c),
           "ans_tok_median": float(np.median(a))}, open(os.path.dirname(OUT) + "/meta.json", "w"), indent=1)
