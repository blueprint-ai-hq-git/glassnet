#!/usr/bin/env python3
"""build_shortbase2_pool.py - 2026-12-26: base pool10M + ~50% short direct-answer rows.

Why: docs/history/SHORT-STOP-LADDER.md. The first base-pool fix (build_shortbase_pool.py) put
1,555 short direct-answer rows into the pool = 11.79% of assistant rows = 22.0% of the chat
track in train_pool.py (chat = smol-magpie-ultra + oasst2 + short-direct). The SHORTBASE arm
on that pool still stopped on only 1 of 5 gate probes (lens/runs/shortbase_gate.txt), so the
next pre-registered lever is the short-direct SHARE of the chat track: 22% -> ~50%.

This script reuses the SAME class generators from build_shortbase_pool.py (same vocabulary,
same answer style, same MAX_ANS_TOK=24 cap, same gate-probe exclusion) and calls each one
several times with the same rng so that rng.sample / rng.choice draw fresh combinations.
Nothing is trained here; it only writes a new pool:

    data/pool10M_shortbase2/pool.jsonl = every pool10M row (byte-for-byte)
                                         + fresh short direct-answer rows (target ~50% of chat)

Rows that collide with an earlier row (same text) are dropped by the existing `seen` set.
NONE of the 5 gate probes in eval_speech.py is included verbatim (checked and printed).
Training note: POOL_VAL_FROM=data/pool10M/pool.jsonl keeps the held-out val identical.
"""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_shortbase_pool as B
from bpe import BPETokenizer

OUT_DIR = "data/pool10M_shortbase2"
OUT = os.path.join(OUT_DIR, "pool.jsonl")

# how many times to call each generator (different rng draws -> different question/answer combos)
CALLS = {
    "greeting": 8,
    "name": 8,
    "tell": 8,
    "arith": 4,
    "capital": 6,
    "fact": 6,
}


def main():
    rng = random.Random(20261226_2)
    tok = BPETokenizer.load("data/chat/tokenizer.json")

    base_rows, base_raw = [], []
    with open(B.BASE, encoding="utf-8") as f:
        for line in f:
            base_raw.append(line if line.endswith("\n") else line + "\n")
            base_rows.append(json.loads(line))
    base_texts = {r["text"] for r in base_rows}

    gens = {"greeting": B.greeting_rows, "name": B.name_rows, "tell": B.tell_rows,
            "arith": B.arith_rows, "capital": B.capital_rows, "fact": B.fact_rows}
    cand = []
    for key, gen in gens.items():
        for _ in range(CALLS[key]):
            cand.extend(gen(rng))

    new_rows, seen, dropped, probe_hits = [], set(), 0, []
    for q, a in cand:
        q, a = q.strip(), a.strip()
        if not q or not a:
            dropped += 1
            continue
        if any(q.lower() == p or q.lower().startswith(p) for p in B.GATE_PROBES):
            probe_hits.append(q)
            continue
        text = "<user> %s\n<assistant> %s<eos>" % (q, a)
        if text in seen or text in base_texts:
            dropped += 1
            continue
        ans_ids = tok.encode(a, add_bos=False)
        if len(ans_ids) > B.MAX_ANS_TOK or len(ans_ids) == 0:
            dropped += 1
            continue
        seen.add(text)
        ids = tok.encode(text, add_bos=False)
        new_rows.append({"src": B.SRC, "lic": B.LIC, "text": text, "ntok": len(ids),
                         "kind": "generalize", "ans_ntok": len(ans_ids)})

    out_rows = base_rows + new_rows
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for line in base_raw:          # base rows copied BYTE-FOR-BYTE
            f.write(line)
        for r in new_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, OUT)

    ans = np.array([r["ans_ntok"] for r in new_rows])
    ntok = np.array([r["ntok"] for r in new_rows])
    add_tok = int(sum(r["ntok"] for r in new_rows))
    base_tok = int(sum(r["ntok"] for r in base_rows))
    lines = sum(1 for _ in open(OUT, encoding="utf-8"))
    assert lines == len(out_rows), (lines, len(out_rows))
    present = [p for p in B.GATE_PROBES
               if any(r["text"].lower().startswith("<user> " + p) for r in new_rows)]
    # chat-track share as train_pool.py builds it: smol-magpie-ultra + oasst2 + short-direct
    chat_base = sum(1 for r in base_rows if r.get("src") in ("smol-magpie-ultra", "oasst2"))
    chat_share = 100.0 * len(new_rows) / (chat_base + len(new_rows))
    asst_share = 100.0 * len(new_rows) / (len(base_rows) * 0.859 + len(new_rows))
    meta = {
        "base": B.BASE, "base_rows": len(base_rows), "base_tokens": base_tok,
        "new_src": B.SRC, "new_rows": len(new_rows), "new_tokens": add_tok,
        "total_rows": len(out_rows), "total_tokens": base_tok + add_tok,
        "calls": CALLS, "max_ans_tok": B.MAX_ANS_TOK,
        "ans_tok_median": float(np.median(ans)), "ans_tok_p90": float(np.percentile(ans, 90)),
        "ans_tok_max": int(ans.max()), "row_tok_median": float(np.median(ntok)),
        "dropped": dropped, "gate_probe_hits": probe_hits, "gate_probes_present": present,
        "chat_base_rows": chat_base, "chat_short_share_pct": round(chat_share, 2),
        "assistant_short_share_pct": round(asst_share, 2),
        "note": "train with POOL_VAL_FROM=data/pool10M/pool.jsonl so held-out val stays identical",
    }
    json.dump(meta, open(os.path.join(OUT_DIR, "meta.json"), "w"), indent=1)

    print("base rows=%d (%d tok)  new rows=%d (%d tok)  total rows=%d (%d tok)"
          % (len(base_rows), base_tok, len(new_rows), add_tok, len(out_rows), base_tok + add_tok))
    print("new answer tokens: median %.1f p90 %.1f max %d (cap %d)"
          % (np.median(ans), np.percentile(ans, 90), ans.max(), B.MAX_ANS_TOK))
    print("chat base rows=%d -> chat-track short share %.2f%% (assistant rows %.2f%%)"
          % (chat_base, chat_share, asst_share))
    print("dropped=%d  gate_probe_hits=%d  gate_probes_present=%s"
          % (dropped, len(probe_hits), present))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
