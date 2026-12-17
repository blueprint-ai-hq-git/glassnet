#!/usr/bin/env python3
"""audit_data.py - STEP-2 root-cause evidence (read-only, CPU): decoded examples, masks,
skip>2560 distribution, csqa template share, and the sampler-replay proof."""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_whole import WholeSampler, load_whole_corpus, CHAT
from bpe import BPETokenizer

OUT = {}
tok = BPETokenizer.load(os.path.join(CHAT, "tokenizer.json"))
corpus = load_whole_corpus(tok)

chat = [e for e in corpus if e["kind"] == "chat"]
csqa = [e for e in corpus if e["kind"] == "csqa"]
book = [e for e in corpus if e["kind"] == "book"]
OUT["corpus_counts"] = {"chat": len(chat), "csqa": len(csqa), "book": len(book)}

def mask_of(e):
    return np.array(e["flags"][1:], dtype=np.float32)  # same shift as the trainer

lines = []
for label, pool in (("chat", chat), ("csqa", csqa)):
    for i in (0, 1):
        e = pool[i]
        m = mask_of(e)
        u = sorted(set(e["flags"]))
        dec = tok.decode(e["ids"][:220])
        lines.append("[%s #%d] len(ids)=%d | mask.sum()=%d (%.0f%% of targets) | flag values %s"
                     % (label, i, len(e["ids"]), int(m.sum()), 100 * m.mean(), u))
        lines.append("  decoded[:220]: %r" % dec[:400])
        ft = [t for t, f in zip(e["ids"][1:], m) if f == 1.0]
        lines.append("  flagged-1 target tokens decode: %r" % (tok.decode(ft[:60])[:250],))
OUT["samples"] = "\n".join(lines)
print(OUT["samples"], "\n")

lens = np.array([len(e["ids"]) for e in chat])
skipped = int((lens > 2560).sum())
OUT["chat_skip_2560"] = {"count": skipped, "share_pct": round(100 * skipped / len(chat), 2),
                         "p50": int(np.median(lens)), "p90": int(np.percentile(lens, 90)),
                         "max": int(lens.max()), "tokens_lost_pct":
                         round(100 * lens[lens > 2560].sum() / lens.sum(), 1)}
print("chat skip>2560:", OUT["chat_skip_2560"], "\n")

# csqa template share: how many answer tokens are pure template ("A. " prefix / structure)?
tmpl_tok = 0
ans_tok = 0
for e in csqa[:2000]:
    m = mask_of(e)
    ids_t = e["ids"][1:]
    flagged = [t for t, f in zip(ids_t, m) if f == 1.0]
    if not flagged:
        continue
    ans_tok += len(flagged)
    s = tok.decode(flagged)
    head = s[:4]                                  # "A. ", "B. " ...
    if re.match(r"^[A-J]\. ", s):
        tmpl_tok += len(tok.encode(head, add_bos=False))
OUT["csqa_template_share_pct"] = round(100 * tmpl_tok / max(1, ans_tok), 2)
print("csqa: %.2f%% of flagged answer tokens are the 'X. ' template prefix\n"
      % OUT["csqa_template_share_pct"])

# REPLAY PROOF: identical rows across sessions
chain = open("lens/runs/distill-chain.log").read()
sess_rows = {}
cur = None
for l in open("lens/runs/distill-b08-s1/boot.log"):
    m = re.match(r"\[(\d[\d:.]*)\] (BOOT marker|RESUMED)", l)
    if m and m.group(2) == "BOOT marker":
        cur = m.group(1)
    sm = re.search(r"step (\d+) \| ce ([\d.]+) \| hid ([\d.]+) \| tok ([\d.]+)M", l)
    if sm and cur:
        sess_rows.setdefault((sm.group(1), sm.group(2)), []).append(cur)
dups = {k: v for k, v in sess_rows.items() if len(v) > 1}
OUT["replay_duplicate_rows"] = len(dups)
OUT["replay_examples"] = ["step %s ce %s seen in sessions: %s" % (k[0], k[1], v[:4])
                          for k, v in list(dups.items())[:6]]
print("REPLAY PROOF: %d (step,ce) rows appear in >1 session; examples:" % len(dups))
for e in OUT["replay_examples"]:
    print("  ", e)

json.dump(OUT, open("lens/runs/DIAG-AUDIT-DATA.json", "w"), indent=1)
print("\nDIAG-AUDIT-DATA.json written")
