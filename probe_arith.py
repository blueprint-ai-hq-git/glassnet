#!/usr/bin/env python3
"""probe_arith.py - arithmetic inside and outside the coverage table (greedy).

Two groups:
  TABLE  : 8 addition + 6 multiplication questions with both numbers in 1..12 (in the new
           answer-coverage rows added by build_answer_cov.py)
  HELDOUT: 6 addition + 4 multiplication questions where at least one number is 13..20
           (NOT in the added table -> tests generalisation, not memorisation)

Exact = the first integer in the decoded answer equals the right result.
Saves lens/runs/ANSCOV-ARITH.json.
Usage: python probe_arith.py <ckpt.pt> [size=100M] [max_new=16]
"""
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glassnet_ctx import GlassNetCtx
from bpe import BPETokenizer
import rl4_dense as R

ckpt = sys.argv[1] if len(sys.argv) > 1 else "lens/runs/roll-ANSCOV-100M/best.pt"
size = sys.argv[2] if len(sys.argv) > 2 else "100M"
max_new = int(sys.argv[3]) if len(sys.argv) > 3 else 16

TABLE = [("What is %d + %d?" % (a, b), a + b) for a, b in
         [(3, 5), (9, 4), (6, 7), (11, 8), (2, 12), (10, 10), (7, 3), (4, 9)]] + \
        [("What is %d x %d?" % (a, b), a * b) for a, b in
         [(3, 5), (9, 4), (6, 7), (11, 8), (2, 12), (10, 10)]]
HELDOUT = [("What is %d + %d?" % (a, b), a + b) for a, b in
           [(13, 9), (14, 7), (17, 5), (20, 3), (11, 13), (15, 15)]] + \
          [("What is %d x %d?" % (a, b), a * b) for a, b in
           [(13, 3), (14, 2), (15, 4), (16, 5)]]

tok = BPETokenizer.load("data/chat/tokenizer.json")
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
m = GlassNetCtx(5656, size)
m.load_state_dict(ck["state_dict"])
m = m.to("cuda").eval()
print("ckpt %s | step %s | best_val %s" % (ckpt, ck.get("step"), ck.get("best_val")))


def first_int(s):
    mm = re.findall(r"-?\d+", s)
    return int(mm[0]) if mm else None


out = {"ckpt": ckpt, "step": ck.get("step"), "groups": {}}
for gname, QS in (("table", TABLE), ("heldout", HELDOUT)):
    hit = 0
    rows = []
    for q, want in QS:
        ids = tok.encode("<user> " + q + "<assistant>", add_bos=False)
        gens, ends = R.sample_rows(m, ids, 1, max_new, 0.0, greedy=True)
        a = tok.decode(gens[0]).replace("<eos>", "").strip()
        got = first_int(a)
        ok = (got == want)
        hit += ok
        rows.append({"q": q, "want": want, "got": got, "ans": a[:60], "ok": bool(ok)})
        print("%-24s want %3d got %-6s %s   %r" % (q, want, got, "OK" if ok else "  ", a[:50]))
    out["groups"][gname] = {"n": len(QS), "exact": hit, "rows": rows}
    print("== %s: exact %d/%d" % (gname, hit, len(QS)))

out["table"] = {"n": len(TABLE), "exact": out["groups"]["table"]["exact"]}
ARITH_OUT = os.environ.get("PROBE_ARITH_OUT", "lens/runs/ANSCOV-ARITH.json")
json.dump(out, open(ARITH_OUT, "w"), indent=1)
print("saved %s" % ARITH_OUT)
