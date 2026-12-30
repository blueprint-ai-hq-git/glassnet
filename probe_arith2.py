#!/usr/bin/env python3
"""probe_arith2.py - arithmetic probe for the WIDE (1..20) coverage arm.

Three groups, all fixed here before any result:
  table20 : pairs inside the newly trained 1..20 table (one number 13..20)  8 add + 6 mul
  interp  : pairs WITHHELD by build_answer_cov2.py (inside 1..20, never trained) 5 add + 5 mul
  extrap  : pairs with numbers 21..30 (never seen by anything)              6 add + 4 mul
Exact = the first integer in the decoded answer equals the right result.
Saves lens/runs/ANSCOV2-ARITH.json (or $PROBE_ARITH_OUT).
Usage: python probe_arith2.py <ckpt.pt> [size=100M] [max_new=16]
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

HELD = json.load(open("lens/runs/ANSWER-COV2-HELDOUT.json"))
_ha = sorted(tuple(int(v) for v in x) for x in HELD["add"])
_hm = sorted(tuple(int(v) for v in x) for x in HELD["mul"])
held_add = {(a, b) for a, b, _ in _ha}
held_mul = {(a, b) for a, b, _ in _hm}

TABLE = [("What is %d + %d?" % (a, b), a + b) for a, b in
         [(13, 1), (14, 3), (15, 7), (16, 9), (17, 11), (18, 2), (19, 4), (20, 6)]] + \
        [("What is %d x %d?" % (a, b), a * b) for a, b in
         [(13, 2), (14, 3), (15, 4), (16, 2), (17, 3), (18, 5)]]

INTERP = [("What is %d + %d?" % (a, b), a + b) for a, b in sorted(held_add)[:5]] + \
         [("What is %d x %d?" % (a, b), a * b) for a, b in sorted(held_mul)[:5]]
EXTRAP = [("What is %d + %d?" % (a, b), a + b) for a, b in
          [(21, 3), (22, 7), (23, 5), (24, 2), (25, 6), (26, 8)]] + \
         [("What is %d x %d?" % (a, b), a * b) for a, b in
          [(21, 2), (22, 3), (23, 4), (24, 5)]]

# safety: the "table" pairs must not be withheld ones, the "interp" pairs must be
assert not any((a, b) in held_add for a, b in [(13, 1), (14, 3), (15, 7), (16, 9), (17, 11), (18, 2), (19, 4), (20, 6)])
assert not any((a, b) in held_mul for a, b in [(13, 2), (14, 3), (15, 4), (16, 2), (17, 3), (18, 5)])

def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "lens/runs/roll-ANSCOV2K2048-100M/best.pt"
    size = sys.argv[2] if len(sys.argv) > 2 else "100M"
    max_new = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    OUT = os.environ.get("PROBE_ARITH_OUT", "lens/runs/ANSCOV2-ARITH.json")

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
    for gname, QS in (("table20", TABLE), ("interp", INTERP), ("extrap", EXTRAP)):
        hit = 0
        for q, want in QS:
            ids = tok.encode("<user> " + q + "<assistant>", add_bos=False)
            gens, ends = R.sample_rows(m, ids, 1, max_new, 0.0, greedy=True)
            a = tok.decode(gens[0]).replace("<eos>", "").strip()
            got = first_int(a)
            ok = (got == want)
            hit += ok
            print("%-24s want %4d got %-6s %s   %r" % (q, want, got, "OK" if ok else "  ", a[:50]))
        out["groups"][gname] = {"n": len(QS), "exact": hit}
        print("== %s: exact %d/%d" % (gname, hit, len(QS)))

    json.dump(out, open(OUT, "w"), indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
