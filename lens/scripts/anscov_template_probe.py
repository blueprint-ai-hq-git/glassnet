#!/usr/bin/env python3
"""anscov_template_probe.py - template-bound or arithmetic-bound? (CPU, read-only)

The wide (1..20) arm withheld 10 interp pairs for its gate (probe template
"What is a + b?"). A pool scan found 3 of those pairs leaked in numeric-dri ll
phrasings ("Calculate 15 + 5.", "13 + 3 = ?", "What does 3 + 13 equal?",
"Calculate 6 + 16."), yet both seeds scored 0/10 on the gate template.

This script asks the SAME 10 withheld pairs of each finished wide seed checkpoint
in two phrasings:
  (1) probe template   : "What is a + b?" (as in the gate)
  (2) drill phrasing   : "a + b = ?"      (close to the leaked rows, never trained verbatim)
and reports exact-match under each. Output: JSON to --out.

Usage: ansnov... python lens/scripts/anscov_template_probe.py <ckpt> <arith_json> <out_json>
"""
import json
import os
import re
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from glassnet_ctx import GlassNetCtx
from bpe import BPETokenizer
import rl4_dense as R


def parse_q(q):
    m = re.match(r"What is (\d+) ([+x]) (\d+)\?", q)
    if not m:
        return None, None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    return (a, op, b), None


def answer_num(text):
    # first signed integer in the reply
    m = re.search(r"-?\d+", text.replace(",", ""))
    return int(m.group(0)) if m else None


def main():
    ckpt, arith_json, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
    tok = BPETokenizer.load("data/chat/tokenizer.json")
    torch.manual_seed(0)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = GlassNetCtx(5656, "100M")
    m.load_state_dict(ck["state_dict"])
    dev = "cuda" if (torch.cuda.is_available() and os.environ.get("PROBE_DEV", "cpu") == "cuda") else "cpu"
    m = m.to(dev).eval()

    # rows are not stored in the gate JSON's arith file; read the interp block of the raw
    # probe text (anscov2_arith.txt): rows between "== table20:" and "== interp:" trailers.
    raw = sys.argv[4]
    qs, buf, groups = [], [], {}
    for line in open(raw):
        if line.startswith("== ") and "exact" in line:
            # trailer comes AFTER its block: assign buffered rows to this group
            groups[line.split(":")[0].strip("= ")] = buf
            buf = []
            continue
        mm = re.match(r"(What is \d+ [+x] \d+\?)\s+want\s+(\d+)", line)
        if mm:
            buf.append((mm.group(1), int(mm.group(2))))
    qs = groups.get("interp", [])
    graded = []
    for q, want_s in qs:
        p, _ = parse_q(q)
        if p is None:
            continue
        a, op, b = p
        if op == "+":
            s = a + b
            alt = "%d + %d = ?" % (a, b)
        else:
            s = a * b
            alt = "%d x %d = ?" % (a, b)
        rec = {"q_template": q, "q_drill": alt, "want": s}
        for key, qq in (("template", q), ("drill", alt)):
            ids = tok.encode("<user> " + qq + "<assistant>", add_bos=False)
            gens, ends = R.sample_rows(m, ids, 1, 16, 0.0, greedy=True)
            txt = tok.decode(gens[0])
            got = answer_num(txt)
            rec[key + "_ans"] = txt.strip()
            rec[key + "_got"] = got
            rec[key + "_ok"] = (got == s)
        graded.append(rec)

    n = len(graded)
    out = {
        "ckpt": ckpt,
        "step": int(ck.get("step", -1)) if isinstance(ck.get("step"), (int, float)) else ck.get("step"),
        "arith_json": arith_json,
        "n": n,
        "template_exact": sum(r["template_ok"] for r in graded),
        "drill_exact": sum(r["drill_ok"] for r in graded),
        "rows": graded,
    }
    json.dump(out, open(out_json, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("ckpt", "step", "n", "template_exact", "drill_exact")}))
    for r in graded:
        print("  want %3d | template ok=%s got=%s | drill ok=%s got=%s" % (
            r["want"], r["template_ok"], r["template_got"], r["drill_ok"], r["drill_got"]))


if __name__ == "__main__":
    main()
