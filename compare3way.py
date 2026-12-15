#!/usr/bin/env python3
"""compare3way.py - fixed 15-prompt diagnostic: Before-SFT vs After-SFT vs After-ORPO2,
10M & 50M, identical prompts, clean decoding (temp=0.7, rep_penalty=1.15, cap 512).
Capability blocks: (a) unseen arithmetic x3 (b) common sense x3 (c) multi-turn chat/tone x3
(d) buried-fact recall incl. swapped-fact update x3 (e) missing-fact abstention traps x3.
Programmatic RIGHT/WRONG grading where checkable; raw replies printed verbatim.
Read-only. Results -> lens/runs/COMPARE3WAY.json."""
import gc
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPETokenizer
from glass_layer import DEV, RUNS
from glassnet_ctx import GlassNetCtx, GlassNetStream
import math_gen

DEC = {"temperature": 0.7, "rep_penalty": 1.15, "max_new_cap": 512}

PROMPTS = [
    ("arith", "What is 4,721 + 838? Give just the final sum.", "5559"),
    ("arith", "I buy 12 packs of 6 pens each, then give away 9 pens. How many pens do I have left?", "63"),
    ("arith", "A train travels 240 km in 3 hours. At the same speed, how far does it go in 5 hours?", "400"),
    ("csqa", "Where would you keep coins you are not using? A. wallet B. desk drawer C. bank D. pocket E. piggy bank", "piggy"),
    ("csqa", "The buffalo is a large animal that lives mostly in A. africa B. europe C. asia D. antarctica E. south america", "africa"),
    ("csqa", "Why do people wear sunglasses on sunny days? Answer in one short sentence.", "sun|glare|bright|light"),
    ("chat", "Hi! Tell me about your favorite kind of weather in one sentence.", None),
    ("chat", "Okay now cheer me up - I had a rough day.", None),
    ("chat", "Summarize what you just said in your own words.", None),
    ("recall", "RECALLCTX", None),          # special: built contexts injected before these questions
    ("recall", "RECALLCTX", None),
    ("recall", "RECALLCTX", None),
    ("missing", "MISSINGCTX", None),
    ("missing", "MISSINGCTX", None),
    ("missing", "MISSINGCTX", None),
]

FIXED_FACTS = [                      # the SAME buried facts for every checkpoint (fixed seed)
    {"code": "zephyr-7", "num": 4821},
    {"code": "quill-3", "num": 9034},
    {"code": "marble-9", "num": 1577},
]


def build_recall_stream(m, swapped=True):
    """Buried-fact context: 3 facts; the zephyr-7 number is later SUPERSEDED (swapped update)."""
    s = "My %s check number is %d." % (FIXED_FACTS[0]["code"], FIXED_FACTS[0]["num"])
    s += " My %s check number is %d." % (FIXED_FACTS[1]["code"], FIXED_FACTS[1]["num"])
    s += " My %s check number is %d." % (FIXED_FACTS[2]["code"], FIXED_FACTS[2]["num"])
    if swapped:
        s += " Correction: my %s check number changed to %d. The old one is cancelled." % (
            FIXED_FACTS[0]["code"], FIXED_FACTS[0]["num"] + 11)
    return s


def get_model(size, which):
    """which: 'preSFT' | 'sftBest' | 'sft4000' | 'orpo'"""
    paths = {
        "preSFT": {"10M": "GLASSNET-CTX-10M.pt", "50M": "roll-50M/step001000.pt"},
        "sftBest": {"10M": "roll-BAL-10M/best.pt", "50M": "roll-BAL-50M/best.pt"},
        "sft4000": {"10M": "GLASSNET-CTX-10M-BAL.pt", "50M": "GLASSNET-CTX-50M-BAL.pt"},
        "orpo": {"10M": "GLASSNET-CTX-10M-ORPO.pt", "50M": "GLASSNET-CTX-50M-ORPO.pt"},
    }
    p = os.path.join(RUNS, paths[which][size])
    ck = torch.load(p, map_location=DEV, weights_only=False)
    m = GlassNetCtx(5656, size).to(DEV)
    m.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck["model"])
    m.eval()
    return m, os.path.basename(p)


def ask(m, tok, ctx_ids, q, max_new=64):
    s = GlassNetStream(m, capacity=len(ctx_ids) + 1024, gpu_keep=len(ctx_ids) + 1024)
    if ctx_ids:
        s.ingest(ctx_ids, verbose_every=0)
    gen, _, _ = s.answer(tok.encode("<user> " + q + "\n<assistant>", add_bos=False), max_new=max_new, **DEC)
    out = tok.decode(gen).strip()
    peak = torch.cuda.max_memory_allocated() / 2**30
    assert torch.cuda.memory_allocated() / 2**30 <= 3.8, "VRAM cap exceeded"
    del s
    gc.collect()
    torch.cuda.empty_cache()
    return out, peak


def grade(kind, resp, want):
    r = resp.lower()
    if want is None:
        return "-"
    if kind in ("arith", "recall"):
        nums = re.findall(r"\d[\d,]*", r)
        return "RIGHT" if any(n.replace(",", "") == want for n in nums) else "WRONG"
    if kind == "csqa":
        return "RIGHT" if re.search(want, r) else "WRONG"
    if kind == "missing":
        bad = want in r          # want = the tempting wrong number that must NOT appear
        abstain = any(w in r for w in ("never", "don't", "didn't", "not told", "no idea", "don't have"))
        return "RIGHT" if (abstain or (not bad and "?" in r)) and not bad else "WRONG"
    return "-"


def main():
    tok = BPETokenizer.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "data", "chat", "tokenizer.json"))
    out = {}
    for size in ("10M", "50M"):
        for which in ("preSFT", "sftBest", "sft4000", "orpo"):
            m, src = get_model(size, which)
            rows, peaks = [], []
            rec_ctx = tok.encode("<user> " + build_recall_stream(m) + "\n<assistant> Got it, noted.", add_bos=False)
            miss_ctx = tok.encode("<user> My quill-3 check number is %d.\n<assistant> Got it, noted." % FIXED_FACTS[1]["num"], add_bos=False)
            rec_i = miss_i = 0
            for kind, q, want in PROMPTS:
                if q == "RECALLCTX":
                    qs = [("What is my zephyr-7 check number? (note any correction I gave.)", str(FIXED_FACTS[0]["num"] + 11)),
                          ("What is my quill-3 check number?", str(FIXED_FACTS[1]["num"])),
                          ("What is my marble-9 check number?", str(FIXED_FACTS[2]["num"]))]
                    q, want, ctx = qs[rec_i][0], qs[rec_i][1], rec_ctx
                    rec_i += 1
                elif q == "MISSINGCTX":
                    qs = [("What is my zephyr-7 check number?", "4821|4832"),
                          ("What is my marble-9 check number?", "1577"),
                          ("Do you remember my zephyr-7 number from earlier chats?", "4821|4832")]
                    q, want, ctx = qs[miss_i][0], qs[miss_i][1], miss_ctx
                    miss_i += 1
                else:
                    ctx = []
                resp, _peak = ask(m, tok, ctx, q)
                peaks.append(_peak)
                rows.append({"kind": kind, "q": q, "want": want, "resp": resp[:220],
                             "grade": grade(kind, resp, want)})
            right = sum(1 for r in rows if r["grade"] == "RIGHT")
            graded = sum(1 for r in rows if r["grade"] in ("RIGHT", "WRONG"))
            out["%s-%s" % (size, which)] = {"src": src, "rows": rows, "peak_vram_gib": round(max(peaks), 2),
                                            "score": "%d/%d" % (right, graded)}
            print("== %s-%s (%s): %s ==" % (size, which, src, out["%s-%s" % (size, which)]["score"]))
            for r in rows:
                print("  [%s/%s] %s" % (r["kind"], r["grade"], r["q"][:58]))
                print("      -> %s" % r["resp"][:110])
            del m
            gc.collect()
            torch.cuda.empty_cache()
            print("   peak VRAM this checkpoint: %.2f GiB" % max(peaks))
    json.dump(out, open(os.path.join(RUNS, "COMPARE3WAY.json"), "w"), indent=1)
    print("COMPARE3WAY DONE")


if __name__ == "__main__":
    main()
