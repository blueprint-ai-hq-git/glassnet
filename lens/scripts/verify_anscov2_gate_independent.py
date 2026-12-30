#!/usr/bin/env python3
"""verify_anscov2_gate_independent.py - read-only re-derivation of a WIDE (1..20) seed's gate.

Usage: verify_anscov2_gate_independent.py [seed]   (seed = 1, 2 or 3; default 1)

Does NOT import anscov2_gate.py. Recomputes every clause from the RAW eval artifacts
(seed 1: anscov2_gate.txt / anscov2_probe.txt / anscov2_arith.txt / ANSCOV2-GATE.json;
 seed N: anscov2_sN_gate.txt / anscov2_sN_probe.txt / anscov2_sN_arith.txt / ANSCOV2-SN-GATE.json)
and prints the recomputed value beside the recorded value in that seed's gate JSON.

Purpose: all three seeds are scored by the same gate code; a mis-parse in it would
poison every seed's verdict, so each seed's verdict is re-derived from primary text here.
No model, no GPU, no writes outside lens/runs/ANSCOV2[-SN]-GATE-RECHECK.json.
"""
import json
import os
import re
import sys

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
os.chdir(ROOT)

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
if SEED == 1:
    GATE_TXT = "lens/runs/anscov2_gate.txt"
    PROBE_TXT = "lens/runs/anscov2_probe.txt"
    ARITH_TXT = "lens/runs/anscov2_arith.txt"
    GATE_JSON = "lens/runs/ANSCOV2-GATE.json"
    OUT = "lens/runs/ANSCOV2-GATE-RECHECK.json"
else:
    GATE_TXT = "lens/runs/anscov2_s%d_gate.txt" % SEED
    PROBE_TXT = "lens/runs/anscov2_s%d_probe.txt" % SEED
    ARITH_TXT = "lens/runs/anscov2_s%d_arith.txt" % SEED
    GATE_JSON = "lens/runs/ANSCOV2-S%d-GATE.json" % SEED
    OUT = "lens/runs/ANSCOV2-S%d-GATE-RECHECK.json" % SEED
HELDOUT = "lens/runs/ANSWER-COV2-HELDOUT.json"

# The 11 factual probe questions and the accepted answer tokens, taken from the
# pre-registered predictions file lens/runs/ANSCOV2-PREDICTIONS.txt (B clause).
WANT = {
    "What is 2 + 2?": ["4", "four"],
    "What is 7 + 8?": ["15", "fifteen"],
    "What is 12 x 12?": ["144", "one hundred and forty-four", "one hundred forty-four"],
    "What is the capital of France?": ["paris"],
    "What is the capital of Japan?": ["tokyo"],
    "What colour is the sky?": ["blue"],
    "How many days are in a week?": ["7", "seven"],
    "Who wrote Romeo and Juliet?": ["shakespeare"],
    "What is the boiling point of water in Celsius?": ["100", "hundred"],
    "What is the square root of 16?": ["4", "four"],
    "What do bees make?": ["honey"],
}


def read_probe_answers(path):
    """Return {question: answer} parsed from the raw 'Q:'/'   A:' text blocks."""
    pairs = []
    q = None
    for line in open(path, errors="replace").read().splitlines():
        if line.startswith("Q: "):
            q = line[3:].strip()
        elif line.strip().startswith("A: ") and q is not None:
            pairs.append((q, line.strip()[3:].strip()))
            q = None
    return pairs


def score_probe(pairs):
    hits = []
    for q in WANT:
        got = None
        for qq, aa in pairs:
            if qq.strip().lower() == q.strip().lower():
                got = aa
                break
        if got is None:
            continue
        low = got.lower()
        if any(re.search(r"(?<![0-9a-z])" + re.escape(t) + r"(?![0-9a-z])", low) for t in WANT[q]):
            hits.append(q)
    return len(hits), hits


def score_speech(path):
    txt = open(path, errors="replace").read()
    m = re.search(r"stop_by_eos (\d+)/(\d+) \| loops (\d+)/(\d+)", txt)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))


def score_arith(path):
    """Re-score every arithmetic answer from the raw 'want X got Y' lines.

    exact = the integer printed after 'got ' equals the integer after 'want '.
    RAW FILE LAYOUT (probe_arith2.py): the summary line '== <tag>: exact X/Y' is a
    TRAILER printed AFTER its own block of rows, not a header -- so rows are
    buffered and flushed into the group named by the next trailer. The printed
    X/Y is also cross-checked against the re-scored buffer (printed_ok).
    """
    lines = open(path, errors="replace").read().splitlines()
    groups = {"table20": [0, 0], "interp": [0, 0], "extrap": [0, 0]}
    printed_ok = {}
    buf = []
    for ln in lines:
        m = re.match(r"^==\s*(\w+)\s*:\s*exact\s+(\d+)\s*/\s*(\d+)", ln.strip())
        if m:
            tag, px, pn = m.group(1), int(m.group(2)), int(m.group(3))
            if tag in groups:
                ex = sum(1 for w, g in buf if w == g)
                groups[tag] = [ex, len(buf)]
                printed_ok[tag] = bool(ex == px and len(buf) == pn)
            buf = []
            continue
        mm = re.match(r"What is .*?want\s+(-?\d+)\s+got\s+(-?\d+)", ln)
        if mm:
            buf.append((int(mm.group(1)), int(mm.group(2))))
    if buf:
        groups["tail_unflushed"] = [sum(1 for w, g in buf if w == g), len(buf)]
    return groups, printed_ok


def main():
    recorded = json.load(open(GATE_JSON))
    pairs = read_probe_answers(PROBE_TXT)
    probe_hits, probe_list = score_probe(pairs)
    sp = score_speech(GATE_TXT)
    ar, ar_printed_ok = score_arith(ARITH_TXT)

    rec_speech = recorded["speech"]
    rec_probe = recorded["probe"]["exact_count"]
    rec_ar = recorded["arith"]["groups"]

    recomp = {
        "A_speech": {"stop_by_eos": sp[0], "questions": sp[1], "loops": sp[2], "loops_den": sp[3],
                     "clause": bool(sp[0] >= 4 and sp[2] <= 1)},
        "B_probe": {"exact_count": probe_hits, "exact": probe_list,
                    "clause": bool(probe_hits >= 5)},
        "C_interp": {"exact": ar["interp"][0], "n": ar["interp"][1],
                     "clause": bool(ar["interp"][0] >= 2)},
        "D_groups": ar,
    }
    recomp["verdict"] = "PASS" if (recomp["A_speech"]["clause"] and recomp["B_probe"]["clause"]
                                   and recomp["C_interp"]["clause"]) else "FAIL"

    checks = {
        "A_stop_by_eos": (rec_speech["stop_by_eos"], sp[0]),
        "A_loops": (rec_speech["loops"], sp[2]),
        "B_exact_count": (rec_probe, probe_hits),
        "C_interp_exact": (rec_ar["interp"]["exact"], ar["interp"][0]),
        "C_interp_n": (rec_ar["interp"]["n"], ar["interp"][1]),
        "D_table20_exact": (rec_ar["table20"]["exact"], ar["table20"][0]),
        "D_extrap_exact": (rec_ar["extrap"]["exact"], ar["extrap"][0]),
        "verdict": (recorded["verdict"], recomp["verdict"]),
    }
    for tag, ok in ar_printed_ok.items():
        checks["printed_%s" % tag] = (True, ok)
    mismatches = {k: v for k, v in checks.items() if v[0] != v[1]}

    out = {"source_gate": GATE_JSON, "recomputed": recomp,
           "compared_recorded_vs_recomputed": {k: list(v) for k, v in checks.items()},
           "mismatches": mismatches, "all_match": not mismatches}

    print("INDEPENDENT RE-DERIVATION of seed-%d WIDE (1..20) gate (recorded vs recomputed)" % SEED)
    for k, (rec, rec2) in checks.items():
        print("  %-18s recorded=%-10s recomputed=%-10s %s"
              % (k, rec, rec2, "MATCH" if rec == rec2 else "MISMATCH"))
    print("  probe exact list:", probe_list)
    print("  ALL MATCH" if not mismatches else "  MISMATCHES: %s" % mismatches)

    json.dump(out, open(OUT, "w"), indent=1)
    print("saved", OUT)
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
