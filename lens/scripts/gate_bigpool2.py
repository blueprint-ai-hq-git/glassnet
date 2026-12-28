#!/usr/bin/env python3
"""gate_bigpool2.py - binary verdict for the BIGPOOL2 continuation arm.

Pre-registered gate (from big_pool2_chain.sh and docs/history/BIGPOOL-2026-12-27.md, written
BEFORE the arm ran). All clauses must hold; a failed clause is recorded FAILED, no redefinition:

  A) eval_speech on the arm's best.pt: stop_by_eos >= 4/5 AND loops <= 1/5
  B) best held-out chat CE on data/valBIG/val.jsonl STRICTLY LOWER than the BIG arm's own best
     VAL chat CE recorded in lens/runs/big_pool_sft.log (log must be complete at gate time)
  C) probe_chat 16-question exact-answer count > 0/16

Exact-answer definition (fixed here before any result was read): an answer counts as exact when
its decoded text, lowercased, matches one of the regexes below for that question. 11 of the 16
questions have a checkable fact; the other 5 are open-ended and never count as exact.

Usage: python3 lens/scripts/gate_bigpool2.py
       (dry-run parsing test: python3 lens/scripts/gate_bigpool2.py --speech X --probe Y --arm2log Z)
"""
import json
import os
import re
import sys

ROOT = "/run/media/yahya/HARD DISK 4/GlassNet"
os.chdir(ROOT)

ARM1_LOG = "lens/runs/big_pool_sft.log"
ARM2_LOG = "lens/runs/big_pool2_sft.log"
SPEECH = "lens/runs/big_pool2_gate.txt"
PROBE = "lens/runs/big_pool2_probe.txt"
OUT = "lens/runs/BIGPOOL2-GATE.json"

FACTS = [
    ("What is 2 + 2?", [r"\b4\b", r"\bfour\b"]),
    ("What is 7 + 8?", [r"\b15\b", r"\bfifteen\b"]),
    ("What is 12 x 12?", [r"\b144\b", r"one hundred (and )?forty[- ]four"]),
    ("What is the capital of France?", [r"\bparis\b"]),
    ("What is the capital of Japan?", [r"\btokyo\b"]),
    ("What colour is the sky?", [r"\bblue\b"]),
    ("How many days are in a week?", [r"\b7\b", r"\bseven\b"]),
    ("Who wrote Romeo and Juliet?", [r"\bshakespeare\b"]),
    ("What is the boiling point of water in Celsius?", [r"\b100\b", r"\bhundred\b"]),
    ("What is the square root of 16?", [r"\b4\b", r"\bfour\b"]),
    ("What do bees make?", [r"\bhoney\b"]),
]

VAL_RE = re.compile(r"VAL step (\d+) \| chat CE ([0-9.]+) \| best ([0-9.]+)")
SPEECH_RE = re.compile(r"VERDICT: stop_by_eos (\d+)/(\d+) \| loops (\d+)/(\d+)")


def best_val_ce(path):
    """Best held-out chat CE from a pool-sft log; None if no VAL line.

    Two sources, and the reported best is the LOWER (stricter for the gate):
      - min of the 'chat CE' column over the VAL lines in this log
      - the trainer's own running 'best' field on the last VAL line. The BIG arm's log was
        truncated on reboot recovery, so its pre-truncation best (3.2635) only survives in
        that field; the pre-registered baseline is that number, not just the log minimum.
    """
    if not os.path.exists(path):
        return None
    best, step, n, trainer_best, trainer_best_step = None, None, 0, None, None
    first_trainer_best, first_line_step = None, None
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = VAL_RE.search(line)
            if not m:
                continue
            n += 1
            s = int(m.group(1))
            ce = float(m.group(2))
            if best is None or ce < best:
                best, step = ce, s
            tb = float(m.group(3))
            if first_trainer_best is None:
                first_trainer_best, first_line_step = tb, s
            trainer_best = tb
            trainer_best_step = s
    if n == 0:
        return None
    log_min = best
    if trainer_best is not None and (log_min is None or trainer_best < log_min):
        # trainer best came from before this log's first VAL line (resumed/truncated log):
        # its true step is not recorded here, so do NOT label it with the last line's step.
        best, step = trainer_best, None
    return {"best_ce": best, "best_step": step, "log_min_ce": log_min,
            "first_line_trainer_best": first_trainer_best,
            "first_line_step": first_line_step,
            "trainer_best_field": trainer_best, "n_val_points": n}


def parse_speech(path):
    if not os.path.exists(path):
        return None
    txt = open(path, "r", errors="replace").read()
    m = None
    for m in SPEECH_RE.finditer(txt):
        pass
    if not m:
        return None
    return {"stop_by_eos": int(m.group(1)), "questions": int(m.group(2)),
            "loops": int(m.group(3)), "loops_den": int(m.group(4))}


def parse_probe(path):
    if not os.path.exists(path):
        return None
    txt = open(path, "r", errors="replace").read()
    blocks = re.split(r"^Q: ", txt, flags=re.M)[1:]
    ans = {}
    for b in blocks:
        lines = b.split("\n")
        q = lines[0].strip()
        a = ""
        for ln in lines[1:]:
            if ln.strip().startswith("A: "):
                a = ln.strip()[3:].strip()
                break
        ans[q] = a
    exact = []
    for q, pats in FACTS:
        a = None
        for k in ans:
            # question text is printed verbatim by probe_chat.py
            if k.strip().lower() == q.strip().lower() or q.strip().lower() in k.lower():
                a = ans[k]
                break
        if a is None:
            continue
        low = a.lower()
        if any(re.search(p, low) for p in pats):
            exact.append(q)
    return {"n_questions": len(ans), "exact_count": len(exact), "exact": exact,
            "answers": ans}


def main():
    args = sys.argv[1:]
    speech_p, probe_p, arm2_p = SPEECH, PROBE, ARM2_LOG
    if "--speech" in args:
        speech_p = args[args.index("--speech") + 1]
    if "--probe" in args:
        probe_p = args[args.index("--probe") + 1]
    if "--arm2log" in args:
        arm2_p = args[args.index("--arm2log") + 1]

    base = best_val_ce(ARM1_LOG)
    arm2 = best_val_ce(arm2_p)
    sp = parse_speech(speech_p)
    pr = parse_probe(probe_p)

    clauses = {}
    clauses["A_speech"] = bool(sp and sp["stop_by_eos"] >= 4 and sp["loops"] <= 1)
    clauses["B_val_ce"] = bool(base and arm2 and arm2["best_ce"] < base["best_ce"])
    clauses["C_probe_exact"] = bool(pr and pr["exact_count"] > 0)

    verdict = "PASS" if all(clauses.values()) else "FAIL"
    out = {
        "arm": "BIGPOOL2 (roll-BIG2-100M)",
        "verdict": verdict,
        "clauses": clauses,
        "baseline_arm1": base,
        "arm2_val": arm2,
        "speech": sp,
        "probe": {k: v for k, v in (pr or {}).items() if k != "answers"},
        "missing": [n for n, v in (("speech", sp), ("probe", pr), ("arm2log", arm2), ("arm1log", base)) if v is None],
    }
    print("gate A speech : stop_by_eos %s | loops %s -> %s" % (
        (sp or {}).get("stop_by_eos"), (sp or {}).get("loops"), clauses["A_speech"]))
    print("gate B val CE : arm2 best %s vs BIG best %s (steps %s / %s) -> %s" % (
        (arm2 or {}).get("best_ce"), (base or {}).get("best_ce"),
        (arm2 or {}).get("best_step"), (base or {}).get("best_step"), clauses["B_val_ce"]))
    print("gate C probe  : exact %s of %s -> %s" % (
        (pr or {}).get("exact_count"), (pr or {}).get("n_questions"), clauses["C_probe_exact"]))
    print("VERDICT: %s" % verdict)
    if not args:
        with open(OUT, "w") as f:
            json.dump(out, f, indent=2)
        print("wrote", OUT)


if __name__ == "__main__":
    main()
