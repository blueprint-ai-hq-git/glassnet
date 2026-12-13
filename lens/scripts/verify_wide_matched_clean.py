#!/usr/bin/env python3
"""Standalone verdict checker for the corrected matched-capacity (26-slot) arm.

WHY THIS EXISTS (2026-12-10 19:05):
  run_wide_matched_clean_resume.sh carries its own verdict guard, but that guard
  is a statement inside a shell script that was EDITED while bash was still
  reading it. bash seeks by byte offset, so the guard's text was never executed
  and a SIGTERM'd partial arm wrote "READING B - 45.11%" to the log as if it
  were a result (see the CORRECTION notes in WIDE-MATCHED-CLEAN-LOG.txt).
  A verdict must not live in the same file it is judging. This script runs
  AFTER the arm, reads the log from outside, and can refuse.

RULE (written before the run, not after):
  A quotable verdict requires ALL of:
    1. a "--- resume train exit=0" line inside this arm's slice
    2. exactly one "  ep 30/30 " line inside this arm's slice
    3. at least --min-resumed epoch lines (9..30) inside this arm's slice
  Anything less prints NO VERDICT and exits nonzero. Partial arms cannot answer.
  With all three, the last by-position accuracy decides:
    >= 61.0  READING A  (capacity explains the 42-vs-26 gain)
    <= 57.5  READING B  (the extra named slots carry the gain)
    between  INCONCLUSIVE
  Both compared values are always printed next to the verdict.

Usage:
  python3 lens/scripts/verify_wide_matched_clean.py            # judge the log
  python3 lens/scripts/verify_wide_matched_clean.py --selftest # prove it refuses
"""
import argparse
import re
import sys

LOG = "lens/runs/WIDE-MATCHED-CLEAN-LOG.txt"
BANNER = "=== RESUME corrected"
LO_THRESHOLD = 57.5
HI_THRESHOLD = 61.0
MIN_RESUMED = 22

EP_RE = re.compile(r"^  ep +(\d+)/30 ")
ACC_RE = re.compile(r"ASST\(by-position\) ppl [0-9.]+ acc ([0-9.]+)%")
EXIT_RE = re.compile(r"^--- resume train exit=(\d+)")


def judge(text):
    """Return (verdict_line, ok). Pure function so --selftest can exercise it."""
    lines = text.splitlines()
    starts = [i for i, ln in enumerate(lines) if ln.startswith(BANNER)]
    if not starts:
        return ("NO VERDICT: no resume banner found - cannot tell which arm this log describes", False)
    # Judge only the LAST arm in the file; earlier arms may be contaminated.
    slice_ = lines[starts[-1]:]

    exits = [m.group(1) for ln in slice_ for m in [EXIT_RE.match(ln)] if m]
    ep30 = [ln for ln in slice_ if (m := EP_RE.match(ln)) and m.group(1) == "30"]
    resumed = [m.group(1) for ln in slice_ if (m := EP_RE.match(ln))]

    if not exits:
        return (f"NO VERDICT: no exit line yet (arm incomplete); "
                f"epoch lines so far {len(resumed)}, ep30 lines 0", False)
    code = exits[-1]
    accs = [m.group(1) for ln in slice_ for m in [ACC_RE.search(ln)] if m]

    if code != "0":
        return (f"NO VERDICT: exit {code} (not 0); ep30 lines {len(ep30)}, "
                f"epoch lines {len(resumed)}/{MIN_RESUMED}", False)
    if len(ep30) != 1:
        return (f"NO VERDICT: ep30 lines {len(ep30)} (need exactly 1); exit {code}", False)
    if len(resumed) < MIN_RESUMED:
        return (f"NO VERDICT: epoch lines {len(resumed)}/{MIN_RESUMED}; exit {code}, ep30 lines 1", False)
    if not accs:
        return ("NO VERDICT: exit 0 and ep30 present but no by-position accuracy line", False)

    a = float(accs[-1])
    if a >= HI_THRESHOLD:
        v = f"READING A - {a:.2f}% >= {HI_THRESHOLD}"
    elif a <= LO_THRESHOLD:
        v = f"READING B - {a:.2f}% <= {LO_THRESHOLD}"
    else:
        v = f"INCONCLUSIVE - {a:.2f}% between {LO_THRESHOLD} and {HI_THRESHOLD}"
    detail = (f"compared: final {a:.2f}% vs low bar {LO_THRESHOLD} / high bar {HI_THRESHOLD} "
              f"| exit {code}, ep30 lines 1, epoch lines {len(resumed)}")
    return (f"{v}\n  {detail}", True)


def selftest():
    good_head = (f"{BANNER} x\n=== checkpoint c.npz\n"
                 "  RESUME: loaded 5 parameter tensors\n")
    eps = "".join(
        f"  ep {e}/30  loss 1.0 concept 0.6 acc 60.00%   VAL ppl 100.00 acc 40.00%   "
        f"ASST(by-position) ppl 70.00 acc 60.00%  (300s)\n" for e in range(9, 31))
    cases = [
        ("partial arm, no exit line", good_head + eps.replace("  ep 30/30", "  ep 20/30"), False),
        ("SIGTERM'd arm, exit 143",
         good_head + eps.replace("  ep 30/30", "  ep 12/30") + "--- resume train exit=143\n", False),
        ("exit 0 but missing ep30",
         good_head + eps.replace("  ep 30/30", "  ep 29/30") + "--- resume train exit=0\n", False),
        ("complete arm at 60.00%",
         good_head + eps + "--- resume train exit=0\n", True),
    ]
    failures = 0
    for name, text, want_ok in cases:
        line, ok = judge(text)
        status = "ok " if ok == want_ok else "FAIL"
        if ok != want_ok:
            failures += 1
        print(f"  [{status}] {name}: ok={ok} want={want_ok} -> {line.splitlines()[0]}")
    print("SELFTEST " + ("PASS" if failures == 0 else f"FAIL ({failures})"))
    return 0 if failures == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=LOG)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    with open(args.log, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    line, ok = judge(text)
    print(line)
    return 0 if ok else 7


if __name__ == "__main__":
    sys.exit(main())
