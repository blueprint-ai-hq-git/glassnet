#!/usr/bin/env python3
"""Check that each runner's own marker line agrees with the flags it actually passes.

WHY: four times now a script copied from another runner carried stale prose in its `say "-----"` line - claiming 4M windows at
500k, or lr 0.4 when the arm ran 0.2 - and a log that misdescribes its own arm is worse than no log, because every later
citation points at it. This is mechanical: extract the numeric settings named in the marker, extract the settings the command
actually uses, and print any disagreement.

Exit 1 if any runner disagrees, 0 if all agree or nothing could be compared.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "lens/scripts"
KEYS = ("max-windows", "epochs", "opt-lr", "lr", "batch")


def flags_in(text):
    out = {}
    for k in KEYS:
        m = re.findall(rf"--{k}[ =]+([0-9.]+)", text)
        if m:
            out[k] = m[-1]
    if "--method ours" in text:
        out["method"] = "ours"
    elif "--method standard" in text or "method standard" in text:
        out["method"] = "standard"
    return out


def main():
    bad = 0
    checked = 0
    for f in sorted(SCRIPTS.glob("run_*.sh")):
        text = f.read_text(errors="replace")
        marker = re.search(r'say "-----.*?\n', text)
        if not marker:
            continue
        line = marker.group(0)
        # the command line is everything after the marker
        body = text[marker.end():]
        declared, actual = flags_in(line), flags_in(body)
        diffs = [(k, declared[k], actual[k]) for k in declared if k in actual and declared[k] != actual[k]]
        checked += 1
        if diffs:
            bad += 1
            print(f"MISMATCH {f.name}")
            for k, d, a in diffs:
                print(f"    {k}: marker says {d}, command uses {a}")
    print(f"checked {checked} runners, {bad} with a marker that disagrees with its own flags")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
