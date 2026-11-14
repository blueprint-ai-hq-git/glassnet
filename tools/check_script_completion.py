#!/usr/bin/env python3
"""Find shell scripts that can report COMPLETE after a failing step.

WHY: on 2026-11-14 lens/scripts/run_confidence_audit.sh ran the audit, the audit exited rc=1 with FileNotFoundError, and
the script still printed "CONFIDENCE-AUDIT COMPLETE". The wake watching it then reported success for a run that never
happened. A wrapper that lies about failure is worse than no wrapper.

STATIC check only - it edits nothing.

A script counts as GUARDED only when its COMPLETE banner is conditioned on an explicit non-zero exit test, e.g.
    if [ "$rc" -ne 0 ]; then echo "... FAILED rc=$rc"; exit "$rc"; fi
Version 1 of this check also accepted any `|| exit`, which made every script starting with `cd "..." || exit 1` look
guarded - it reported 46 of 46 GUARDED, a false all-clear. Only the explicit form counts now.

Usage: python3 tools/check_script_completion.py [--dir lens/scripts]
Exit code 1 when any UNGUARDED script exists, so it can gate a release.
"""
import argparse, glob, os, re, sys

BANNER = re.compile(r"echo\s+[\"'][^\"']*COMPLETE[^\"']*[\"']")
CAPTURE = re.compile(r"\$\?")
# an explicit failure test on a captured code: [ "$rc" -ne 0 ] / [ "$rc" -eq 0 ] / [ $? -ne 0 ]
RC_TEST = re.compile(r"\[\s*\"?\$\{?(?:rc|\?)\}?\"?\s*-(?:ne|eq)\s*0\s*\]")


def classify(path):
    text = open(path, errors="ignore").read()
    banners = len(BANNER.findall(text))
    if not banners:
        return None, 0, 0
    captures = len(CAPTURE.findall(text))
    guarded = bool(RC_TEST.search(text))
    if guarded:
        return "GUARDED", banners, captures
    if captures == 0:
        return "UNGUARDED", banners, 0
    return "MIXED", banners, captures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="lens/scripts")
    ap.add_argument("--list", action="store_true", help="print every UNGUARDED/MIXED file")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.dir, "*.sh")))
    counts = {"GUARDED": [], "UNGUARDED": [], "MIXED": []}
    for f in files:
        cls, nb, nc = classify(f)
        if cls:
            counts[cls].append((os.path.basename(f), nb, nc))
    total = sum(len(v) for v in counts.values())
    print("scripts with a COMPLETE banner: %d of %d scanned in %s" % (total, len(files), a.dir))
    for cls in ("UNGUARDED", "MIXED", "GUARDED"):
        print("  %-10s %d" % (cls, len(counts[cls])))
    if a.list:
        for cls in ("UNGUARDED", "MIXED"):
            for name, nb, nc in counts[cls]:
                print("    %-10s %-46s banners=%d rc-captures=%d" % (cls, name, nb, nc))
    bad = len(counts["UNGUARDED"]) + len(counts["MIXED"])
    if bad:
        print("\n%d script(s) can print COMPLETE without a failure test. NOT edited here on purpose: changing dozens of arms"
              " at once is how quiet breakage happens. Fix each one as it is next used." % bad)
        return 1
    print("\nevery COMPLETE banner is guarded by an explicit rc test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
