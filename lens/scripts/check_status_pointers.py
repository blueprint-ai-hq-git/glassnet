#!/usr/bin/env python3
"""Check every path:line pointer written on the public pages.

check_public_cites.py grades percentage claims (the cited line must hold the number).
This script grades the POINTER itself for every file.ext:line token on STATUS.md and
README.md: the file must exist under one of the project roots and the cited line
number must be inside the file. Read-only, no model or weights touched.

Usage: python3 lens/scripts/check_status_pointers.py [--json out.json]
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAGES = ["STATUS.md", "README.md"]
ROOTS = ["", "lens/runs", "lens", "docs", "docs/history", "lens/scripts", "tools", "data"]
PAT = re.compile(r'(?<![A-Za-z0-9_])([A-Za-z0-9_][A-Za-z0-9_./-]*\.(?:md|txt|json|py|log|csv|sh|npz)):(\d+)')


def resolve(name):
    for r in ROOTS:
        p = os.path.join(ROOT, r, name) if r else os.path.join(ROOT, name)
        if os.path.isfile(p):
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()

    seen = {}
    rows = []
    for page in PAGES:
        path = os.path.join(ROOT, page)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8", errors="replace") as f:
            for n, line in enumerate(f, 1):
                for m in PAT.finditer(line):
                    ref, ln = m.group(1), int(m.group(2))
                    key = (ref, ln)
                    if key not in seen:
                        seen[key] = (page, n)
                        rows.append((page, n, ref, ln))

    nlines = {}
    ok = 0
    problems = []
    for page, n, ref, ln in rows:
        p = resolve(ref)
        if p is None:
            problems.append({"page": page, "line": n, "ref": f"{ref}:{ln}",
                             "problem": "file not found under any root"})
            continue
        if p not in nlines:
            with open(p, encoding="utf-8", errors="replace") as f:
                nlines[p] = sum(1 for _ in f)
        if ln < 1 or ln > nlines[p]:
            problems.append({"page": page, "line": n, "ref": f"{ref}:{ln}",
                             "problem": f"line out of range (file has {nlines[p]} lines)"})
        else:
            ok += 1

    total = len(rows)
    print(f"pointers checked: {total}   resolved: {ok}   fully resolved: "
          f"{sum(1 for r in rows if resolve(r[2]) is not None and 1 <= r[3] <= nlines.get(resolve(r[2]), 0))}   problems: {len(problems)}")
    for pr in problems[:30]:
        print(f"  {pr['page']}:{pr['line']}  {pr['ref']}  -> {pr['problem']}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"checked": total, "ok": ok, "problems": problems}, f, indent=2)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
