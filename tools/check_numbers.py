#!/usr/bin/env python3
"""check_numbers.py - every file this project cites must exist. A number without its source is a claim.

WHY. This project's rule is "no number without its subject, datum and source file". Pages drift: a path gets
renamed, a run directory is archived, and the citation silently rots while the number stays. That is how a
verifiable claim quietly becomes an unverifiable one.

This walks the markdown on the front page and in docs/, extracts every path cited inside backticks, and checks
it exists in the tree. It also reports how many numbers on the page have NO path near them at all, which is the
other failure: a figure nobody can trace.

    python3 tools/check_numbers.py            # report
    python3 tools/check_numbers.py --strict   # non-zero exit if anything is missing

It checks existence, not content: a file that exists may still not contain the quoted number, and this tool
says so rather than implying more than it did.
"""
import argparse
import os
import re
import sys

# paths that are cited but live outside the public tree by design
PRIV = os.environ.get("GLASSNET_PRIVATE_ROOT", "")
KNOWN_ABSENT = {
    "lens/runs/chat/",          # run directories are gitignored; the numbers citing them are marked private
    "lens/runs/",
}

PATH_RE = re.compile(r"`([A-Za-z0-9_./\-]+\.(?:py|md|json|npz|sh|toml|txt|jsonl))`")
NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\s?(?:%|points|seconds|s\b)|\b\d+\.\d{2,}\b|\b\d{1,3}(?:,\d{3})+\b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--list-all", action="store_true", help="print every missing citation, not the first 25")
    ap.add_argument("--write-report", default=None, help="write a markdown report of every missing citation")
    a = ap.parse_args()

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = []
    for name in ("README.md", "STATUS.md"):
        p = os.path.join(here, name)
        if os.path.exists(p):
            files.append(p)
    dd = os.path.join(here, "docs")
    if os.path.isdir(dd):
        for n in sorted(os.listdir(dd)):
            if n.endswith(".md") and n != "CITATION-AUDIT.md":
                # skip our own report: it TABLES the cited filenames, so scanning it counted
                # every unopenable path AGAIN as a new citation and inflated the total from 90 to 177
                files.append(os.path.join(dd, n))

    # resolve bare filenames by searching the tree once - the first version tested them at the repo root,
    # which turned every `history.jsonl` citation into a false "missing" and produced 989 bogus failures.
    by_name = {}
    for root, dirs, fnames in os.walk(here):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "node_modules")]
        for fn in fnames:
            by_name.setdefault(fn, []).append(os.path.join(root, fn))

    cited, missing, private = 0, [], []
    numbers_total, lines_with_number_only = 0, 0
    for f in files:
        rel = os.path.relpath(f, here)
        for ln, line in enumerate(open(f, encoding="utf-8", errors="ignore"), 1):
            for m in PATH_RE.finditer(line):
                cited += 1
                tok = m.group(1)
                if tok.startswith("http"):
                    continue
                if any(tok.startswith(k) for k in KNOWN_ABSENT):
                    continue
                cand = os.path.join(here, tok)
                if os.path.exists(cand):
                    continue
                base = os.path.basename(tok)
                if "/" not in tok and base in by_name:
                    continue                      # bare name, found somewhere in the tree
                # artefacts that live in the gitignored run directories cannot exist in the public tree
                if tok.startswith("runs/") or "/runs/" in tok or tok.endswith("_history.jsonl") or tok.endswith(".npz"):
                    private.append((rel, ln, tok))
                    continue
                if base in by_name:
                    private.append((rel, ln, tok))   # named without its directory but present somewhere
                    continue
                missing.append((rel, ln, tok))
            if NUM_RE.search(line):
                numbers_total += 1
                if not PATH_RE.search(line) and "`" not in line:
                    lines_with_number_only += 1

    print("checked %d markdown file(s)" % len(files))
    print("paths cited inside backticks : %d" % cited)
    print("cited by bare name, found     : %d (resolved by search, not by the root path)"
          % (cited - len(missing) - len(private)))
    print("private run artefacts         : %d (gitignored by design: lens/runs/, .npz, *_history.jsonl)"
          % len(private))
    print("GENUINELY MISSING             : %d" % len(missing))
    for rel, ln, tok in (missing if a.list_all else missing[:25]):
        print("  %s:%d  %s" % (rel, ln, tok))
    if len(missing) > 25 and not a.list_all:
        print("  ... and %d more (use --list-all)" % (len(missing) - 25))
    print("\nlines carrying a number      : %d" % numbers_total)
    print("  of those, no backticked path on the same line: %d" % lines_with_number_only)
    print("\nSCOPE: this checks that cited FILES EXIST, not that a file contains the quoted number. A missing")
    print("citation is a broken link to evidence; a number with no citation at all is the stronger fault, and")
    print("both are reported above so the page can be judged rather than trusted.")
    if a.write_report:
        lines = ["# Citation audit - every reference this project makes to a file a reader cannot open", "",
                 "Generated by `tools/check_numbers.py`. This file exists so the damage is visible rather than", "assumed absent.", "",
                 "Scope: existence only. A file that exists may still not contain the quoted number.", "",
                 "## Dead citations - the file exists **nowhere**, in the public tree or the private one", "",
                 "These cannot be fixed by publishing anything: the artefact is gone, and the number it supported",
                 "cannot be re-derived. Editing the sentence that cites it is the only honest repair.", "",
                 "| document:line | cited file |", "|---|---|"]
        dead_all = [x for x in missing if not os.path.exists(os.path.join(PRIV, x[2]))]
        priv = [x for x in missing if os.path.exists(os.path.join(PRIV, x[2]))]
        # a citation the page itself marks as "not retained" is a DOCUMENTED gap, not an erased one:
        # it must still be COUNTED, so that annotating a sentence can never improve this number.
        def _documented(rel, ln):
            try:
                line = open(os.path.join(os.getcwd(), rel)).read().splitlines()[ln - 1]
            except Exception:
                return False
            return "not retained - see docs/CITATION-AUDIT.md" in line
        dead_silent = [x for x in dead_all if not _documented(x[0], x[1])]
        dead_doc = [x for x in dead_all if _documented(x[0], x[1])]
        dead = dead_silent
        for rel, ln, tok in dead:
            lines.append("| `%s:%d` | `%s` |" % (rel, ln, tok))
        lines += ["", "## Documented gaps - the page itself says this file was not retained", "",
                  "Counted, not erased: annotating a sentence does not remove it from the total.", "",
                  "| document:line | cited file |", "|---|---|"]
        for rel, ln, tok in dead_doc:
            lines.append("| `%s:%d` | `%s` |" % (rel, ln, tok))
        lines += ["", "## Private citations - the file exists only in the working tree", "",
                  "Fixable by publishing the file (after the publish gate) or by marking the citation private.", "",
                  "| document:line | cited file |", "|---|---|"]
        for rel, ln, tok in priv:
            lines.append("| `%s:%d` | `%s` |" % (rel, ln, tok))
        lines += ["", "## Totals", "",
                  "- dead and silent (the worst case, nobody warns the reader): **%d**" % len(dead_silent),
                  "- dead but documented at the point of use: **%d**" % len(dead_doc),
                  "- private to the working tree: **%d**" % len(priv),
                  "- total citations a reader cannot open: **%d**" % len(missing), ""]
        open(a.write_report, "w").write("\n".join(lines))
        print("wrote %s (dead %d, private %d)" % (a.write_report, len(dead), len(priv)))
    if a.strict and missing:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
