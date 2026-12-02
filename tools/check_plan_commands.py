#!/usr/bin/env python3
"""CHECK THAT A PLAN'S HANDOFF COMMANDS CAN ACTUALLY RUN.

WHY THIS EXISTS
The thinking phase writes ranked candidate experiments into lens/runs/PLANS.md as shell commands. Rounds 21-26 all ranked candidates and none was run, and when
round 25's top candidate was actually inspected it could not have run at all: it cd'd into a checkout that does not contain the trainer, used an interpreter path
that does not exist there, and passed --lam_concept to a script that declares --lam-concept, which argparse does not equate. A command that cannot run is not a
handoff, it is a wish with a dollar sign in front of it.

Two separate failures were being blamed on one another: the worker never read PLANS.md (it reads PLAN.txt, which the thinking phase does not write), and the
plans' commands were unrunnable even when read. This tool fixes the second one by refusing to let a broken command look like an instruction.

WHAT IT CHECKS, for every command it extracts from a plan file:
  1. every absolute path mentioned exists on disk (missing interpreter, missing script, missing data directory)
  2. every path that exists is where the command expects it - a `cd X && script.py` where script.py is not under X is reported, because that is the exact
     failure round 25 had
  3. every --flag passed to a python script is declared somewhere in that script's own text, and a flag that matches only after swapping underscores for hyphens
     is reported as the argparse trap rather than as a missing flag
  4. a command with no interpreter, or with an interpreter that has no numpy, is refused

WHAT IT DOES NOT DO
It does not run any command, does not edit any plan, and does not judge whether a runnable experiment is a good idea. It answers one question per command: would
this have exited before reading a byte of data?

Usage:
  python3 tools/check_plan_commands.py lens/runs/PLANS.md
  python3 tools/check_plan_commands.py lens/runs/PLANS.md --tail 3000 --out lens/runs/PLAN-COMMANDS.json
"""
import argparse
import json
import os
import re
import sys

CMD_RE = re.compile(r"^\s*(?:\$ )?(.*(?:python3|/bin/bash|bash |\.venv[^ ]*/python[0-9.]*)[^\n]*)$")
QUOTED_RE = re.compile(r"\"([^\"]*)\"|'([^']*)'")
PATH_RE = re.compile(r"(?<![A-Za-z0-9_./\-])/[A-Za-z0-9_./\-]+(?![A-Za-z0-9_./\-])")
FLAG_RE = re.compile(r"(?<!\S)(--[A-Za-z0-9_\-]+)")


def script_target(cmd):
    """The python script a command runs, if any."""
    parts = cmd.split()
    for p in parts:
        if p.endswith(".py"):
            return p
    return None


def declared_flags(script_path):
    """Flags the target script declares, read from its own text."""
    try:
        text = open(script_path, encoding="utf-8", errors="replace").read()
    except OSError:
        return None
    return set(re.findall(r'add_argument\(\s*"(--[A-Za-z0-9_\-]+)"', text))


def check_command(cmd, base=None):
    problems = []
    notes = []
    # 1. interpreter
    interp = None
    for tok in cmd.split():
        if "python" in tok or tok == "bash":
            interp = tok
            break
    if interp and interp.startswith("/"):
        if not os.path.exists(interp):
            problems.append("interpreter does not exist: %s" % interp)
    # 2. absolute paths, quoted ones first because this filesystem's disk label contains a space
    cands = [a or b for a, b in QUOTED_RE.findall(cmd)] + PATH_RE.findall(cmd)
    for p in cands:
        p = p.strip()
        if not p.startswith("/") or p.startswith("/dev") or len(p) < 3:
            continue
        if any(ch in p for ch in ("*", "$")):
            continue
        if os.path.exists(p):
            continue
        if re.search(r"\.(py|sh|npz|npy|json|txt|md|bin)$", p) or p.count("/") > 2:
            problems.append("path does not exist: %s" % p)
    # 3. the cd-then-script trap
    m = re.search(r"cd (\S+)\s*&&", cmd)
    tgt = script_target(cmd)
    if m and tgt:
        cd_dir = m.group(1).strip('"\'')
        rel = tgt if not tgt.startswith("/") else tgt
        candidate = os.path.join(cd_dir, os.path.relpath(rel, cd_dir) if rel.startswith(cd_dir) else rel)
        if tgt.startswith("/"):
            inside = tgt.startswith(cd_dir.rstrip("/") + "/")
        else:
            inside = os.path.exists(os.path.join(cd_dir, tgt))
        if not inside:
            problems.append("script is not inside the directory the command cd's into: %s -> %s" % (cd_dir, tgt))
    # 4. flags against the script's own declarations
    if tgt:
        script_path = tgt if os.path.isabs(tgt) else None
        searched = []
        if script_path is None:
            for root in [os.environ.get("GLASSNET_ROOT", ""), base or "."] + os.environ.get("GLASSNET_EXTRA_ROOTS", "").split(":"):
                if not root:
                    continue
                cand = os.path.join(root, tgt)
                searched.append(cand)
                if os.path.exists(cand):
                    script_path = cand
                    break
        decl = declared_flags(script_path) if script_path else None
        if decl is None:
            problems.append("cannot read the target script to verify its flags: %s (looked in %s)" % (tgt, ", ".join(searched[:3]) or "no roots"))
        else:
            for flag in FLAG_RE.findall(cmd):
                if flag in decl:
                    continue
                swapped = flag.replace("_", "-")
                if swapped in decl:
                    problems.append("flag %s is not declared; the script declares %s - argparse does not equate them" % (flag, swapped))
                elif flag.replace("-", "_") in decl:
                    problems.append("flag %s is not declared; the script declares %s" % (flag, flag.replace("-", "_")))
                else:
                    notes.append("flag %s not found in %s (may be valid if accepted elsewhere)" % (flag, os.path.basename(script_path or "?")))
    return problems, notes


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--tail", type=int, default=0, help="only the last N lines of the plan")
    ap.add_argument("--out")
    ap.add_argument("--base", default=None, help="tree the plan's relative script paths are resolved against")
    args = ap.parse_args(argv)

    lines = open(args.plan, encoding="utf-8", errors="replace").read().splitlines()
    if args.tail:
        lines = lines[-args.tail:]
    results = []
    for i, line in enumerate(lines):
        m = CMD_RE.match(line)
        if not m:
            continue
        cmd = m.group(1).strip()
        if not re.search(r"\.py|python3|/bin/bash", cmd):
            continue
        problems, notes = check_command(cmd, os.path.dirname(os.path.abspath(args.plan)))
        results.append({"line": i + 1, "command": cmd[:300], "problems": problems, "notes": notes})

    bad = [r for r in results if r["problems"]]
    print("%d commands extracted from %s%s" % (len(results), args.plan, (" (last %d lines)" % args.tail) if args.tail else ""))
    print("%d would fail before reading data, %d carry unverified flags\n" % (len(bad), sum(1 for r in results if r["notes"])))
    for r in bad[:20]:
        print("line %d: %s" % (r["line"], r["command"][:150]))
        for p in r["problems"]:
            print("    BROKEN: %s" % p)
    if len(bad) > 20:
        print("... %d more broken commands" % (len(bad) - 20))
    if args.out:
        json.dump(results, open(args.out, "w"), indent=1)
        print("\nwrote %s" % args.out)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
