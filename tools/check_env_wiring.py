"""REFUSE TO LAUNCH ON A DEAD FLAG.

The single most expensive bug class in this project is a setting the launcher passes and the code never reads. Three separate incidents today:
  * RESUME= was silently ignored by the trainer (it had no resume path) - a "continuation" restarted from step 0
  * DRAW_SEED=777 was silently ignored by midband_split (the seed was hardcoded) - a "re-draw" re-measured the same windows, and the identical
    digits were the only clue
  * my own patch to wire DRAW_SEED matched `rng` while the variable is `rr`, applied nothing, and reported success

This tool takes a launcher script, finds every UPPERCASE variable it assigns in an env prefix for a python invocation, and checks that the python file
(or the module it imports) actually READS that name. Anything set but never read is reported as DEAD.

It is a name-based heuristic: it proves a name is never mentioned, not that a value is used correctly. That is exactly the check that would have caught
all three incidents, because in each case the name appeared nowhere.

Exit code is non-zero when a dead flag is found, so a launcher can gate on it.
"""
import os
import re
import sys

# names that are consumed by the interpreter/toolchain itself, not by project code
EXEMPT = {"PYTHONPATH", "PYTHONHOME", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
          "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TMPDIR", "HOME", "PATH", "LANG", "LC_ALL", "TZ"}


def read_text(p):
    try:
        return open(p, errors="ignore").read()
    except Exception:
        return ""


def find_targets(script):
    """The python files the script invokes."""
    txt = read_text(script)
    out = []
    for m in re.finditer(r"([A-Za-z0-9_./+-]+\.py)", txt):
        p = m.group(1)
        if "python" in p:
            continue
        out.append(p)
    return sorted(set(out))


def find_assigned(script):
    """UPPERCASE names assigned in the ENV PREFIX of a python invocation only.

    The first version collected every VAR= in the file, which flagged shell bookkeeping (RC=$?, CK=..., FAIL=0) as dead flags - 12 false positives
    across four launchers. A name only matters here if it is handed to the interpreter, so this walks back over the backslash-continued lines that
    immediately precede a line invoking a .py file and collects assignments from those lines only.
    """
    lines = read_text(script).splitlines()
    names = set()
    for i, ln in enumerate(lines):
        if ".py" not in ln or "python" not in ln:
            continue
        block = [ln]
        j = i - 1
        while j >= 0 and lines[j].rstrip().endswith("\\"):
            block.append(lines[j])
            j -= 1
        # ORDER MATTERS: the preceding continuation lines must come FIRST, or split(".py") below cuts off the very prefix we are looking for
        # (the first version appended them to the end and every launcher reported 0 flags - a guard that silently never fires)
        joined = " ".join(reversed(block))
        # stop the prefix at the interpreter itself
        joined = joined.split(".py")[0]
        for m in re.finditer(r"\b([A-Z][A-Z0-9_]{1,40})=", joined):
            names.add(m.group(1))
    return names


def mentions(path, name, depth=0, seen=None):
    """Does this file, or a module it imports from the project, read the name?"""
    if seen is None:
        seen = set()
    if path in seen or depth > 2:
        return False
    seen.add(path)
    txt = read_text(path)
    if not txt:
        return False
    if re.search(r"\b%s\b" % re.escape(name), txt):
        return True
    # follow project-local imports one or two hops (e.g. a trainer importing lens/train_tokmem.py)
    base = os.path.dirname(os.path.abspath(path))
    for m in re.finditer(r"^from\s+([A-Za-z0-9_.]+)\s+import|^import\s+([A-Za-z0-9_.]+)", txt, re.M):
        mod = (m.group(1) or m.group(2) or "").replace(".", "/")
        for cand in (os.path.join(base, mod + ".py"), os.path.join(base, mod, "__init__.py")):
            if os.path.exists(cand) and mentions(cand, name, depth + 1, seen):
                return True
    return False


def main(argv):
    if len(argv) < 2:
        print("usage: check_env_wiring.py <launcher.sh> [more.sh ...]")
        return 2
    dead_total = 0
    for script in argv[1:]:
        targets = find_targets(script)
        if not targets:
            print("%-46s no python target found - skipped" % os.path.basename(script))
            continue
        assigned = find_assigned(script)
        dead = []
        for name in sorted(assigned):
            if name in EXEMPT:
                continue
            if not any(mentions(t, name) for t in targets):
                dead.append(name)
        status = "OK" if not dead else "DEAD: " + ", ".join(dead)
        print("%-46s targets=%d flags=%d  %s" % (os.path.basename(script), len(targets), len(assigned - EXEMPT), status))
        dead_total += len(dead)
    print()
    print("DEAD FLAGS TOTAL: %d" % dead_total)
    return 1 if dead_total else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
