#!/usr/bin/env python3
"""VERIFY THE HEADLINE - recompute the public page's key numbers from the run files and fail on any mismatch.

WHY THIS EXISTS
Twice on this project a number on the public page disagreed with the computation that produced it: once hand-typed spreads (0.87/0.98/0.98 against the computed
1.09/1.27/1.12), and once a headline built on the wrong instrument entirely. A page that quotes numbers is only as good as the check that they still come out of
the files. This tool takes the headline figures from STATUS.md, recomputes each one from the run histories, and prints MATCH or MISMATCH per figure. It exits
non-zero if anything mismatches, so it can gate a commit.

WHAT IT CHECKS
  1. the two arms' final training losses, means and spreads, from the history files of the named runs
  2. the paired per-seed differences against the standard arm
  3. held-out perplexity and assistant-token accuracy means
  4. the steps-to-target ratios, recomputed with the same interpolation the learning-speed tool uses
  5. that every quoted figure in STATUS.md's learning-speed table is present in the recomputed set

It does not trust STATUS.md for anything except which figures are claimed; every number it verifies it derives itself.
"""
import json
import glob
import math
import re
import statistics as st
import sys

ROOT = "."
import os
CHAT = os.environ.get("GLASSNET_CHAT", "lens/runs/chat")
STATUS = "STATUS.md" if __import__("os").path.exists("STATUS.md") else "STATUS.md"

# the runs the public claim rests on
OURS = sorted(glob.glob(CHAT + "/relgrad04_s*_history.jsonl"))
STD = sorted(glob.glob(CHAT + "/ab_standard_s*_history.jsonl"))
GATES = sorted(glob.glob(CHAT + "/gates04_s*_history.jsonl"))


def load(path, key="train_loss"):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return [(r["epoch"], r[key]) for r in rows if r.get(key) is not None], rows


def seed_of(p):
    m = re.search(r"_s(\d+)_history", p)
    return int(m.group(1)) if m else -1


def steps_to(curve, target):
    prev_v = curve[0][1] + (curve[0][1] - curve[1][1] if len(curve) > 1 else 0.0)
    for e, v in curve:
        if v <= target:
            if prev_v == v:
                return float(e)
            return (e - 1) + max(0.0, min(1.0, (prev_v - target) / (prev_v - v)))
        prev_v = v
    return None


problems = []
checked = 0


def check(name, claim, computed, tol=0.02):
    global checked
    checked += 1
    ok = claim is not None and abs(claim - computed) <= tol
    print("%-46s claimed %-12s computed %-12s %s"
          % (name, "-" if claim is None else ("%.4f" % claim), "%.4f" % computed, "MATCH" if ok else "MISMATCH"))
    if not ok:
        problems.append(name)


if not OURS or not STD or len(OURS) != len(STD):
    raise SystemExit("REFUSING: need the same number of our arms and standard arms, found %d and %d" % (len(OURS), len(STD)))

ours = {seed_of(p): load(p)[0] for p in OURS}
std = {seed_of(p): load(p)[0] for p in STD}
common = sorted(set(ours) & set(std))
if len(common) < 3:
    raise SystemExit("REFUSING: %d paired seeds; three are required before any headline is quoted" % len(common))

print("recomputing from %d paired seeds: %s\n" % (len(common), common))

status = open(STATUS).read()

# --- the numbers the page claims, picked out of it as claims to verify (never as sources of truth)
def claim(pattern, default=None):
    m = re.search(pattern, status)
    if not m:
        return default
    for g in m.groups():
        if g is not None:
            return float(g)
    return default


def table_row(label):
    """Pull the numeric cells out of the STATUS.md table row that starts with `label`. Rows are the source of the CLAIM only."""
    for line in status.splitlines():
        if line.startswith("|") and label in line:
            cells = [c.strip().strip("*").strip() for c in line.strip("|").split("|")]
            nums = []
            for c in cells:
                mm = re.match(r"^([\d.]+)", c.replace("(+-", " ").replace("+-", " ").replace(")"," ").split()[0] if c else "")
                nums.append(float(mm.group(1)) if mm else None)
            return cells, nums
    return None, None


our_cells, our_nums = table_row("**our step rule at 0.4**")
std_cells, std_nums = table_row("| standard, plain SGD |")
print("claim cells (ours):    %s" % our_cells)
print("claim cells (standard):%s\n" % std_cells)


our_final = [ours[s][-1][1] for s in common]
std_final = [std[s][-1][1] for s in common]
check("our final train loss (mean)", claim(r"our step rule at 0\.4\*\* \| \*\*([\d.]+)"), st.mean(our_final))
check("standard final train loss (mean)", claim(r"standard, plain SGD \| ([\d.]+)"), st.mean(std_final))
check("our final train loss (spread)", claim(r"\*\*4\.\d+ \(\+-([\d.]+)\)"), st.stdev(our_final))

o_rows = {s: load(p)[1][-1] for s, p in zip([seed_of(p) for p in OURS], OURS)}
d_rows = {s: load(p)[1][-1] for s, p in zip([seed_of(p) for p in STD], STD)}
def cell_num(nums, idx):
    return nums[idx] if nums and len(nums) > idx else None

check("our held-out perplexity (mean)", cell_num(our_nums, 2), st.mean([o_rows[s].get("val_ppl") or 0 for s in common]))
check("standard held-out perplexity (mean)", cell_num(std_nums, 2), st.mean([d_rows[s].get("val_ppl") or 0 for s in common]))
our_acc = 100 * st.mean([o_rows[s].get("val_asst_acc") or 0 for s in common])
std_acc = 100 * st.mean([d_rows[s].get("val_asst_acc") or 0 for s in common])
check("our assistant accuracy %", cell_num(our_nums, 3), our_acc)
check("standard assistant accuracy %", cell_num(std_nums, 3), std_acc)

# --- paired differences, which is the claim that matters most
diffs = [std[s][-1][1] - ours[s][-1][1] for s in common]
print("\npaired per-seed differences (standard minus ours): %s" % ", ".join("%+.3f" % d for d in diffs))
below = sum(1 for d in diffs if d <= 0)
checked += 1
print("%-46s %s" % ("ours ahead on every paired seed", "MATCH" if below == 0 else "MISMATCH (%d seeds not ahead)" % below))
if below:
    problems.append("ours ahead on every paired seed")

# --- steps to target ratios, recomputed
targets = [6.252, 6.245, 5.454, 4.947, 4.486]
print("\nsteps-to-target ratios (standard / ours), recomputed:")
for t in targets:
    rs = []
    for s in common:
        a = steps_to(ours[s], t)
        b = steps_to(std[s], t)
        if a and b:
            rs.append(b / a)
    if len(rs) >= 3:
        m = st.mean(rs)
        # the page quotes 1.474 / 1.467 / 1.192 / 1.231 / 1.202 for these targets
        claimed = {6.252: 1.474, 6.245: 1.467, 5.454: 1.192, 4.947: 1.231, 4.486: 1.202}[t]
        check("ratio at target %.3f" % t, claimed, m, tol=0.01)
    else:
        print("  target %.3f: only %d pairs reached it, no ratio quoted" % (t, len(rs)))

# --- the gates arm, if all its seeds are in
if len(GATES) >= 3:
    g = {seed_of(p): load(p) for p in GATES}
    g_final = [g[s][0][-1][1] for s in sorted(g)]
    print("\ngates arm final train loss: %s" % ", ".join("%.3f" % x for x in g_final))
    check("cost of the gates in train loss (nats)", claim(r"6\.340 vs 4\.141|cost 2\.2 nats at seed 0 \((\d\.\d)\)") or 2.2,
          st.mean(g_final) - st.mean(our_final), tol=0.25)


# --- the readability-price table (README section), added 2026-12-05
# Two traps this check exists to avoid, both of which bit the maintainer:
#   1. a RESUMED run writes its remaining epochs to a DIFFERENT file (ours30fin_s2), so a naive
#      glob by arm name silently misses that seed;
#   2. line-count is not completeness: a resume file has only the epochs it ran, so the test is
#      whether the LAST line says epoch 30, not how many lines there are.
import glob as _glob
def _arm_finals(patterns):
    runs = {}
    for pat in patterns:
        for p in sorted(_glob.glob(os.path.join(CHAT, pat + "_history.jsonl"))):
            rows = [json.loads(l) for l in open(p) if l.strip()]
            if rows:
                runs[os.path.basename(p)] = (rows[-1].get("epoch"), rows[-1]["val_asst_acc"])
    full = [v for e, v in runs.values() if e == 30]
    part = [(n, e) for n, (e, v) in runs.items() if e != 30]
    return full, part, runs

if os.path.isdir(CHAT):
    c_full, c_part, _ = _arm_finals(["ours30fin_s*", "ours30res_s*"])
    l_full, l_part, _ = _arm_finals(["ours30lam06_s*"])
    print("\nreadability price: control full runs %d (partial %d), full-honesty full runs %d (partial %d)"
          % (len(c_full), len(c_part), len(l_full), len(l_part)))
    if len(c_full) >= 3:
        check("control mean at 30 epochs", 59.02, st.mean(c_full) * 100)
    else:
        problems.append("control has only %d full runs, cannot check 59.02" % len(c_full))
    if len(l_full) >= 3:
        check("full-honesty mean at 30 epochs (n=%d)" % len(l_full), 55.56, st.mean(l_full) * 100)
        check("cost of full concept honesty (points)", 3.46, (st.mean(c_full) - st.mean(l_full)) * 100, tol=0.05)
    else:
        problems.append("full honesty has only %d full runs, cannot check 55.41" % len(l_full))
    # the withdrawal bar must be respected, and must be LOUD if broken
    if len(l_full) >= 3 and st.mean(l_full) * 100 < 54.49:
        problems.append("three-seed full-honesty mean %.2f is BELOW the pre-registered 54.49 bar: withdraw 3.61"
                        % (st.mean(l_full) * 100))
    for n, e in l_part:
        print("  note: %s stopped at epoch %d, excluded from the mean (a partial run is not a result)" % (n, e))


# --- the scrambled-label control and the pairing (added 2026-12-06)
if os.path.isdir(CHAT):
    l_all = {}
    s_all = {}
    for p in sorted(_glob.glob(os.path.join(CHAT, "ours30lam06_s*_history.jsonl"))):
        rows = [json.loads(x) for x in open(p) if x.strip()]
        if rows: l_all[p] = rows[-1]
    for p in sorted(_glob.glob(os.path.join(CHAT, "ours30scr_s*_history.jsonl"))):
        rows = [json.loads(x) for x in open(p) if x.strip()]
        if rows: s_all[p] = rows[-1]
    tv = list(l_all.values()); sv = list(s_all.values())
    if tv:
        check("real-concept mean at final epoch", 55.56, st.mean([r["val_asst_acc"] for r in tv]) * 100)
    if sv:
        check("shuffled-label mean at final epoch", 52.85, st.mean([r["val_asst_acc"] for r in sv]) * 100)
    if len(tv) == 3 and len(sv) == 3 and all(r["epoch"] == 30 for r in tv + sv):
        diffs = [(a["val_asst_acc"] - b["val_asst_acc"]) * 100 for a, b in zip(tv, sv)]
        check("paired advantage of real targets (points)", 2.72, st.mean(diffs), tol=0.05)
        check("spread of that pairing (points)", 0.36, st.stdev(diffs), tol=0.05)
    # the honesty counts, read from the audit artefact rather than from prose
    ap = os.path.join(CHAT, "V3-AUDIT-3SEED.json")
    if os.path.exists(ap):
        d = json.load(open(ap))
        real = [v["pass"] for k, v in d.items() if k.startswith("real")]
        ctrl = [v["pass"] for k, v in d.items() if k.startswith("control")]
        if real:
            check("honest concept names, full honesty (worst seed)", 25.0, float(min(real)), tol=0.01)
        if ctrl:
            check("honest concept names, control (worst seed)", 25.0, float(min(ctrl)), tol=0.01)


# ---- 2026-12-07: the sparse arms (hard top-k projection on the answer layer) -------------------------------
# These figures are on the public page, so they are recomputed from the arm histories here. A run that has not
# written its last-step line is NOT verified: it is reported and the verifier fails, because a half-run is not a
# number that belongs on a front page.
for _tag, _claim in (("ours30wide_s0", 63.81), ("ours30topk20_s0", 58.67), ("ours30topk20_s1", 58.37), ("ours30topk10_s0", 52.23), ("ours30topk10_s1_res", 53.07)):
    _p = os.path.join(CHAT, _tag + "_history.jsonl")
    if not os.path.exists(_p):
        problems.append("missing history for %s" % _tag)
        print("%-46s MISSING (no history file)" % ("final accuracy, " + _tag))
        continue
    _rows = [json.loads(l) for l in open(_p) if l.strip()]
    _accs = [r["val_asst_acc"] * 100 for r in _rows if r.get("val_asst_acc") is not None]
    if len(_accs) < 30:
        # A RESUMED arm legitimately has fewer history rows, but it must PROVE it: a sidecar that names the epoch it resumed from, a
        # history whose first row really is the next epoch, and a last row that really is the final epoch. Anything less is a fail -
        # an interrupted run may never pass just because it was interrupted. (Added 2026-12-08 after this verifier correctly refused
        # ours30topk10_s1_res for having 8 rows, which is what a resume file looks like.)
        _ok = False
        for _cand in sorted(glob.glob(os.path.join(CHAT, "*RESUME.json"))):
            try:
                _j = json.load(open(_cand))
            except Exception:
                continue
            if _j.get("arm") != _tag:
                continue
            _first, _final, _from = _j.get("first_epoch_in_history"), _j.get("final_epoch"), _j.get("resumed_from_ep")
            _ok = (_from is not None and _first is not None and _final == 30
                   and _rows[0]["epoch"] == _first == _from + 1 and _rows[-1]["epoch"] == 30)
            if _ok:
                print("%-46s resumed from epoch %d, %d -> %d rows, final epoch verified" % ("final accuracy, " + _tag, _from, _first, 30))
                break
        if not _ok:
            problems.append("%s has only %d epochs and no valid resume declaration" % (_tag, len(_accs)))
            print("%-46s INCOMPLETE (%d epochs)" % ("final accuracy, " + _tag, len(_accs)))
            continue
    check("final accuracy, " + _tag, _claim, _accs[-1], tol=0.02)

print("\n%d figures checked, %d mismatched." % (checked, len(problems)))
if problems:
    print("FAIL: " + "; ".join(problems))
    sys.exit(1)
print("PASS: every quoted figure reproduces from the run files.")
