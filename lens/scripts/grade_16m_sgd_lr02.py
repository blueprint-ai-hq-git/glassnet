#!/usr/bin/env python3
"""Grade the 16M plain-SGD lr 0.2 arm against Q1-Q5 in docs/history/DATASCALE-16M-SGD-LR02-PREDICTIONS.md.

Every verdict prints the compared values beside it. Reads only the log; never edits it.
Baseline: 28.30% / ppl 80.15 at 16M with the default lr (lens/runs/DATASCALE-16M-NOGATE.txt:136).
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "lens/runs/DATASCALE-16M-SGD-LR02.txt"
BASE_FILE = ROOT / "lens/runs/DATASCALE-16M-NOGATE.txt"
BASE_LINE = 136
BASE_VAL, BASE_PPL = 28.30, 80.15
EP_RE = re.compile(r"^\s+ep (\d+)/(\d+).*?VAL ppl ([0-9.]+)\s+acc ([0-9.]+)%")
FIN_RE = re.compile(r"^\s+final VAL ppl ([0-9.]+)\s+acc ([0-9.]+)%\s+concepts (\d+)/(\d+)")


def verdict(label, ok, detail):
    print(f"  {label}: {'PASS' if ok else 'FAIL'} - {detail}")


def main(path=None):
    log = Path(path) if path else LOG
    if not log.exists():
        print("no log yet -> UNDETERMINED")
        return 0
    lines = log.read_text(errors="replace").splitlines()
    # pin the baseline so a moved line fails loudly instead of grading a stale number
    base_lines = BASE_FILE.read_text(errors="replace").splitlines()
    pinned = base_lines[BASE_LINE - 1] if len(base_lines) >= BASE_LINE else ""
    print(f"baseline pin {BASE_VAL}% / ppl {BASE_PPL} on {BASE_FILE.name}:{BASE_LINE} -> "
          f"{'ok' if (f'{BASE_VAL}' in pinned and f'{BASE_PPL}' in pinned) else 'MOVED - do not trust this run'}")
    eps = [m for m in (EP_RE.match(l) for l in lines) if m]
    fin = [m for m in (FIN_RE.match(l) for l in lines) if m]
    if not fin:
        print(f"epochs done: {len(eps)} -> UNDETERMINED (no final line yet)")
        for m in eps:
            print(f"  ep {m.group(1)}/{m.group(2)}  VAL ppl {m.group(3)}  acc {m.group(4)}%")
        return 0
    f = fin[-1]
    ppl, val, cpass, ctot = float(f.group(1)), float(f.group(2)), int(f.group(3)), int(f.group(4))
    n_ep, n_tot = eps[-1].group(1), eps[-1].group(2)
    # The log carries its own authoritative summary: "MECHANICAL: agreement-step lines=0  gate-step lines=0".
    # Counting substring hits instead made THIS grader report FAIL on a clean run, because the summary line itself
    # contains both phrases. Read the summary; only fall back to counting real violation lines if it is absent.
    mech = re.search(r"MECHANICAL: agreement-step lines=(\d+)\s+gate-step lines=(\d+)", "\n".join(lines))
    if mech:
        gate = int(mech.group(1)) + int(mech.group(2))
    else:
        gate = sum(1 for l in lines if "agreement step" in l or re.match(r"^    gate step", l))
    method_ok = any("METHOD: standard" in l for l in lines)
    print(f"result: VAL {val}%  ppl {ppl}  concepts {cpass}/{ctot}  ({n_ep}/{n_tot} epochs)")
    d = round(val - BASE_VAL, 2)
    verdict("Q1 |delta| < 1.5 pp", abs(d) < 1.5, f"{d:+.2f} pp vs baseline {BASE_VAL}%")
    # one seed: a small delta must not be dressed up as a verdict either way. This project has already published a FAIL on a
    # 0.12 pp miss and an INSIDE on a 0.77 pp gain, so the wording here has to match the margin.
    if abs(d) < 1.0:
        print(f"  Q2 diagnostic: TOO CLOSE TO CALL ({d:+.2f} pp, inside the 1.0 pp one-seed margin) - this arm does not settle "
              f"whether the smaller-step finding generalises")
    elif val > BASE_VAL:
        print(f"  Q2 diagnostic: lr 0.2 WINS by {d:+.2f} pp - the smaller-step finding generalises past --method ours")
    else:
        print(f"  Q2 diagnostic: lr 0.2 does NOT win ({d:+.2f} pp) - scope 'smaller steps help' to --method ours")
    verdict("Q3 ppl <= 80.15", ppl <= BASE_PPL, f"{ppl} vs {BASE_PPL}")
    verdict("Q4 0 gate lines, METHOD standard", gate == 0 and method_ok, f"{gate} gate lines, method standard={method_ok}")
    verdict("Q5 concepts >= 36", cpass >= 36, f"{cpass}/{ctot}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
