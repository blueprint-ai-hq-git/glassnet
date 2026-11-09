#!/usr/bin/env python3
"""Grade the 16M plain-SGD SIX-epoch arm against E1-E5 (docs/history/DATASCALE-16M-SGD-EP6-PREDICTIONS.md).

Prints the compared values beside every verdict. Reads the log only; never edits it.
Baseline: 28.30% / ppl 80.15, three epochs at the same rung (lens/runs/DATASCALE-16M-NOGATE.txt:136).
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "lens/runs/DATASCALE-16M-SGD-EP6.txt"
BASE_FILE = ROOT / "lens/runs/DATASCALE-16M-NOGATE.txt"
BASE_LINE = 136
BASE_VAL, BASE_PPL, EPOCHS = 28.30, 80.15, 6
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
    base = BASE_FILE.read_text(errors="replace").splitlines()
    pinned = base[BASE_LINE - 1] if len(base) >= BASE_LINE else ""
    print(f"baseline pin {BASE_VAL}% / ppl {BASE_PPL} on {BASE_FILE.name}:{BASE_LINE} -> "
          f"{'ok' if (f'{BASE_VAL}' in pinned and f'{BASE_PPL}' in pinned) else 'MOVED - do not trust this run'}")
    eps = [m for m in (EP_RE.match(l) for l in lines) if m]
    fin = [m for m in (FIN_RE.match(l) for l in lines) if m]
    if not fin:
        print(f"epochs done: {len(eps)} of {EPOCHS} -> UNDETERMINED (no final line yet)")
        for m in eps[-3:]:
            print(f"  ep {m.group(1)}/{m.group(2)}  VAL ppl {m.group(3)}  acc {m.group(4)}%")
        return 0
    f = fin[-1]
    ppl, val, cpass, ctot = float(f.group(1)), float(f.group(2)), int(f.group(3)), int(f.group(4))
    mech = re.search(r"MECHANICAL: agreement-step lines=(\d+)\s+gate-step lines=(\d+)", "\n".join(lines))
    gate = (int(mech.group(1)) + int(mech.group(2))) if mech else sum(
        1 for l in lines if "agreement step" in l or re.match(r"^    gate step", l))
    method_ok = any("METHOD: standard" in l for l in lines)
    lr_ok = any("lr 0.4 decaying linearly to 0.2" in l for l in lines)
    # the runner appends the last epoch/final lines to its own log on completion, so raw matches can repeat a line; count
    # DISTINCT epoch numbers, otherwise a clean 6-epoch run reports "7/6 epochs" (it did).
    distinct = sorted({int(m.group(1)) for m in eps})
    print(f"result: VAL {val}%  ppl {ppl}  concepts {cpass}/{ctot}  ({len(distinct)}/{EPOCHS} epochs)")
    d = round(val - BASE_VAL, 2)
    verdict("E1 six epochs beat three", val > BASE_VAL, f"{val} vs {BASE_VAL} ({d:+.2f} pp)")
    verdict("E2 lands 28.2-29.6", 28.2 <= val <= 29.6, f"{val} vs 28.2-29.6")
    verdict("E3 ppl < 80.15", ppl < BASE_PPL, f"{ppl} vs {BASE_PPL}")
    verdict("E4 0 gate lines, METHOD standard, lr 0.4", gate == 0 and method_ok and lr_ok,
            f"{gate} gate lines, standard={method_ok}, lr0.4={lr_ok}")
    verdict("E5 concepts >= 36", cpass >= 36, f"{cpass}/{ctot}")
    if abs(d) < 1.0:
        print(f"  note: the margin is inside 1.0 pp - report it as a magnitude, not a settled effect")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
