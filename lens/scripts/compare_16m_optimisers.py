#!/usr/bin/env python3
"""Compare the two 16M arms - plain SGD vs our step rule - against the prediction written before either result existed.

The prediction, from docs/history/DATASCALE-16M-SGD-RESULT.md (written 09:36, before this ladder's 16M arm had run):

    our rule should still win at 16M, but by LESS than the 2.24 pp it won at 500k

So three outcomes, named in advance:
    delta  > 0 and < 2.24   PREDICTION HELD   (advantage persists, shrinking with data)
    delta >= 2.24           PREDICTION WRONG IN THE OTHER DIRECTION (advantage grows with data)
    delta <= 0              PREDICTION FALSIFIED (SGD wins at 16M; several published sentences need rewriting)

Both arms are matched on everything except the optimiser (verified by diff in docs/history/16M-COLLISION.md): same
corpus, 16,000,000 windows, seed 0, 3 epochs, batch 256, lam-concept 0.3, assistant-only, turn-end, gates off.

The SGD arm's log is a MIXED file (it also holds this ladder's killed 16M attempt), so this refuses to read a log that
carries more than one METHOD signature - a first-match read would compare the wrong run.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OURS = ROOT / "lens/runs/DATASCALE-16M-OURS.txt"
SGD = ROOT / "lens/runs/DATASCALE-16M-NOGATE.txt"
OURS05 = ROOT / "lens/runs/DATASCALE-16M-OURS05.txt"
GAP_500K = 2.24      # ours 22.05 vs SGD 19.81 at 500k
EP_RE = re.compile(r"^\s+ep (\d+)/(\d+)\s+loss\s+([0-9.]+).*?VAL ppl ([0-9.]+) acc ([0-9.]+)%")
ASST_RE = re.compile(r"ASST\(by-position\) ppl [0-9.]+ acc ([0-9.]+)%")
FINAL_RE = re.compile(r"^\s+final VAL ppl ([0-9.]+)\s+acc ([0-9.]+)%\s+concepts (\d+)/(\d+)")


def methods(log: Path) -> set[str]:
    out = set()
    if not log.exists():
        return out
    for ln in log.read_text(errors="replace").splitlines():
        t = ln.strip()
        if t.startswith("METHOD:"):
            out.add("OURS STEP RULE" if "OURS STEP RULE" in t else ("standard" if "standard" in t else t[:40]))
    return out


def arm(log: Path, label: str, want: str):
    """Read one arm's epochs out of a log by ATTRIBUTING them to the METHOD line that precedes them.

    The SGD log is a mixed file: this ladder's killed 16M attempt wrote a METHOD line and no epochs, then the other
    loop's run wrote its own METHOD line and three epochs. Refusing the file outright (the first version) was safe but
    useless - the comparison could never be made. Attribution by position is sound for an append-only log: a run prints
    its METHOD once at start and its epochs after it.
    """
    if not log.exists():
        print(f"  {label}: log missing -> pending")
        return None
    cur = None
    val = ppl = asst = conc = None
    eps_total = 0
    for ln in log.read_text(errors="replace").splitlines():
        t = ln.strip()
        if t.startswith("METHOD:"):
            cur = "OURS STEP RULE" if "OURS STEP RULE" in t else ("standard" if "standard" in t else t[:40])
            continue
        if cur != want:
            continue
        m = EP_RE.match(ln)
        if m:
            eps_total = int(m.group(2))
            val, ppl = float(m.group(5)), float(m.group(4))
            ma = ASST_RE.search(ln)
            if ma:
                asst = float(ma.group(1))
            continue
        m = FINAL_RE.match(ln)
        if m:
            ppl, val = float(m.group(1)), float(m.group(2))
            conc = f"{m.group(3)}/{m.group(4)}"
    if val is None:
        print(f"  {label}: no finished epoch for method {want!r} -> pending")
        return None
    a = f"{asst:.2f}%" if asst is not None else "?"
    print(f"  {label}: VAL {val:.2f}%  ASST {a}  ppl {ppl:.2f}  concepts {conc}")
    return {"val": val, "ppl": ppl, "asst": asst, "conc": conc, "eps": eps_total}


def main() -> int:
    print("16M THREE-ARM: plain SGD, our rule at opt-lr 1.0, our rule at opt-lr 0.5")
    print("  the pair verdict (ours 1.0 vs SGD) is already known: PREDICTION FALSIFIED at -3.72 pp")
    a = arm(OURS, "ours   (opt-lr 1.0)", "OURS STEP RULE")
    b = arm(SGD, "SGD    (lr 0.4)    ", "standard")
    c = arm(OURS05, "ours05 (opt-lr 0.5)", "OURS STEP RULE")
    if not a or not b:
        print("\nUNDETERMINED - both arms must have finished before any comparison exists.")
        return 0
    # Z1, from NOGATE-16M-OPT05-PREDICTIONS.md, written before the 0.5 arm ran: accuracy recovers by > 0.5 pp.
    if c:
        rec = c["val"] - a["val"]
        print(f"\n  Z1 step-size probe: 0.5 {c['val']:.2f}% vs 1.0 {a['val']:.2f}%  ->  {rec:+.2f} pp")
        if rec > 0.5:
            print("  Z1 PASS - the smaller step recovers accuracy by more than 0.5 pp; the overshoot reading stands.")
        elif rec > 0:
            print("  Z1 WEAK - it recovers, but by less than the 0.5 pp the prediction required.")
        else:
            print("  Z1 FAIL - halving the step does not recover accuracy: the gap is the rule, not its step size.")
        print(f"  for reference, both our arms are still {c['val'] - b['val']:+.2f} / {a['val'] - b['val']:+.2f} pp vs SGD")
    else:
        print("\n  Z1 step-size probe: pending (0.5 arm has no finished epoch)")
    delta = a["val"] - b["val"]
    print(f"\n  ours {a['val']:.2f}%  vs  SGD {b['val']:.2f}%   delta {delta:+.2f} pp   (500k delta was {GAP_500K:+.2f})")
    if delta <= 0:
        print(f"  VERDICT: PREDICTION FALSIFIED - SGD wins at 16M by {abs(delta):.2f} pp.")
        print("  The step rule's advantage reverses with data. Sentences that treat it as an unconditional")
        print("  improvement need rewriting; the 500k +2.24 pp stands as a small-data result only.")
    elif delta < GAP_500K:
        print(f"  VERDICT: PREDICTION HELD - ours still wins, by {delta:.2f} pp, less than the {GAP_500K:.2f} at 500k.")
        print("  The advantage persists but shrinks with data. Report both deltas; do not generalise to 'always better'.")
    else:
        print(f"  VERDICT: PREDICTION WRONG IN THE OTHER DIRECTION - the gap grew to {delta:.2f} pp from {GAP_500K:.2f}.")
        print("  Say so plainly: the prediction, not the rule, was wrong.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
