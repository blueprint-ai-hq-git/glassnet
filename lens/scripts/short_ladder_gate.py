#!/usr/bin/env python3
"""short_ladder_gate.py - verdict for the short-stop ladder arms against the pre-registered gate.

PRE-REGISTERED GATE (written in docs/history/SHORT-STOP-LADDER.md before each arm ran):
  stop_by_eos >= 4/5 AND loops <= 1/5 AND held-out chat CE <= 2.3775.
The CE threshold is baseline CLEAN-CHAT-100M val chat CE 2.2775 + 0.10 (written in the doc, 13:25 IST).
ARMS AFTER 2026-12-26 (the 2-D latent-bank fix) have their own pre-registered CE bar, e.g. v5 =
base 3.2653 + 0.10 = 3.3653, because the fixed path changes the base. Pass it as the 3rd argument:
  short_ladder_gate.py <gate.txt> <sft.log> [ce_bar]   (default 2.3775 = v1-v3 bar).

Reads:  <gate.txt>  (eval_speech.py output, ends with "VERDICT: stop_by_eos S/5 | loops L/5 | ...")
        <sft.log>   (train_pool.py output, "VAL step N | chat CE X | best Y")
Prints one verdict line and exits 0 on PASS, 1 on FAIL, 2 if the inputs are unreadable/incomplete.
Nothing is written and no model is loaded.
"""
import re
import sys

CE_BAR = 2.3775
STOP_BAR = 4      # of 5
LOOPS_BAR = 1     # of 5 at most


def read(gate_path, log_path):
    gate_txt = open(gate_path, encoding="utf-8", errors="replace").read()
    m = re.search(r"stop_by_eos\s+(\d+)/5\s*\|\s*loops\s+(\d+)/5", gate_txt)
    if not m:
        return None
    stop, loops = int(m.group(1)), int(m.group(2))
    log_txt = open(log_path, encoding="utf-8", errors="replace").read()
    bests = [float(x) for x in re.findall(r"VAL [^\n]*?best\s+([0-9.]+)", log_txt)]
    if not bests:
        return None
    return stop, loops, min(bests)


def verdict(stop, loops, best_ce, ce_bar=CE_BAR):
    s_ok = stop >= STOP_BAR
    l_ok = loops <= LOOPS_BAR
    c_ok = best_ce <= ce_bar
    passed = s_ok and l_ok and c_ok
    return passed, ("PASS" if passed else "FAIL"), s_ok, l_ok, c_ok


def main():
    if len(sys.argv) not in (3, 4):
        print("usage: short_ladder_gate.py <gate.txt> <sft.log> [ce_bar]")
        return 2
    ce_bar = float(sys.argv[3]) if len(sys.argv) == 4 else CE_BAR
    got = read(sys.argv[1], sys.argv[2])
    if got is None:
        print(f"INCOMPLETE: cannot find stop/loops VERDICT in {sys.argv[1]} or VAL best CE in {sys.argv[2]}")
        return 2
    stop, loops, ce = got
    passed, word, s_ok, l_ok, c_ok = verdict(stop, loops, ce, ce_bar)
    print(f"GATE {word}: stop_by_eos {stop}/5 (need >={STOP_BAR}) {'ok' if s_ok else 'MISS'} | "
          f"loops {loops}/5 (need <={LOOPS_BAR}) {'ok' if l_ok else 'MISS'} | "
          f"best chat CE {ce:.4f} (need <={ce_bar:.4f}) {'ok' if c_ok else 'MISS'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
