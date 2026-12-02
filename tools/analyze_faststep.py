#!/usr/bin/env python3
"""THE FAST-STEP A/B VERDICT, and it only exists to answer two questions separately.

WHY
The device-native step was measured at 8.38 ms against 157.19 ms per step on the GPU (18.77x) by
tools/check_opt_device_parity.py, on synthetic tensors, on the optimiser alone. A microbenchmark like that cannot tell you what a real epoch costs, and it cannot
tell you whether the faster path still learns the same thing. Both questions have to be answered before the flag becomes the default, and the second one comes
first: a flag that changes the learning is not adopted however fast it is.

THE TWO QUESTIONS
  1. SAME RULE - per epoch, the fast arm's train loss must be within 1% of the host arm's and its held-out assistant accuracy within 0.50 points. Both arms
     use the same seed, data, epochs, batch and rule; the only difference is the flag.
  2. FASTER - the fast arm's wall clock per epoch must be at least 2.00x lower. If it is not, the transfer cost was not where the time went and the
     microbenchmark was measuring the wrong thing.

WHAT IT REFUSES
  - It will not compare arms of different length; a 3-epoch run against a 2-epoch run is refused out loud.
  - It will not quote a speedup from a run whose epochs are too short to have spent time in the optimiser (under 60 s in total), because two steps and a
    model build are all startup cost: at that size the ratio measures Python, not the step.
  - It will not average the two conclusions into one "win": SAME RULE and FASTER are reported and judged separately.

  python3 tools/analyze_faststep.py --host lens/runs/chat/faststep_host_s0_history.jsonl \
                                   --fast lens/runs/chat/faststep_fast_s0_history.jsonl
"""
import argparse
import json
import sys


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if not rows:
        raise SystemExit("REFUSING: %s has no rows" % path)
    return rows


def per_epoch(rows):
    return {
        "loss": [r.get("train_loss") for r in rows],
        "acc": [(r.get("val_asst_acc") or 0.0) * 100.0 for r in rows],
        "secs": [r.get("seconds") or 0.0 for r in rows],
        "epochs": [r.get("epoch") for r in rows],
    }


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--fast", required=True)
    ap.add_argument("--loss-tol", type=float, default=0.01, help="relative, per epoch")
    ap.add_argument("--acc-tol", type=float, default=0.50, help="points, per epoch")
    ap.add_argument("--speed-bar", type=float, default=2.00)
    args = ap.parse_args(argv)

    h, f = per_epoch(load(args.host)), per_epoch(load(args.fast))
    if h["epochs"] != f["epochs"]:
        print("REFUSING: the arms ran different epochs, so nothing here is comparable.")
        print("  host: %s" % h["epochs"])
        print("  fast: %s" % f["epochs"])
        return 2

    print("%-6s %-14s %-14s %-12s %-12s %s" % ("epoch", "host loss", "fast loss", "rel diff", "acc diff", "host s / fast s"))
    worst_loss, worst_acc = 0.0, 0.0
    for i, ep in enumerate(h["epochs"]):
        hl, fl = h["loss"][i] or 0.0, f["loss"][i] or 0.0
        rel = abs(hl - fl) / max(abs(hl), 1e-12)
        da = f["acc"][i] - h["acc"][i]
        worst_loss, worst_acc = max(worst_loss, rel), max(worst_acc, abs(da))
        print("%-6d %-14.4f %-14.4f %-12.2e %+12.3f   %.2f / %.2f"
              % (ep, hl, fl, rel, da, h["secs"][i], f["secs"][i]))

    same_rule = worst_loss <= args.loss_tol and worst_acc <= args.acc_tol
    print("\nQ1 SAME RULE: worst relative loss difference %.2e (bar %.2e), worst accuracy difference %.3f points (bar %.2f) -> %s"
          % (worst_loss, args.loss_tol, worst_acc, args.acc_tol, "SAME RULE" if same_rule else "DIFFERENT LEARNING"))

    tot_h, tot_f = sum(h["secs"]), sum(f["secs"])
    if min(tot_h, tot_f) < 60.0:
        print("Q2 FASTER: NOT JUDGED. These runs spent %.1f s and %.1f s in total, which is startup and model build rather than optimisation. "
              "The ratio measures Python, not the step." % (tot_h, tot_f))
        return 0 if same_rule else 1

    ratio = (tot_h / tot_f) if tot_f else float("nan")
    faster = ratio >= args.speed_bar
    print("Q2 FASTER: %.1f s host against %.1f s fast over %d epochs, ratio %.2fx (bar %.2fx) -> %s"
          % (tot_h, tot_f, len(h["epochs"]), ratio, args.speed_bar, "FASTER" if faster else "NOT FASTER"))

    print()
    if same_rule and faster:
        print("VERDICT: the device-native step learns the same thing and spends %.2fx less time, so it becomes the default for our rule.")
        return 0
    if same_rule and not faster:
        print("VERDICT: same learning, no speed win. The transfer cost was not where the time went; the microbenchmark measured the wrong thing and the "
              "flag stays off.")
        return 1
    print("VERDICT: DIFFERENT LEARNING - the flag is not adopted at any speed. The divergence above is the report.")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
