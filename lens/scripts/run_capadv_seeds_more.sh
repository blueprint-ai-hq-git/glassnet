#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# THE VARIANCE FINDING NEEDS MORE SEEDS, AND IT IS THE INTERESTING ONE.
#
# 3-seed replication of the parity arm (lens/runs/CAPADV-SEEDS.txt):
#   readable  84.78  84.21  83.96   mean 84.32  sd 0.34  range 0.82
#   plain     84.86  85.80  81.52   mean 84.06  sd 1.85  range 4.28
#   gap       -0.08  -1.59  +2.44   mean +0.26  sd 1.66
#
# So the honest reading changed: the readable model is NOT reliably better, and it is not reliably worse. It has the same average accuracy and a SMALLER spread, while the plain
# control's accuracy jumps 4.3 points between seeds. P2 (gap sd <= 0.6) FAILED - the gap is a coin flip per seed - and the reason is the control, not the readable model.
#
# Three seeds cannot establish a variance difference. This arm runs seeds 3,4,5,6,7 so the comparison has 8 seeds per arm, and reports the two spreads side by side.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 with 8 seeds the readable sd stays at or below 1.0 point
#   P2 the plain control's sd stays at or above 1.5 points (i.e. the spread difference is not a 3-seed accident)
#   P3 the 8-seed mean gap stays within +-0.7 points
# FALSIFIER: the plain sd falls below 1.0 with 8 seeds. Then the 3-seed spread was an accident, there is no stability advantage, and that page gets the retraction.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/CAPADV-SEEDS8.txt
: > "$OUT"
for s in 3 4 5 6 7; do
  echo "=== unit-advantage readable vs matched plain, seed $s ===" | tee -a "$OUT"
  nice -n 19 ionice -c3 taskset -c 8,9,10,11 .venv-gpu/bin/python3 -u lens/scripts/train_image.py \
      --d 56 --patch 14 --lam-concept 0.3 --epochs 24 --batch 256 --lr 0.3 --seed "$s" --extra none \
      --min-support 0.002 --out capadv3_s$s 2>&1 | tee -a lens/runs/capadv3_s$s.full.log \
      | grep -E "READABLE|PLAIN|delta|concepts passing" | tee -a "$OUT"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "ARM FAILED rc=$rc (full output: lens/runs/capadv3_s$s.full.log)" | tee -a "$OUT"; fi
done
echo "" | tee -a "$OUT"
echo "=== 8-seed summary: accuracy and SPREAD of both architectures ===" | tee -a "$OUT"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 - <<'PY' 2>&1 | tee -a lens/runs/CAPADV-SEEDS8.txt
import glob, json, statistics as st
R, P = [], []
for p in sorted(glob.glob("lens/runs/image/**/capadv3_s*_log.json", recursive=True)):
    d = json.load(open(p)); res = d.get("results", d)
    R.append(100.0 * res["readable"]["history"][-1]["test_acc"])
    P.append(100.0 * res["plain"]["history"][-1]["test_acc"])
    print("%-24s readable %.2f%%  plain %.2f%%" % (p.split("/")[-1], R[-1], P[-1]))
print("")
if len(R) >= 2:
    g = [r - p for r, p in zip(R, P)]
    print("n=%d seeds" % len(R))
    print("readable: mean %.2f  sd %.2f  range %.2f" % (st.mean(R), st.pstdev(R), max(R) - min(R)))
    print("plain   : mean %.2f  sd %.2f  range %.2f" % (st.mean(P), st.pstdev(P), max(P) - min(P)))
    print("gap     : mean %+.2f  sd %.2f  (%s)" % (st.mean(g), st.pstdev(g), ", ".join("%+.2f" % x for x in g)))
    print("P1 readable sd <= 1.0 -> %s (%.2f)" % ("HOLDS" if st.pstdev(R) <= 1.0 else "FAILED", st.pstdev(R)))
    print("P2 plain sd >= 1.5    -> %s (%.2f)" % ("HOLDS" if st.pstdev(P) >= 1.5 else "FAILED", st.pstdev(P)))
    print("P3 mean gap within +-0.7 -> %s (%+.2f)" % ("HOLDS" if -0.7 <= st.mean(g) <= 0.7 else "FAILED", st.mean(g)))
    if st.pstdev(P) < 1.0:
        print("FALSIFIER TRIGGERED: no stability advantage. Retract on the page where it was claimed.")
    else:
        print("FALSIFIER NOT TRIGGERED")
else:
    print("SUMMARY COULD NOT FIND ITS INPUTS - not evidence that arms failed.")
PY
echo "CAPADV-SEEDS8 COMPLETE" | tee -a "$OUT"
