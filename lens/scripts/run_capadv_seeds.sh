#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# REPLICATE THE PARITY RESULT. The unit-advantage arm measured -0.08 points: readable 15,977 params (4 patches x 56 -> 21 concepts) against a matched plain control at
# 15,910 params (784 -> 20 hidden), concepts passing 20/21. That is a 1.38-point improvement over the previous best matched gap (-1.46) and it is ONE SEED.
#
# The project rule is three seeds minimum before a claim, and a single favourable seed is exactly the case where that rule earns its keep.
#
# WHAT CHANGED ARCHITECTURALLY, which is why this is not a tuning accident to be embarrassed about:
#   front-end patch 7 -> 14 (16 patches -> 4): each concept unit now sits on 4 x 56 = 224 features instead of 16 x 64 = 1024.
#   So the readable model spends most of its budget on the patch embedding and keeps a small, cheap, heavily-regularised concept layer - 21 units of 224 features - while the
#   plain control spends almost all of its budget on one wide hidden layer (784 -> 20). The concepts are also region-shaped formulas (top_half_heavier, centre_heavier,
#   has_flat_region), and coarse 14x14 patches match region concepts better than 7x7 patches do.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the 3-seed mean gap lands between -0.6 and +0.6 points (parity within noise)
#   P2 sd across the three seeds is at most 0.6 points
#   P3 concept honesty stays >= 85% on every seed
# FALSIFIER: the 3-seed mean is at or below -1.0 points. Then -0.08 was a favourable seed, the matched-gap finding of ~-1.5 stands, and the parity claim is RETRACTED on the page
# where it was made, not quietly dropped.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/CAPADV-SEEDS.txt
: > "$OUT"
for s in 0 1 2; do
  echo "=== unit-advantage readable vs matched plain, seed $s ===" | tee -a "$OUT"
  nice -n 19 ionice -c3 taskset -c 8,9,10,11 .venv-gpu/bin/python3 -u lens/scripts/train_image.py \
      --d 56 --patch 14 --lam-concept 0.3 --epochs 24 --batch 256 --lr 0.3 --seed "$s" --extra none \
      --min-support 0.002 --out capadv3_s$s 2>&1 | tee -a lens/runs/capadv3_s$s.full.log \
      | grep -E "READABLE|PLAIN|delta|concepts passing" | tee -a "$OUT"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "ARM FAILED rc=$rc (full output: lens/runs/capadv3_s$s.full.log)" | tee -a "$OUT"; fi
done
echo "" | tee -a "$OUT"
echo "=== summary over 3 seeds ===" | tee -a "$OUT"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 - <<'PY' 2>&1 | tee -a lens/runs/CAPADV-SEEDS.txt
import glob, json, statistics as st
vals = []
for p in sorted(glob.glob("lens/runs/image/**/capadv3_s*_log.json", recursive=True)):
    d = json.load(open(p))
    res = d.get("results", d)
    r = 100.0 * res["readable"]["history"][-1]["test_acc"]
    pl = 100.0 * res["plain"]["history"][-1]["test_acc"]
    au = d.get("audit", {})
    hon = 100.0 * au.get("n_pass", 0) / max(au.get("n_concepts", 1), 1)
    vals.append((p.split("/")[-1], r, pl, r - pl, hon))
    print("%-26s readable %.2f%%  plain %.2f%%  gap %+.2f  honesty %.1f%%" % (p.split("/")[-1], r, pl, r - pl, hon))
if vals:
    g = [v[3] for v in vals]; m = st.mean(g); sd = st.pstdev(g) if len(g) > 1 else 0.0
    print("")
    print("gap over %d seeds: mean %+.2f  sd %.2f  (%s)" % (len(g), m, sd, ", ".join("%+.2f" % x for x in g)))
    print("P1 parity (-0.6..+0.6) -> %s" % ("HOLDS" if -0.6 <= m <= 0.6 else "FAILED"))
    print("P2 sd <= 0.6          -> %s (%.2f)" % ("HOLDS" if sd <= 0.6 else "FAILED", sd))
    print("P3 honesty >= 85%%     -> %s (%.1f%%)" % ("HOLDS" if min(v[4] for v in vals) >= 85 else "FAILED", min(v[4] for v in vals)))
    if m <= -1.0:
        print("FALSIFIER TRIGGERED: -0.08 was a favourable seed. The parity claim must be RETRACTED on the page where it was made.")
    else:
        print("FALSIFIER NOT TRIGGERED")
else:
    print("SUMMARY COULD NOT FIND ITS INPUTS (glob matched nothing). This is NOT evidence that the arms failed - check the per-seed full logs and the doubled output path.")
PY
echo "CAPADV-SEEDS COMPLETE" | tee -a "$OUT"
