#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# MATCHED READABILITY GAP, THREE SEEDS - the corrected number, with its uncertainty.
#
# WHY: docs/history/READABILITY-GAP-CORRECTION.md found the published 4.96-point gap compares a 24,458-parameter readable
# model to a 101,770-parameter plain baseline (4.2x). The matched 2-seed sweep measured -1.36 to -2.23. This run puts a
# standard deviation on it at 3 seeds, which is the minimum this project accepts for a claim.
#
# WHAT IT RUNS: the shipped readable config (d 64, patch 7, lam-concept 0.3, 24 epochs, batch 256, lr 0.3, --extra none)
# at seeds 0, 1, 2. Every arm trains a PLAIN control at a matched parameter count inside the same run, so the gap is
# measured, not assembled from separate runs.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1  mean matched gap lands between -1.0 and -2.6 points (the 2-seed values were -1.54 and -2.06);
#   P2  the gap is significantly smaller than 4.96 in magnitude - specifically the 3-seed mean is above -3.0 - which would
#       confirm the published headline was inflated by the size mismatch rather than by readability;
#   P3  concept honesty stays at or above 85% mean, because lam-concept is unchanged at 0.3 and the softlam arm (0.15) is the
#       one that bought accuracy with honesty.
# FALSIFIER: if the 3-seed mean gap is -3.0 or worse, the matched comparison agrees with the published 4.96 and my correction
# is WRONG - the size difference was not the explanation. In that case this document gets retracted in the same place it was
# published, not quietly edited.
#
# Never an inline command chain: launched through glassnet_chain.sh so the finish wakes the agent.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/MATCHED-GAP-3SEED.txt
: > "$OUT"
for s in 0 1 2; do
  echo "=== shipped readable vs matched plain, seed $s ===" | tee -a "$OUT"
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_image.py \
      --d 64 --patch 7 --lam-concept 0.3 --epochs 24 --batch 256 --lr 0.3 --seed "$s" --extra none \
      --out "match3_s$s" 2>&1 | tee -a "lens/runs/match3_s$s.full.log" \
      | grep -E "READABLE|PLAIN|delta|concepts passing" | tee -a "$OUT"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "ARM FAILED rc=$rc (full output: lens/runs/match3_s$s.full.log)" | tee -a "$OUT"
  fi
done
echo "" | tee -a "$OUT"
echo "=== summary over 3 seeds ===" | tee -a "$OUT"
.venv-gpu/bin/python3 - <<'PY' 2>&1 | tee -a lens/runs/MATCHED-GAP-3SEED.txt
import glob, json, re, statistics as st
# FIXED 2026-11-18: the glob was "lens/runs/image/**/match3_s*.json" but train_image.py writes "<out>_log.json" AND prefixes the run
# directory, so the real file is lens/runs/image/lens/runs/image/match3_s0_log.json. The glob matched nothing and the else-branch
# printed "NO RESULTS - every arm failed" while all three arms had passed - a false failure report. Glob now matches the actual name
# and the else-branch says what really happened (no inputs found), never "arms failed".
vals = []
for p in sorted(glob.glob("lens/runs/image/**/match3_s*_log.json", recursive=True)):
    d = json.load(open(p))
    r = 100.0*d["results"]["readable"]["history"][-1]["test_acc"]
    pl = 100.0*d["results"]["plain"]["history"][-1]["test_acc"]
    au = d.get("audit", {})
    hon = 100.0*au.get("n_pass", 0)/max(au.get("n_concepts", 1), 1)
    vals.append((p.split("/")[-1], r, pl, r-pl, hon))
    print("%-24s readable %.2f%%  plain %.2f%%  gap %+.2f  honesty %.1f%%" % (p.split("/")[-1], r, pl, r-pl, hon))
if vals:
    gaps = [v[3] for v in vals]
    m, sd = st.mean(gaps), (st.pstdev(gaps) if len(gaps) > 1 else 0.0)
    print("")
    print("matched gap, %d seeds: mean %+.2f  sd %.2f  (values %s)" % (len(gaps), m, sd, ", ".join("%+.2f" % g for g in gaps)))
    print("P1 mean gap between -1.0 and -2.6 -> %s" % ("HOLDS" if -2.6 <= m <= -1.0 else "FAILED"))
    print("P2 mean above -3.0 (i.e. NOT the published 4.96) -> %s" % ("HOLDS" if m > -3.0 else "FAILED"))
    print("P3 honesty >= 85%% mean -> %s (%.1f%%)" % ("HOLDS" if st.mean([v[4] for v in vals]) >= 85 else "FAILED", st.mean([v[4] for v in vals])))
    if m <= -3.0:
        print("FALSIFIER TRIGGERED: the matched comparison reproduces ~4.96, so the correction must be retracted.")
else:
    print("SUMMARY COULD NOT FIND ITS INPUTS (glob matched no match3_s*_log.json). This is NOT evidence that the arms failed - check the per-arm *.full.log files and the doubled path lens/runs/image/lens/runs/image/.")
PY
echo "MATCHED-GAP-3SEED COMPLETE"
