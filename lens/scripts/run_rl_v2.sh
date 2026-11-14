#!/bin/bash
# LENS-PG v2 vs v1: does counting and dropping dead groups change anything? (2026-11-14)
#
# WHY: wiring v2 in produced the first direct measurement of the mechanism behind 9/9 acc_gen 0.00 - 44.6% of sampled
# groups (428 of 960) carry EXACTLY zero advantage and so contribute nothing to the gradient. This arm asks whether the
# three v2 additions (variance gate with counting, curriculum, repetition term) change any outcome on an equal-compute
# comparison.
#
# EQUAL COMPUTE, by samples drawn rather than by steps: v1 uses group 8 x 800 steps = 6,400 samples per seed; v2 uses
# group 16 x 400 steps = 6,400 samples per seed. Same number of sampled continuations, same learning rate, same seed.
# Runs on CPU: the addition task model is 7,342 parameters, so the GPU is not needed and stays free for the training line.
#
# ARMS (3 seeds each):
#   v1  --steps 800 --group 8                       (the existing recipe, nothing changed)
#   v2  --steps 400 --group 16 --lens-adv-clip 3.0 --lens-rep 0.2 --lens-band 0.10,0.90
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1  v2 reports dead_fraction below 0.50 at group 16 (it was 0.446 at group 8);
#   P2  v2 moves acc_gen ABOVE ZERO - no arm in this project has ever done that (0.00 in 9 of 9);
#   P3  v2 beats v1 on acc_in by at least 2 points at equal compute.
# FALSIFIER: if v2's acc_in is within 1 point of v1's, the variance gate / curriculum / repetition machinery does not change
# outcomes on this task, and the binding constraint is the reward or the task itself rather than the estimator - which
# would mean our RL line needs a different objective, not a better estimator.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p lens/runs/rl_v2
OUT=lens/runs/RL-V2-VERDICT.txt
: > "$OUT"
rc_all=0
for S in 0 1 2; do
  echo "=== seed $S : v1 (group 8, 800 steps) ===" | tee -a "$OUT"
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm rl --task sum \
    --steps 800 --batch 16 --group 8 --device cpu --lr 0.05 --seed $S --out lens/runs/rl_v2 \
    2>&1 | grep -E 'RESULT|signal' | tee -a "$OUT"
  echo "v1 seed $S rc=$?" | tee -a "$OUT"
  echo "=== seed $S : v2 (group 16, 400 steps, variance gate + curriculum + repetition) ===" | tee -a "$OUT"
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/rl_compare.py --arm rl --task sum \
    --steps 400 --batch 16 --group 16 --device cpu --lr 0.05 --seed $S --out lens/runs/rl_v2 \
    --lens-adv-clip 3.0 --lens-rep 0.2 --lens-band 0.10,0.90 \
    2>&1 | grep -E 'RESULT|signal|curriculum' | tee -a "$OUT"
  echo "v2 seed $S rc=$?" | tee -a "$OUT"
done
echo "=== summary ===" | tee -a "$OUT"
.venv-gpu/bin/python3 - <<'PY' 2>&1 | tee -a "$OUT"
import json, glob, statistics as st
rows = {}
for line in open("lens/runs/RL-V2-VERDICT.txt"):
    if line.startswith("RESULT "):
        d = json.loads(line[7:])
        rows.setdefault(("v2" if d.get("dead_fraction") is not None and d["steps"] == 400 else "v1"), []).append(d)
for arm in ("v1", "v2"):
    rs = rows.get(arm, [])
    if not rs:
        print("%s: no results" % arm); continue
    ai = [100*r["acc_in"] for r in rs]; ag = [100*r["acc_gen"] for r in rs]
    df = [100*r.get("dead_fraction", 0) for r in rs]
    print("%s: n=%d acc_in %.2f +/- %.2f | acc_gen %.2f +/- %.2f | dead_fraction %.1f%%"
          % (arm, len(rs), st.mean(ai), st.stdev(ai) if len(ai) > 1 else 0.0,
             st.mean(ag), st.stdev(ag) if len(ag) > 1 else 0.0, st.mean(df)))
PY
if [ "$rc_all" -ne 0 ]; then echo "RL-V2 FAILED rc=$rc_all"; exit "$rc_all"; fi
echo "RL-V2 COMPLETE"
