#!/bin/bash
# DOES THE +0.87 POINT WINDOW EFFECT SURVIVE A SECOND INSTRUMENT?
#
# The three-seed paired result is positive on the TRAINER's line: +0.50 / +1.08 / +1.02, mean +0.87, t 4.71, CI [0.07, 1.66]. But the independent evaluator
# gave a NEGATIVE delta on the seed-0 pair (12.19% control vs 12.03% window), which is exactly why this morning's +0.50 was withdrawn. A delta that lives on
# only one instrument is not a delta, so this re-scores ALL SIX checkpoints on the independent instrument and recomputes the paired deltas there.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the sign holds on the independent instrument in at least 2 of 3 seeds
#   P2 the mean paired delta on the independent instrument is positive
#   P3 the independent numbers come out ~2-3 points below the trainer's on every checkpoint (the known protocol gap, not a window effect)
# FALSIFIER: the mean paired delta on the independent instrument is negative, or only 1 of 3 seeds keeps the sign -> the +0.87 is instrument-specific and
#   must be withdrawn for the second time, and the window bank's language-objective value is unestablished at this budget.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
echo "=== independent re-score of all six 3000-step window arms, $(date '+%F %T') ===" | tee lens/runs/WINSEEDS-RESCORE.txt
for n in win3kwinoff_K0 win3kwinon_K8 s1off_K0 s1on_K8 s2off_K0 s2on_K8; do
  env -u PYTHONPATH -u PYTHONHOME DRAW_SEED=4242 EVAL_CHUNKS=104 nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u tools/eval_any.py "lens/runs/chat/${n}_ep3000.npz" 2>&1 \
    | grep -E 'npz|SAME-DRAW' | sed "s/^/[$n] /" | tee -a lens/runs/WINSEEDS-RESCORE.txt
done
echo "--- paired deltas on the INDEPENDENT instrument (<unk>-excluded model accuracy) ---" | tee -a lens/runs/WINSEEDS-RESCORE.txt
python3 - <<'PY' 2>&1 | tee -a lens/runs/WINSEEDS-RESCORE.txt
import re
txt = open("lens/runs/WINSEEDS-RESCORE.txt").read()
blocks = re.findall(r"\[(\w+)\] +\S+\.npz.*?model <unk>-excluded\s+([0-9.]+)%", txt, re.S)
vals = {k: float(v) for k, v in blocks}
print("           ", vals)
for seed, off, on in (("seed0", "win3kwinoff_K0", "win3kwinon_K8"), ("seed1", "s1off_K0", "s1on_K8"), ("seed2", "s2off_K0", "s2on_K8")):
    if off in vals and on in vals:
        print("%s  control %.2f%%  window %.2f%%  paired delta %+.2f" % (seed, vals[off], vals[on], vals[on] - vals[off]))
    else:
        print("%s  MISSING (%s=%s %s=%s)" % (seed, off, vals.get(off), on, vals.get(on)))
PY
echo "WINSEEDS-RESCORE COMPLETE" | tee -a lens/runs/WINSEEDS-RESCORE.txt
