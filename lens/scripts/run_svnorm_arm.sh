#!/bin/bash
# DOES RAISING THE MEAN SINGULAR VALUE KEEP A FACT LONGER? The repair the memory probe pointed at.
#
# Evidence for the target: the memory operator diag(1-tanh^2) @ Wh measured mean singular value 0.5613 on a trained checkpoint,
# predicting 0.01% retention over 16 steps; the spectral radius was a satisfied 0.9 and saturation was 0.00%. renorm_mean_sv
# lifts the mean to 0.95 with the largest singular value capped at 2.0 (uncapped it went to 3.54, which trades contraction for
# explosion).
#
# ONE VARIABLE: SVNORM on vs off. Same seed, data order, steps, everything else.
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 the trained model's memory-operator mean singular value lands near 0.95 instead of 0.56 (checked with the probe)
#   P2 held-out next-token accuracy is within 1.5 points of the control - if lifting the mean wrecks language modelling, the
#      states are exploding and the cap is in the wrong place
#   P3 delayed recall at 16 steps improves over the control. That is the whole point; if it does not move, the mean singular
#      value was not the binding constraint either and this line needs rethinking rather than more tuning.
# FALSIFIER: P2 failing by more than 1.5 points means instability; P3 failing means the repair is cosmetic.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-1200}
for spec in "0:svoff" "1:svon"; do
  sv="${spec%%:*}"; name="${spec##*:}"
  echo "=== $name SVNORM=$sv $(date '+%F %T') steps=$STEPS ==="
  env -u PYTHONPATH -u PYTHONHOME CK_PREFIX="$name" BATCH=32 STEPS="$STEPS" SVNORM="$sv" SV_TARGET=1.0 SV_CAP=2.0 \
    TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 READOUT_NORM=1 EVAL_CHUNKS=104 SEED=0 TGT_DELAY=0 \
    LOG="lens/runs/SVN-${name}.txt" taskset -c 4,5 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | grep -E 'RUN start|step 1200/1200|HELD-OUT' | tail -4
done
echo "--- side by side ---"
for n in svoff svon; do printf '%-6s ' "$n"; grep -E 'HELD-OUT' "lens/runs/SVN-${n}.txt" | tail -1; done
echo "--- the operator after training, both arms ---"
for n in svoff svon; do
  printf '%-6s ' "$n"
  env -u PYTHONPATH -u PYTHONHOME .venv-gpu/bin/python3 tools/saturation_probe.py "lens/runs/chat/${n}_ep${STEPS}.npz" 2>/dev/null | grep -E 'memory operator|mean singular value'
done
echo "SVNORM-ARM COMPLETE"
