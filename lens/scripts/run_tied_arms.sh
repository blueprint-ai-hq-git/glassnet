#!/bin/bash
# FLAW 1's REPAIR, MEASURED: tied readout (1,684,224 params) vs separate answer table (4,735,970 params).
#
# The audit found the answer table was 62.3% of the model and the recurrent core 1.3%. Tying the answer to the token embeddings
# through a small H->D bottleneck (Wp, 32,768 params) removes the H x V table entirely. Both finite-difference gates pass
# (untied 2.576e-10, tied 2.142e-10).
#
# THIS IS A PARAMETER-EFFICIENCY TEST, NOT A MATCHED-PARAMETER TEST, and the difference is stated rather than hidden: if the tied
# model matches the untied one while carrying 64% fewer parameters, the table was waste. If it loses badly, the table was doing
# real work that the embeddings cannot replace.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 tied reaches at least 90% of the untied held-out accuracy - i.e. the table is mostly redundant
#   P2 tied's frequent-token band is close to untied's (the table was not buying rare-token ability; measured earlier: tail 0.00%)
#   P3 the tied model is trained faster per step, since the 3.07M-parameter readout matmul is gone
# FALSIFIER: tied below 80% of untied accuracy -> the separate table is earning its 62% share and tying is the wrong repair.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
STEPS=${STEPS:-600}
for spec in "0:untied" "1:tied"; do
  tie="${spec%%:*}"; name="${spec##*:}"
  echo "=== $name (tie=$tie) $(date '+%F %T') steps=$STEPS ==="
  env -u PYTHONPATH -u PYTHONHOME TIE="$tie" K=0 STEPS="$STEPS" BATCH=16 SEED=0 CK_PREFIX="$name" \
    LOG="lens/runs/TIE-${name}.txt" EVAL_CHUNKS=104 nice -n 19 ionice -c3 taskset -c 6,7 \
    .venv-gpu/bin/python3 -u lens/scripts/train_tokmem_chat.py 2>&1 | grep -E 'RUN start|step (300|600)/600|HELD-OUT' | tail -5
done
echo "--- side by side ---"
for n in untied tied; do printf '%-8s ' "$n"; grep -E 'HELD-OUT' "lens/runs/TIE-${n}.txt" | tail -1; done
echo "TIE-ARMS COMPLETE"
