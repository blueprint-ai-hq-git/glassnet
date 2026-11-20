#!/usr/bin/env bash
# POST-STEP FOR THE 3-SEED RUN: measure seed 2's endpoint own-word mass.
# WHY THIS EXISTS: run_next_target_seeds.sh greps the three endpoints but never measures mass, and editing a bash script while bash is still
# reading it can corrupt execution. So this is a separate, small, safe step to run AFTER the seed set finishes. Both halves of the published
# claim have to come from the same run - accuracy AND the fact that mass stayed at baseline.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/NEXT-TARGET-3SEED-MASS.txt
: > "$OUT"
CK=lens/runs/chat/nodirect1024_nexttarget_data4m_e12_s2_best.npz
if [ ! -f "$CK" ]; then echo "MISSING CHECKPOINT $CK - seed 2 did not finish, nothing to measure" | tee -a "$OUT"; echo "SEED2-MASS FAILED" | tee -a "$OUT"; exit 1; fi
echo "=== seed 2 endpoint mass (checkpoint $CK, $(stat -c%s "$CK") bytes) ===" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/input_vs_output.py \
  --ckpt "$CK" 2>&1 | grep -E 'rows read|M1:|M2:|highest' | tee -a "$OUT"
echo "=== all three seeds, mass ===" | tee -a "$OUT"
for S in 0 1 2; do
  echo -n "seed $S: " | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/input_vs_output.py \
    --ckpt "lens/runs/chat/nodirect1024_nexttarget_data4m_e12_s${S}_best.npz" 2>&1 | grep -E 'M1:' | sed 's/.*= //' | tee -a "$OUT"
done
echo "SEED2-MASS COMPLETE" | tee -a "$OUT"
