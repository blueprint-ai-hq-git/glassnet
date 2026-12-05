#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# DOES THE ACTIVATION DIAL SATURATE, OR DOES MORE PRESSURE FINISH THE JOB?
#
# MEASURED (lens/runs/CONCEPT-ACT.txt, readable d512, seed 0, 800 matched validation windows):
#   lam-act 0.0  -> 30/36 pass, mean AUROC 0.6886, mean fire 47.4%
#   lam-act 0.3  -> 32/36 pass, mean AUROC 0.7038, mean fire 36.2%   failing: mentions_a_name, mentions_a_quantity, mentions_body, mentions_sport
#   lam-act 1.0  -> 34/36 pass, mean AUROC 0.7370, mean fire 20.1%   failing: mentions_body, mentions_sport
# Predictions scored: P1 (fire < 25%) HELD, P3 (>= 33/36) HELD, P2 (mean AUROC > 0.80) FAILED at 0.7370. The falsifier ("below 0.72") did not fire, barely.
#
# So the dial works but has not finished the job, and the two remaining failures are the rarest concepts in the set (mentions_body 1.32%, mentions_sport 1.43%).
# Note mentions_a_name (0.82%, the rarest of all) now PASSES, so rarity alone is not decisive.
#
# THIS ARM: lam-act 1.5 and 2.0, same recipe, to see whether the trend continues (0.6886 -> 0.7038 -> 0.7370) or saturates, and whether the failing set stays at those two.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 mean AUROC keeps climbing: at least 0.76 at lam-act 2.0
#   P2 no NEW failures appear as the penalty grows - the failing set stays inside {mentions_body, mentions_sport}
#   P3 pass count reaches at least 35/36
# FALSIFIER: mean AUROC at 2.0 is NOT higher than 0.7370. Then the dial has saturated, and the two rare concepts need a different mechanism (per-concept positive weighting
# in the concept loss, which the vision model already has) rather than more uniform pressure.
#
# Queued behind glassnet-shiftaug so the machine is never oversubscribed.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
while systemctl --user is-active --quiet glassnet-shiftaug; do sleep 30; done
OUT=lens/runs/CONCEPT-ACT2.txt
: > "$OUT"
for LA in 1.5 2.0; do
  TAG=$(echo "$LA" | tr -d '.')
  echo "=== readable d512, lam-act $LA, seed 0 ===" | tee -a "$OUT"
  export OPENBLAS_NUM_THREADS=4
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 8,9,10,11 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 \
    --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act "$LA" --seed 0 --device gpu --assistant-only \
    --train-turn-end --max-windows 2000000 \
    --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
    --out act${TAG}b_d512_s0 >> lens/runs/CONCEPT-ACT2-LA${TAG}.log 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "ARM FAILED lam_act=$LA rc=$rc" | tee -a "$OUT"; continue; fi
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/concept_label_audit.py \
    "lens/runs/chat/act${TAG}b_d512_s0_best.npz" "lens/runs/chat/matched_d512_s0_best.npz" 2>&1 \
    | grep -E "readable-only|mean AUROC|mean fire rate|failing in readable only" | tee -a "$OUT"
done
echo "CONCEPT-ACT2 COMPLETE" | tee -a "$OUT"
