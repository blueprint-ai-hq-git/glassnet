#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# PULL THE CONCEPT ACTIVATIONS DOWN TO THEIR OWN SUPPORTS. The audit says this is the defect.
#
# MEASURED this wake (tools/concept_label_audit.py, 800 matched validation windows):
#   readable d512   30/36 concepts pass, mean AUROC 0.6886, mean FIRE RATE 47.4%
#   copy-path d512  36/36 concepts pass, mean AUROC 0.8695, mean FIRE RATE 28.3%
#   failing in the readable model only: is_a_list, mentions_a_name, mentions_a_quantity, mentions_body, mentions_family, mentions_sport
# and the concept definitions themselves have supports of 0.6%-14% (mentions_weather 0.0058, mentions_a_name 0.0082, mentions_family 0.0133 ...). So the readable
# units fire 5-20x more often than the thing they are named after. A unit that fires on nearly half of all windows cannot be a sharp detector of a 1% property,
# which is why its AUROC sits near 0.6-0.7 even while the name is in its own supervision.
#
# THE DIAL: --lam-act penalises mean concept activation and has been 0.0 in EVERY run so far. Two arms raise it, everything else copied verbatim from the readable d512
# recipe (run_gpu_d512.sh minus --direct, same window, epochs, batch, lr, split).
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 mean fire rate falls from 47.4% to below 25% at lam_act 1.0
#   P2 mean AUROC rises from 0.6886 to above 0.80
#   P3 concepts passing rises from 30/36 to at least 33/36
# FALSIFIER: mean AUROC stays below 0.72 at lam_act 1.0. Then firing rate is not the cause, the failure is in what the formulas can be computed from over a flattened
# 32-token window, and the next lever is the concept DEFINITIONS rather than any penalty.
#
# Waits for the two 3000-step radius arms so the machine is never oversubscribed.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
while systemctl --user is-active --quiet glassnet-r100-3k || systemctl --user is-active --quiet glassnet-r090-3k; do sleep 30; done
OUT=lens/runs/CONCEPT-ACT.txt
: > "$OUT"
for LA in 0.3 1.0; do
  TAG=$(echo "$LA" | tr -d '.')
  echo "=== readable d512, lam-act $LA (was 0.0), seed 0 ===" | tee -a "$OUT"
  export OPENBLAS_NUM_THREADS=4
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 8,9,10,11 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 \
    --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act "$LA" --seed 0 --device gpu --assistant-only \
    --train-turn-end --max-windows 2000000 \
    --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
    --out act${TAG}_d512_s0 >> lens/runs/CONCEPT-ACT-LA${TAG}.log 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "ARM FAILED lam_act=$LA rc=$rc (log lens/runs/CONCEPT-ACT-LA${TAG}.log)" | tee -a "$OUT"; continue; fi
  echo "--- audit of lam-act $LA ---" | tee -a "$OUT"
  nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/concept_label_audit.py \
    "lens/runs/chat/act${TAG}_d512_s0_best.npz" "lens/runs/chat/matched_d512_s0_best.npz" 2>&1 \
    | grep -E "readable-only|copy-path model|mean AUROC|mean fire rate|failing in readable only" | tee -a "$OUT"
done
echo "CONCEPT-ACT COMPLETE" | tee -a "$OUT"
