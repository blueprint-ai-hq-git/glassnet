#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# DOES dmix EARN ITS 8.4M PARAMETERS END-TO-END? (2026-11-13 14:30)
#
# MEASURED (docs/PARAM-BUDGET-AUDIT.md, mean-ablation on early_s0_ep1000): dmix is 8,388,608 parameters - 51.3% of the model - and
# contributes 0.00 points of language accuracy and 0.0 points of copy damage, with 0.0000 relative drift. An ablation says the
# TRAINED model does not need its variation. It does not prove that training is equally good without it, which is the question that
# decides where a 50M budget goes.
#
# THIS ARM: the shipped pretraining recipe (lens/scripts/run_matched_d512.sh) with ONE change - no --direct, so dmix is never built.
# Everything else identical: --d 512, window 32, 3 epochs, batch 1024, lr 0.4 decay 0.5, lam-concept 0.3, assistant-only, same
# matched split, same seeds. Parameter count should drop from 15,567,566 to about 7.3M.
#
# REFERENCE: matched_d512_s0 at epoch 3 = 25.52% (ppl 126.79, docs/MATCHED-SPLIT.md), same recipe WITH --direct.
#
# PREDICTION, WRITTEN BEFORE THE RUN: without --direct the epoch-3 validation accuracy is within 1.0 point of 25.52% (i.e. 24.5-26.5%)
# on at least 2 of 3 seeds, with roughly half the parameters.
# FALSIFIER: if it loses 3 points or more, dmix does earn its budget during training and the audit finding applies only to a trained
# model - which would make it an interesting result rather than a wrong one, and the 50M plan would keep the direct pathway.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
mkdir -p logs/nodirect
while pgrep -f "train_copy_task.py" > /dev/null; do sleep 15; done
for S in 0 1 2; do
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 \
    --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed $S --device gpu --assistant-only \
    --train-turn-end --max-windows 2000000 \
    --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
    --out nodirect_d512_s$S > logs/nodirect/nodirect_s$S.log 2>&1
  echo "nodirect s$S rc=$?"
done
echo "NODIRECT COMPLETE"
