#!/bin/bash
# Next experiment: can the readable path be label-honest when it is also the ONLY path?
#
# Measured facts this acts on (all matched split, 2026-11-10):
#   * readable-only model (no copy path): 15.41 / 18.70 / 20.30% assistant accuracy, i.e. readability costs 5.22 pp
#     against the 25.52% copy-path baseline - far cheaper than the 18.50-19.17 pp retrofit price
#     (docs/READABLE-ARM-VERDICT.md).
#   * BUT only 28 of 36 concepts passed the label-honesty gate in that arm, against 35 of 36 in the copy-path model.
#     The concepts that DECIDE the answer are less label-honest than the ones that only watched. That is the exact
#     opposite of what this project promises, and it is the top readability problem on the board.
#
# ONE change against the readable-only arm: --lam-concept 0.3 -> 1.0, so the concept supervision is 3.3x stronger
# while nothing else moves (still no --direct, same d512, window 32, 3 epochs, batch 1024, matched split, seed 0).
#
# PREDICTION, recorded before the run:
#   P1 concept label honesty rises from 28/36 to at least 33/36.
#   P2 assistant accuracy lands within 1.5 pp of 20.30% (i.e. 18.8-21.8%), because the concept loss is auxiliary and
#      the answer layer is still free to use all 36 values.
#   FALSIFIERS: if coverage stays at 28-30/36, a stronger auxiliary loss is not the lever and the concept formulas
#      themselves (their token lists against this corpus) are the problem. If accuracy drops below 17%, the readable
#      path is being squeezed and the loss weight costs more than it buys.
#
# This script WAITS for the GPU to be free instead of racing the arm that is already training. Nothing is killed.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2

echo "=== $(date '+%F %T') waiting for the GPU to be free (nothing is killed) ==="
for i in $(seq 1 240); do
  if ! pgrep -f "train_chat.py" > /dev/null 2>&1; then
    echo "=== $(date '+%F %T') GPU free, starting readable_conc_d512_s0 ==="
    break
  fi
  sleep 30
done
if pgrep -f "train_chat.py" > /dev/null 2>&1; then
  echo "=== $(date '+%F %T') ABORT: a trainer is still running after 2 h of waiting; not racing it ==="
  exit 3
fi

CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 1.0 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --max-windows 2000000 --mtp 1 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out readable_conc_d512_s0 >> lens/runs/READABLE-CONC-D512.txt 2>&1
echo "=== $(date '+%F %T') readable_conc_d512_s0 finished rc=$? ==="
