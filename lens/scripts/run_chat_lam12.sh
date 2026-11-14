#!/usr/bin/env bash
# Single follow-up arm: lam-concept 1.2. Same invocation as run_chat_lamconcept_sweep.sh (which is itself a verbatim copy of the
# working dropunk arm with four declared changes). Predictions: lens/runs/CHAT-LAM12-PREDICTIONS.txt. Refuses to run during a game.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/CHAT-LAM12.txt
: > "$OUT"
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; then
  echo "SKIP: a game is running" | tee -a "$OUT"; exit 0
fi
TAG=lamconc_1p2
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 2 --batch 512 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 1.2 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 600000 --drop-unk --no-epoch-ckpts \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out "$TAG" > "logs/exposure/$TAG.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -5 "logs/exposure/$TAG.log" | tee -a "$OUT"; exit 1; fi
grep -E "final VAL|-> [0-9]+/[0-9]+ pass" "logs/exposure/$TAG.log" | tail -2 | tee -a "$OUT"
echo "CHAT-LAM12 COMPLETE" | tee -a "$OUT"
