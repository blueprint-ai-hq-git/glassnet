#!/usr/bin/env bash
# ACTIVATION-COLLAPSE TEST: does stronger concept supervision spread the concept activations (and widen vocabulary)?
# Predictions written BEFORE this ran: lens/runs/ACTIVATION-COLLAPSE-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/ACTIVATION-COLLAPSE.txt
: > "$OUT"
export CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest"
export TC_CONCEPTS=chat_concepts_wide60
SPLIT="$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy"
# GAME POLICY, corrected 2026-11-15 09:55 to match the standing rule Yahya set on 2026-10-02: "the GPU is free for GlassNet,
# Roblox runs on CPU (~2 cores reserved)". So Roblox/Sober present is NOT a reason to skip a GPU arm - that is the arrangement this
# arm is built for (GPU + taskset -c 2,3 + nice 19 + ionice c3, i.e. two cores at low priority). cs2 does use the GPU, so it still
# blocks. The earlier blanket skip was my own invention, stricter than his rule, and it stopped this arm at 09:54.
if pgrep -x cs2 >/dev/null; then
  echo "SKIP: cs2 is running (it uses the GPU)" | tee -a "$OUT"; exit 0
fi
if pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null; then
  echo "NOTE: Roblox is running - proceeding on GPU per the 2026-10-02 standing rule, 2 cores at nice 19" | tee -a "$OUT"
fi
echo "=== baseline (already measured): wide60 lam 0.3" | tee -a "$OUT"
taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/measure_activation_spread.py nodirect1024wide60_s0 2>&1 | tee -a "$OUT"
for LAM in 0.6 1.0; do
  TAG="wide60_lam${LAM}_s0"
  echo "=== arm $TAG start $(date '+%H:%M')" | tee -a "$OUT"
  taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py \
    --d 1024 --window 32 --epochs 18 --batch 512 --lr 0.4 --lr-decay 0.5 --lam-concept "$LAM" --lam-act 0.0 \
    --seed 0 --device gpu --assistant-only --train-turn-end --max-windows 600000 --drop-unk --no-epoch-ckpts \
    --split-file "$SPLIT" --out "nodirect1024_$TAG" > "logs/exposure/nodirect1024_$TAG.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "ARM FAILED $TAG rc=$rc" | tee -a "$OUT"; tail -6 "logs/exposure/nodirect1024_$TAG.log" | tee -a "$OUT"; exit 1
  fi
  grep -E "concepts: [0-9]+ kept|final VAL" "logs/exposure/nodirect1024_$TAG.log" | tail -2 | tee -a "$OUT"
done
echo "=== activation spread + breadth for every arm" | tee -a "$OUT"
taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/measure_activation_spread.py \
  nodirect1024wide60_s0 nodirect1024_wide60_lam0.6_s0 nodirect1024_wide60_lam1.0_s0 2>&1 | tee -a "$OUT"
echo "ACTIVATION-COLLAPSE COMPLETE" | tee -a "$OUT"
