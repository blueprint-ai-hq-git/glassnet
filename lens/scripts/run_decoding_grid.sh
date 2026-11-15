#!/usr/bin/env bash
# DECODING GRID: is the generation degeneration in the decoder or the model? Four decoding settings, both checkpoints.
# Predictions written BEFORE this ran: lens/runs/DECODING-FIX-PREDICTIONS.txt
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/DECODING-GRID.txt
: > "$OUT"
G="env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_compare.py"
READ=lens/runs/chat/nodirect1024_wide60_lam1.0_s0_best.npz
CTRL=lens/runs/chat/direct1024long_s0_best.npz
for CK in "$READ" "$CTRL"; do
  NAME=$(basename "$CK" _best.npz)
  echo "############ $NAME" | tee -a "$OUT"
  echo "--- A greedy, no controls" | tee -a "$OUT"
  $G --ckpt "$CK" --prompts 24 --gen 24 --mode greedy 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
  echo "--- B sample T=0.8, no controls" | tee -a "$OUT"
  $G --ckpt "$CK" --prompts 24 --gen 24 --mode sample 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
  echo "--- C sample + top-k 50 + rep 1.3" | tee -a "$OUT"
  $G --ckpt "$CK" --prompts 24 --gen 24 --mode sample --top-k 50 --rep-pen 1.3 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
  echo "--- D sample + top-k 50 + rep 1.3 + no-repeat-3 + end banned 8" | tee -a "$OUT"
  $G --ckpt "$CK" --prompts 24 --gen 24 --mode sample --top-k 50 --rep-pen 1.3 --no-repeat3 --ban-end-first 8 2>&1 | grep -vE '^cached:' | tee -a "$OUT"
done
echo "DECODING-GRID COMPLETE" | tee -a "$OUT"
