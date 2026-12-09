#!/usr/bin/env bash
# Independent re-derivation of the density-matched control's held-out accuracy,
# from its own weights (not from the trainer log). Same tool that re-derived
# denscon20 ep21 (17.06% vs trainer 16.84%).
set -u
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
LOG=lens/runs/chat/EVAL-MATCH-BEST.txt
export CHAT_DATA_DIR="$PWD/data/chat/prepared_bpe"
{
  echo "=== $(date -Iseconds) eval_position on densconmatch_s0_best.npz (CHAT_DATA_DIR=prepared_bpe) ==="
  nice -19 ionice -c3 .venv-gpu/bin/python3 tools/eval_position.py \
      --ckpt lens/runs/chat/densconmatch_s0_best.npz --windows 6000 2>&1
  echo "=== exit=$? $(date -Iseconds) ==="
} >> "$LOG" 2>&1
