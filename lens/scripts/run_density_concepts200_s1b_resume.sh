#!/usr/bin/env bash
# CON200 arm S1b RESUME - written 2026-12-10 10:35 IST.
# Why: the first S1b launch (lens/scripts/run_density_concepts200_s1b.sh) was killed externally at
# epoch 18 with NO exit line in DENSITY-CONCEPTS200-S1B-LOG.txt (process 5067 gone, ep18 checkpoint
# on disk, 12 of 30 epochs never ran). Nothing about the recipe changes here - same params as the
# first launch, only --resume added.
# Pre-registration is unchanged: lens/runs/CON200-S1B-PREDICTION.txt (bands still judged at ep16 parity).
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export TC_CONCEPTS=chat_concepts_wide_all
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/DENSITY-CONCEPTS200-S1B-LOG.txt"
RESUME_CK="$ROOT/lens/runs/chat/denscon200_s1b_ep18.npz"
RESUME_EP=18
[ -f "$RESUME_CK" ] || { echo "REFUSING: resume checkpoint missing: $RESUME_CK" >&2; exit 4; }
# Game guard (added 2026-12-10): he plays Roblox/CS on this box; never take the CPU from him.
# Matches the real binaries only - a full-cmdline match also caught the wake agent, whose prompt text
# contains the game names, which would have made this arm stand down forever.
game_up() {
  pgrep -f 'bwrap --args [0-9]+ -- sober' > /dev/null 2>&1 && return 0
  pgrep -x RobloxPlayer > /dev/null 2>&1 && return 0
  pgrep -x cs2 > /dev/null 2>&1 && return 0
  pgrep -x cs2.bin > /dev/null 2>&1 && return 0
  return 1
}
if game_up; then
  echo "STANDING DOWN: game process present, no training started $(date '+%F %T')" >> "$LOG"
  exit 5
fi
{
  echo "=== CON200 S1b RESUME, start $(date '+%F %T') ==="
  echo "=== resuming from $(basename "$RESUME_CK") at epoch $RESUME_EP (first launch killed at ep18 with no exit line) ==="
  echo "=== recipe unchanged vs first launch; best so far 23.03 % ASST at ep18 (denscon200_s1b_best.npz) ==="
  echo "=== controls: S1 ep16 26.96 | C3 30.36 | S0 36.06 ==="
} >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py \
    --d 256 --window 64 --epochs 30 --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 \
    --max-windows 400000 --lam-concept 0.6 --density-topk-concepts 200 --freeze-mask \
    --out denscon200_s1b --resume "$RESUME_CK" --resume-ep "$RESUME_EP" >> "$LOG" 2>&1
rc=$?
echo "--- S1b train RESUME exit=$rc $(date '+%F %T') ---" >> "$LOG"
exit "$rc"
