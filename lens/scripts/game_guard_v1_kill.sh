#!/bin/bash
# game_guard.sh v1 (SUPERSEDED 2026-12-02, kept for audit, never delete results).
# v1 KILLED the trainer on game detection, matched "train_chat.py" while the real trainer is
# train_chat_prefix3.py (so it could not actually stop anything), and hardcoded the machine path.
# v2 pauses with SIGSTOP and resumes with SIGCONT. See game_guard.sh.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
LOG="lens/runs/game_guard.log"
WATCH="$*"
game_running () {
  pgrep -i -f "sober|roblox|RobloxPlayerBeta|cs2|hl2_linux|counter-strike|wine.*roblox" > /dev/null 2>&1
}
echo "$(date '+%F %T') guard started, watching pids: $WATCH" >> "$LOG"
while true; do
  alive=0
  for p in $WATCH; do if kill -0 "$p" 2>/dev/null; then alive=1; fi; done
  if [ "$alive" -eq 0 ]; then echo "$(date '+%F %T') all watched jobs finished; guard exiting" >> "$LOG"; exit 0; fi
  if game_running; then
    echo "$(date '+%F %T') GAME DETECTED -- killing training to free the GPU" >> "$LOG"
    pkill -f "train_chat.py" 2>/dev/null
    pkill -f "train_chat_char.py" 2>/dev/null
    pkill -f "run_distill.py" 2>/dev/null
    pkill -f "run_blocker.py" 2>/dev/null
    pkill -f "run_optimise.sh" 2>/dev/null
    pkill -f "run_chat_" 2>/dev/null
    sleep 5
    nvidia-smi --query-gpu=memory.used --format=csv,noheader >> "$LOG" 2>/dev/null
    echo "$(date '+%F %T') training killed; GPU freed. Checkpoints are per-epoch and safe." >> "$LOG"
    exit 0
  fi
  sleep 15
done
