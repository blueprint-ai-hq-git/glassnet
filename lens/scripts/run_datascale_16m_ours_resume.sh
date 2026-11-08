#!/bin/bash
# Finish the 16M ours arm after an EXTERNAL STOP killed it mid-epoch-3, and survive another one.
#
# WHAT HAPPENED: at 11:25:45 something issued `systemctl --user stop glassnet-chain-16m-ours` (journal shows an explicit
# "Stopping ..." request, not OOM, not a crash). The trainer took SIGTERM and the runner correctly wrote
# "NOGATE-16M-OURS INCOMPLETE ... rc=143 - a killed arm is not a result". ep1 (10:28) and ep2 (11:02) AND their rng
# sidecars survived, so 2.5 h of work is not lost - only epoch 3 has to run.
#
# WHY A RETRY LOOP: this is the second external kill today. A kill is not a result, but it should not be a dead end
# either: each attempt resumes from the newest epoch checkpoint and appends to the SAME log, so the arm finishes unless
# it is killed repeatedly. Every attempt records what it resumed from.
set -u
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG="lens/runs/DATASCALE-16M-OURS.txt"
CLAIM="lens/runs/GPU-CLAIM"
SAVED="lens/runs/chat"
TAG="datascale_16m_ours_s0"
MAX_ATTEMPTS=3
say() { printf '%s %s\n' "$(date '+%F %T')" "$*" >> "$LOG"; }

exec 9>"lens/runs/.lock_$(basename "$0" .sh)"
if ! flock -n 9; then
  echo "$(date '+%F %T') REFUSED: another copy holds the lock" >> "$LOG"
  exit 0
fi
source lens/scripts/lib_trainer_alive.sh

if [ -e "$SAVED/${TAG}_ep3.npz" ]; then
  say "===== SKIP: ${TAG}_ep3.npz already exists; the arm is finished"
  exit 0
fi
if trainer_alive; then
  say "===== BLOCKED: a real train_chat.py run is alive"
  trainer_alive_print | cut -c1-140 >> "$LOG"
  exit 3
fi
free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1); free_mb=${free_mb:-0}
if [ "$free_mb" -lt 3000 ]; then
  say "===== BLOCKED: only ${free_mb} MiB VRAM free"
  exit 3
fi
if [ -e "$CLAIM" ]; then
  oldpid=$(awk '/^pid:/{print $2}' "$CLAIM" 2>/dev/null)
  if [ -n "${oldpid:-}" ] && [ -d "/proc/$oldpid" ]; then
    say "===== BLOCKED: GPU-CLAIM held by $(head -1 "$CLAIM") (pid $oldpid alive)"
    exit 3
  fi
  say "  STALE GPU-CLAIM taken over: $(head -1 "$CLAIM") pid ${oldpid:-unknown} is not running"
fi
printf 'owner: run_datascale_16m_ours_resume\npid: %s\nsince: %s\n' "$$" "$(date '+%F %T')" > "$CLAIM"
cleanup() { [ -e "$CLAIM" ] && grep -q "^owner: run_datascale_16m_ours_resume" "$CLAIM" 2>/dev/null && rm -f "$CLAIM"; }
trap cleanup EXIT INT TERM

say "===== NOGATE-16M-OURS RESUME start (externally stopped at 11:25:45) vram_free=${free_mb}MiB"

for attempt in $(seq 1 $MAX_ATTEMPTS); do
  # newest finished epoch, from checkpoints on disk (not from the log)
  last=0
  for e in 1 2 3; do [ -e "$SAVED/${TAG}_ep${e}.npz" ] && last=$e; done
  if [ "$last" -ge 3 ]; then say "  attempt $attempt: ep3 exists, nothing left to run"; break; fi
  if [ "$last" -eq 0 ]; then
    say "  attempt $attempt: no checkpoint on disk -> running from scratch"
    RESUME_ARGS=()
  else
    say "  attempt $attempt: resuming from ${TAG}_ep${last}.npz -> epochs $((last+1))..3  $(date '+%H:%M:%S')"
    RESUME_ARGS=(--resume "$SAVED/${TAG}_ep${last}.npz" --resume-ep "$last")
  fi
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 0,1 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 256 --window 32 --epochs 3 --batch 256 \
    --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
    --train-turn-end --max-windows 16000000 --gate-tol 0.05 \
    --out "$TAG" --method ours --opt-lr 1.0 --no-gates "${RESUME_ARGS[@]}" >> "$LOG" 2>&1
  rc=$?
  say "  attempt $attempt exit=$rc"
  [ "$rc" -eq 0 ] && [ -e "$SAVED/${TAG}_ep3.npz" ] && break
  say "  attempt $attempt did not finish; a kill resumes again from the newest checkpoint"
done

ag=$(grep -c "agreement step" "$LOG" 2>/dev/null || true); ag=${ag:-0}
gs=$(grep -c "    gate step" "$LOG" 2>/dev/null || true); gs=${gs:-0}
say "  MECHANICAL: agreement-step lines=$ag  gate-step lines=$gs  (both must be 0)"
if [ -e "$SAVED/${TAG}_ep3.npz" ]; then
  grep -E "^  ep 3/3|^  final VAL" "$LOG" | tail -2 >> "$LOG"
  say "===== NOGATE-16M-OURS DONE (after resume) $(date '+%F %H:%M')"
else
  say "===== NOGATE-16M-OURS INCOMPLETE after $MAX_ATTEMPTS attempts $(date '+%F %H:%M') - not a result"
fi
exit 0
