#!/bin/bash
# 16M, OUR STEP RULE at opt-lr 0.5, SIX epochs, with resume+retry - the matched-epoch head-to-head against SGD's 6-epoch 28.61.
#
# WHY: the first attempt (21:25:15 -> 21:34:11) was stopped after 8 min 56 s of wall clock, before epoch 1 finished, so it
# left no checkpoint and the whole night's slot went empty. The journal shows an explicit "Stopping
# glassnet-chain-16m-sgd-ep6.service" - the same signature as the 11:25:45 and 13:22:59 kills, i.e. something outside this
# project calling stop_all.sh, not a crash and not OOM.
#
# WHAT THIS DOES DIFFERENTLY: up to 3 attempts, each resuming from the newest epoch checkpoint on disk, appending to the same
# log, so a kill mid-run costs only the current epoch. A unit stop still kills the retry loop with the cgroup - that is why
# lens/scripts/resume_watch.sh exists (not enabled; needs Yahya's word).
set -u
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG="lens/runs/DATASCALE-16M-OURS05-EP6.txt"
CLAIM="lens/runs/GPU-CLAIM"
SAVED="lens/runs/chat"
TAG="datascale_16m_ours05_ep6_s0"
EPOCHS=6
MAX_ATTEMPTS=3
OWNER="run_datascale_16m_ours05_ep6"
say() { printf '%s %s\n' "$(date '+%F %T')" "$*" >> "$LOG"; }

exec 9>"lens/runs/.lock_$(basename "$0" .sh)"
if ! flock -n 9; then
  echo "$(date '+%F %T') REFUSED: another copy holds the lock" >> "$LOG"
  exit 0
fi
source lens/scripts/lib_trainer_alive.sh

if [ -e "$SAVED/${TAG}_ep${EPOCHS}.npz" ]; then
  say "===== SKIP: ${TAG}_ep${EPOCHS}.npz already exists; the arm is finished"
  exit 0
fi
# WAIT FOR THE MACHINE instead of refusing: another owner's arm is often mid-run, and exiting would leave this wake's slot
# empty (which is exactly how last night was lost). Bounded wait, logged, no GPU held while waiting.
WAIT_S=${WAIT_S:-2700}
waited=0
while trainer_alive; do
  if [ "$waited" -eq 0 ]; then
    say "===== WAITING: a real train_chat.py is alive; will start when it ends (max ${WAIT_S}s)"
    trainer_alive_print | cut -c1-120 >> "$LOG"
  fi
  if [ "$waited" -ge "$WAIT_S" ]; then
    say "===== BLOCKED: still another trainer after ${waited}s of waiting"
    exit 3
  fi
  sleep 60
  waited=$((waited+60))
done
[ "$waited" -gt 0 ] && say "  GPU free after ${waited}s of waiting - starting"
free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1); free_mb=${free_mb:-0}
if [ "$free_mb" -lt 3000 ]; then
  say "===== BLOCKED: only ${free_mb} MiB VRAM free after waiting"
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
printf 'owner: %s\npid: %s\nsince: %s\n' "$OWNER" "$$" "$(date '+%F %T')" > "$CLAIM"
cleanup() { [ -e "$CLAIM" ] && grep -q "^owner: $OWNER" "$CLAIM" 2>/dev/null && rm -f "$CLAIM"; }
trap cleanup EXIT INT TERM

say "===== DATASCALE-16M-OURS05-EP6 start (our rule, opt-lr 0.5, six epochs) vram_free=${free_mb}MiB"

for attempt in $(seq 1 $MAX_ATTEMPTS); do
  last=0
  for e in $(seq 1 $EPOCHS); do [ -e "$SAVED/${TAG}_ep${e}.npz" ] && last=$e; done
  if [ "$last" -ge "$EPOCHS" ]; then say "  attempt $attempt: ep${EPOCHS} exists, nothing left to run"; break; fi
  if [ "$last" -eq 0 ]; then
    say "  attempt $attempt: no checkpoint on disk -> running from scratch  $(date '+%H:%M:%S')"
    RESUME_ARGS=()
  else
    say "  attempt $attempt: resuming from ${TAG}_ep${last}.npz -> epochs $((last+1))..${EPOCHS}  $(date '+%H:%M:%S')"
    RESUME_ARGS=(--resume "$SAVED/${TAG}_ep${last}.npz" --resume-ep "$last")
  fi
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 0,1 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 256 --window 32 --epochs "$EPOCHS" --batch 256 \
    --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
    --train-turn-end --max-windows 16000000 --gate-tol 0.05 \
    --out "$TAG" --method ours --opt-lr 0.5 --no-gates "${RESUME_ARGS[@]}" >> "$LOG" 2>&1
  rc=$?
  say "  attempt $attempt exit=$rc"
  [ "$rc" -eq 0 ] && [ -e "$SAVED/${TAG}_ep${EPOCHS}.npz" ] && break
  say "  attempt $attempt did not finish; a kill resumes again from the newest checkpoint"
done

ag=$(grep -c "agreement step" "$LOG" 2>/dev/null || true); ag=${ag:-0}
gs=$(grep -c "    gate step" "$LOG" 2>/dev/null || true); gs=${gs:-0}
say "  MECHANICAL: agreement-step lines=$ag  gate-step lines=$gs  (both must be 0)"
if [ -e "$SAVED/${TAG}_ep${EPOCHS}.npz" ]; then
  grep -E "^  ep ${EPOCHS}/${EPOCHS}|^  final VAL" "$LOG" | tail -2 >> "$LOG"
  say "===== DATASCALE-16M-OURS05-EP6 DONE (after resume) $(date '+%F %H:%M')"
else
  say "===== DATASCALE-16M-OURS05-EP6 INCOMPLETE after $MAX_ATTEMPTS attempts $(date '+%F %H:%M') - a killed arm is not a result"
fi
exit 0
