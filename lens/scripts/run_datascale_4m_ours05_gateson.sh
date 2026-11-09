#!/bin/bash
# 4M windows, GATES ON, OUR step rule at --opt-lr 0.5 - what the wall costs at a rung with a settled baseline.
#
# WHY A NEW SCRIPT, TAG AND LOG. `run_datascale_16m_nogate.sh` was rewritten at 2026-11-08 08:46:33 (commit 064b9b9,
# authored by the other agent loop on this machine) from this ladder's 72-line ours/relgrad arm into a 7-line
# "standard" command - same --out tag datascale_16m_nogate, same log DATASCALE-16M-NOGATE.txt - and launched. That run
# GATES ON: this runner deliberately does NOT pass --no-gates, so --method ours enables both gates. The first thing to check when
# it lands is that they actually fired (non-zero gate-refusal lines) - an arm whose gates never fire proves nothing. Old note kept:
# it CANNOT be graded against Y1-Y5. Rather than revert their script (a revert war helps nobody) this arm gets its own
# identity: tag datascale_16m_ours_s0, log DATASCALE-16M-OURS.txt. Nothing of theirs is touched.
#
# Predictions, written before any 16M run: docs/history/DATASCALE-4M-GATESON-PREDICTIONS.md
#   Y1 VAL > 24.51 strict   Y2 lands 24.7-25.4   Y3 ppl < 87.55   Y4 0 gate lines   Y5 concepts >= 36
set -u
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
LOG="lens/runs/DATASCALE-4M-GATESON.txt"
CLAIM="lens/runs/GPU-CLAIM"
SAVED="lens/runs/chat"
TAG="datascale_4m_ours05_gateson_s0"

exec 9>"lens/runs/.lock_$(basename "$0" .sh)"
if ! flock -n 9; then
  echo "$(date '+%F %T') REFUSED: another copy holds the lock; nothing done" >> "$LOG"
  exit 0
fi
source lens/scripts/lib_trainer_alive.sh
say() { printf '%s %s\n' "$(date '+%F %T')" "$*" >> "$LOG"; }

if [ -e "$SAVED/${TAG}_ep3.npz" ] && grep -q "saved to .*${TAG}_\*" "$LOG" 2>/dev/null; then
  say "===== SKIP: $TAG already has an epoch-3 checkpoint and a save line"
  exit 0
fi
if trainer_alive; then
  say "===== BLOCKED: a real train_chat.py run is alive (one trainer at a time on this 6 GB card)"
  trainer_alive_print | cut -c1-140 >> "$LOG"
  exit 3
fi
free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
free_mb=${free_mb:-0}
if [ "$free_mb" -lt 3000 ]; then
  say "===== BLOCKED: only ${free_mb} MiB VRAM free (guard; nothing killed for it)"
  exit 3
fi
if [ -e "$CLAIM" ]; then
  oldpid=$(awk '/^pid:/{print $2}' "$CLAIM" 2>/dev/null)
  if [ -n "${oldpid:-}" ] && [ -d "/proc/$oldpid" ]; then
    say "===== BLOCKED: GPU-CLAIM held by $(head -1 "$CLAIM") (pid ${oldpid} is alive)"
    exit 3
  fi
  say "  STALE GPU-CLAIM taken over: $(head -1 "$CLAIM") pid ${oldpid:-unknown} is not running"
fi
printf 'owner: run_datascale_4m_ours05_gateson\npid: %s\nsince: %s\n' "$$" "$(date '+%F %T')" > "$CLAIM"
cleanup() { [ -e "$CLAIM" ] && grep -q "^owner: run_datascale_4m_ours05_gateson" "$CLAIM" 2>/dev/null && rm -f "$CLAIM"; }
trap cleanup EXIT INT TERM

say "===== DATASCALE-4M-GATESON start (predictions: docs/history/DATASCALE-4M-GATESON-PREDICTIONS.md) vram_free=${free_mb}MiB"
say "----- ours seed 0 : --method ours --opt-lr 0.5 GATES ON (no --no-gates) --max-windows 4000000 (gates-off 3-seed mean 26.00)  $(date '+%H:%M:%S')"

# RETRY LOOP (added 13:35 after the SECOND external kill in two hours): `stop_all.sh` in this repo does
# `pkill -TERM -f "[t]rain_chat"`, which kills ANY trainer, and something outside this loop is invoking it. A kill is not
# a result; it should not be a dead end either. Each attempt resumes from the newest epoch checkpoint on disk, so three
# attempts cost at most one epoch of work instead of the whole arm.
for attempt in $(seq 1 3); do
  last=0
  for e in 1 2 3; do [ -e "$SAVED/${TAG}_ep${e}.npz" ] && last=$e; done
  if [ "$last" -ge 3 ]; then say "  attempt $attempt: ep3 already on disk"; break; fi
  if [ "$last" -eq 0 ]; then
    say "  attempt $attempt: from scratch  $(date '+%H:%M:%S')"
    RESUME_ARGS=()
  else
    say "  attempt $attempt: resuming from ${TAG}_ep${last}.npz -> epochs $((last+1))..3  $(date '+%H:%M:%S')"
    RESUME_ARGS=(--resume "$SAVED/${TAG}_ep${last}.npz" --resume-ep "$last")
  fi
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 0,1 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 256 --window 32 --epochs 3 --batch 256 \
    --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
    --train-turn-end --max-windows 4000000 --gate-tol 0.05 \
    --out "$TAG" --method ours --opt-lr 0.5  "${RESUME_ARGS[@]}" >> "$LOG" 2>&1
  rc=$?
  say "  attempt $attempt exit=$rc"
  [ "$rc" -eq 0 ] && [ -e "$SAVED/${TAG}_ep3.npz" ] && break
done

ag=$(grep -c "agreement step" "$LOG" 2>/dev/null || true); ag=${ag:-0}
gs=$(grep -c "    gate step" "$LOG" 2>/dev/null || true); gs=${gs:-0}
say "  MECHANICAL: agreement-step lines=$ag  gate-step lines=$gs  (both must be 0)"
grep -m1 "METHOD:" "$LOG" | cut -c1-130 >> "$LOG"
grep -m1 "tokens per parameter" "$LOG" | cut -c1-110 >> "$LOG"

if [ "$rc" -eq 0 ] && [ -e "$SAVED/${TAG}_ep3.npz" ]; then
  grep -E "^  ep 3/3|^  final VAL" "$LOG" | tail -2 >> "$LOG"
  say "===== DATASCALE-4M-GATESON DONE $(date '+%F %H:%M')"
else
  say "===== DATASCALE-4M-GATESON INCOMPLETE $(date '+%F %H:%M') rc=$rc - a killed arm is not a result"
fi
exit 0
