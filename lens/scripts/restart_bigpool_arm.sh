#!/bin/bash
# restart_bigpool_arm.sh - 2026-12-27. Restart the running BIG-pool SFT arm so it
# picks up the AdamW-moments fix (commit 756f060) WITHOUT ending the arm early.
#
# WHY THIS IS NEEDED AND NOT `kill`: run_bigpool.sh -> big_pool_chain.sh run train_pool.py
# followed by the eval/probe tail, and gs_run.sh writes lens/runs/BIGPOOL-DONE when the
# chain exits. Killing only the python would let the chain fall through to eval and close
# the arm early. So this kills the WHOLE old chain (gs_run.sh wrapper, run_bigpool.sh,
# big_pool_chain.sh, train_pool.py) and relaunches the same chain through gs_run.sh; the
# fresh train_pool.py auto-resumes from lens/runs/roll-BIG-100M/latest.pt.
#
# COST OF A RESTART (measured, see AUTOPILOT-LOG 2026-12-27): latest.pt written by the OLD
# code has NO AdamW moments, so this restart starts m,v at zero again and repeats the
# val-CE re-warmup (11249 3.2961 -> 12499 3.4520 last time, ~3000-5000 steps to come back).
# After the first new checkpoint (step+250, len.pt carries bf16 moments) that cost is gone
# for any later reboot.
#
# usage: bash lens/scripts/restart_bigpool_arm.sh          # dry run: checks only, changes nothing
#        bash lens/scripts/restart_bigpool_arm.sh go       # do it
set -uo pipefail
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 1
MODE="${1:-dry}"
CKPT="$ROOT/lens/runs/roll-BIG-100M/latest.pt"
STAMP=$(date +%Y%m%d-%H%M)
LOG="$ROOT/lens/runs/restart_bigpool_${STAMP}.log"

{
echo "== restart_bigpool_arm $STAMP ($MODE)"

# 1. find the live trainer + its wrapper chain, by FULL cmdline match only
#    (pkill -f on a bare pattern would match the hermes wake prompt, which contains
#     the string 'lens/scripts/run_bigpool.sh')
TRAINERS=()
for p in $(pgrep -f 'train_pool\.py' 2>/dev/null); do
  c=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null)
  case "$c" in "/home/yahya/hermes-env/bin/python -u train_pool.py"*) TRAINERS+=("$p");; esac
done
echo "trainer pids: ${TRAINERS[*]:-none}"
if [ "${#TRAINERS[@]}" -eq 0 ]; then echo "NO TRAINER RUNNING - nothing to restart"; exit 2; fi

WRAPPERS=()
for p in $(pgrep -f 'run_bigpool|big_pool_chain|gs_run\.sh' 2>/dev/null); do
  c=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null)
  case "$c" in
    "bash lens/scripts/run_bigpool.sh"*) WRAPPERS+=("$p");;
    "bash big_pool_chain.sh"*) WRAPPERS+=("$p");;
    "/bin/bash /home/yahya/.local/bin/gs_run.sh lens/scripts/run_bigpool.sh"*) WRAPPERS+=("$p");;
  esac
done
echo "wrapper pids: ${WRAPPERS[*]:-none}"

# 2. checkpoint must exist and be fresh (< 2h) so a kill loses at most 250 steps (~2 min)
if [ ! -f "$CKPT" ]; then echo "MISSING $CKPT - refusing"; exit 3; fi
AGE=$(( $(date +%s) - $(stat -c %Y "$CKPT") ))
echo "latest.pt: $(stat -c %s "$CKPT") bytes, age ${AGE}s"
if [ "$AGE" -gt 7200 ]; then echo "latest.pt older than 2h - refusing"; exit 4; fi

if [ "$MODE" != "go" ]; then
  echo "DRY RUN - would: snapshot log, TERM wrappers + trainer, relaunch chain via gs_run.sh"
  exit 0
fi

# 3. preserve the running log (big_pool_chain.sh truncates big_pool_sft.log with '>')
cp -p "$ROOT/lens/runs/big_pool_sft.log" "$ROOT/lens/runs/big_pool_sft_pre-restart_${STAMP}.log"
echo "snapshot lens/runs/big_pool_sft_pre-restart_${STAMP}.log"

# 4. kill wrappers first (so the chain cannot fall through to eval and write BIGPOOL-DONE),
#    then the trainer
for p in "${WRAPPERS[@]}"; do kill -TERM "$p" 2>/dev/null && echo "TERM wrapper $p"; done
sleep 1
for p in "${WRAPPERS[@]}"; do kill -KILL "$p" 2>/dev/null && true; done
for p in "${TRAINERS[@]}"; do kill -TERM "$p" 2>/dev/null && echo "TERM trainer $p"; done
for i in 1 2 3 4 5 6 7 8 9 10; do
  left=0; for p in "${TRAINERS[@]}"; do kill -0 "$p" 2>/dev/null && left=$((left+1)); done
  [ "$left" -eq 0 ] && break; sleep 1
done
left=0; for p in "${TRAINERS[@]}"; do kill -0 "$p" 2>/dev/null && left=$((left+1)); done
if [ "$left" -gt 0 ]; then echo "trainer did not exit - refusing to launch a second copy"; exit 5; fi
echo "old chain stopped"

# 5. relaunch the same chain through gs_run.sh (same script, new label; marker unchanged)
setsid nohup nice -n 19 ionice -c 3 /home/yahya/.local/bin/gs_run.sh \
  lens/scripts/run_bigpool.sh bigpool_r2 lens/runs/BIGPOOL-DONE \
  > "$ROOT/lens/runs/restart_bigpool_launch.out" 2>&1 < /dev/null &
echo "relaunched pid $!"
echo "new log: lens/runs/big_pool_sft.log (resumes from latest.pt); launcher out: lens/runs/restart_bigpool_launch.out"
} 2>&1 | tee "$LOG"
