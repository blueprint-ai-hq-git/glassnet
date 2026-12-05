#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# WHAT RUNS WHEN THE MACHINE COMES BACK. Written while the user was about to force-shutdown, so nothing depends on me being awake.
#
# STATE AT SHUTDOWN (2026-11-19 ~17:45): the age-key end-to-end arm (win6kage) reached step 5025 of 6000. Checkpoints ep4750 and ep5000 are on
# disk and are KEPT as evidence, but the arm did not reach its pre-registered endpoint.
#
# WHY THIS RESTARTS RATHER THAN RESUMES: lens/scripts/train_tokmem_chat.py has NO resume path. A test proved it - passing RESUME= was ignored and
# the trainer started training from step 0 - and there is no step/schedule restore either, so even loading weights would re-warm the learning rate
# from LR0 (the exact bug fixed in train_scan9.py via SCHED_START/SCHED_TOTAL). Resuming here would silently produce a different run presented as a
# continuation. That gap is recorded in RESUME-NEXT.md as the top thing to fix, and it breaks the standing requirement "one-switch stop/start that
# loses nothing".
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
sleep 60   # let the desktop settle after login before taking CPU

# WAIT FOR HIM TO STOP PLAYING. The machine froze once today while a game was running, and games must not lag. check_games() looks for Sober
# (Roblox), RobloxPlayer and cs2. The script waits until the machine has been clear for two consecutive checks, then starts. Bounded to 6 hours,
# after which it logs and exits rather than starting on top of a game.
clear_checks=0
waited=0
while [ "$clear_checks" -lt 2 ] && [ "$waited" -lt 21600 ]; do
  if pgrep -f 'sober|RobloxPlayer|cs2' >/dev/null 2>&1; then
    clear_checks=0
    if [ "$waited" -eq 0 ]; then echo "$(date '+%F %T') | a game is running (sober/RobloxPlayer/cs2) - waiting before starting" | tee -a lens/runs/AFTER-BOOT.txt; fi
  else
    clear_checks=$((clear_checks+1))
  fi
  sleep 120
  waited=$((waited+120))
done
if [ "$clear_checks" -lt 2 ]; then
  echo "$(date '+%F %T') | still a game after 6h - not starting" | tee -a lens/runs/AFTER-BOOT.txt
  exit 0
fi
echo "$(date '+%F %T') | machine clear of games - starting the arm" | tee -a lens/runs/AFTER-BOOT.txt
echo "=== after-boot relaunch $(date '+%F %T') ===" | tee -a lens/runs/AFTER-BOOT.txt
# IDEMPOTENCY GUARD (added 2026-11-20 09:20). This line used to re-run the whole age-key arm on EVERY boot. On the 08:53 boot it retrained
# win6kage2 from scratch and OVERWROTE lens/runs/chat/win6kage2_K8_ep6000.npz (mtime went to 09:13), destroying the exact bytes the published
# +0.14 / -0.06 measurement came from, and it ran unpinned across all 12 cores, slowing the live boost50 trainer ~4.7x (17s -> 80s per 25 steps).
# A finished experiment must never be silently re-run: the checkpoint AND a completion marker must both be absent.
if [ -f lens/runs/chat/win6kage2_K8_ep6000.npz ] && [ -f lens/runs/AGEKEY-E2E-DONE ]; then
  echo "age-key arm already complete (checkpoint + marker present) - NOT re-running it" | tee -a lens/runs/AFTER-BOOT.txt
else
  nice -n 19 ionice -c3 taskset -c 8,9 bash lens/scripts/run_agekey_end2end.sh 2>&1 | tee -a lens/runs/AFTER-BOOT.txt
  touch lens/runs/AGEKEY-E2E-DONE
fi
echo "AFTER-BOOT COMPLETE $(date '+%F %T')" | tee -a lens/runs/AFTER-BOOT.txt
