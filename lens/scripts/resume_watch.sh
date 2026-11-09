#!/bin/bash
# resume_watch.sh - restart ONE named arm if an external stop killed it. NOT ENABLED: needs Yahya's word.
#
# THE PROBLEM IT SOLVES: a systemd unit stop kills the runner's own retry loop with the cgroup, so no in-runner retry can
# survive it. Tonight's 6-epoch arm was stopped at 21:34:11 before its first epoch and the whole overnight slot stayed idle
# because nothing outside the unit ever looked again.
#
# WHAT IT IS ALLOWED TO DO: exactly one arm, named in lens/runs/WANTED-ARM. It never invents work and never edits results.
#   WANTED-ARM format (one key=value per line):
#     script=lens/scripts/run_datascale_16m_sgd_ep6_resume.sh
#     tag=datascale_16m_sgd_ep6_s0
#     final_epoch=6
#
# IT REFUSES TO RUN WHEN:
#   * lens/runs/STOP-NIGHT exists          (Yahya's stop wins over everything)
#   * a game is up (sober / RobloxPlayer / cs2)  (his machine, his play)
#   * a real train_chat.py is alive        (nothing to do, or another owner is running)
#   * the final checkpoint already exists  (the arm is finished; it clears WANTED-ARM)
#   * it already relaunched 3 times in the last 60 minutes  (no thrash fights with another loop's stop_all.sh)
#
# Dry run: `bash lens/scripts/resume_watch.sh --dry-run` prints the decision and changes nothing.
set -u
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
WANT="lens/runs/WANTED-ARM"
NOTES="lens/runs/RESUME-WATCH.txt"
STAMP="lens/runs/.resume_watch.stamps"
say() { printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$NOTES"; }

[ -e "$WANT" ] || exit 0
. "$WANT" 2>/dev/null || { say "WANTED-ARM is unreadable; refusing"; exit 0; }
: "${script:?}" "${tag:?}" "${final_epoch:?}"

if [ -e lens/runs/STOP-NIGHT ]; then say "no action: STOP-NIGHT present"; exit 0; fi
if pgrep -x sober >/dev/null 2>&1 || pgrep -x RobloxPlayer >/dev/null 2>&1 || pgrep -x cs2 >/dev/null 2>&1; then
  say "no action: a game is running"; exit 0
fi
source lens/scripts/lib_trainer_alive.sh
if trainer_alive; then say "no action: a real train_chat.py is alive"; exit 0; fi
if [ -e "lens/runs/chat/${tag}_ep${final_epoch}.npz" ]; then
  say "arm ${tag} is FINISHED (ep${final_epoch} on disk); clearing WANTED-ARM"
  if [ "$DRY" -eq 1 ]; then echo "DRY-RUN: would move WANTED-ARM to WANTED-ARM.done"; else mv "$WANT" "lens/runs/WANTED-ARM.done"; say "  moved to WANTED-ARM.done"; fi
  exit 0
fi

# rate limit: at most 3 relaunches per rolling hour
now=$(date +%s)
[ -e "$STAMP" ] || : > "$STAMP"
awk -v now="$now" '$1 > now-3600' "$STAMP" > "$STAMP.tmp" && mv "$STAMP.tmp" "$STAMP"
n=$(wc -l < "$STAMP")
if [ "$n" -ge 3 ]; then
  say "no action: already relaunched $n times in the last hour - NOT fighting it further, needs a human"
  exit 0
fi

say "relaunching ${tag} from ${script} (${n} relaunch(es) in the last hour)"
if [ "$DRY" -eq 1 ]; then
  echo "DRY-RUN: would run: bash lens/scripts/launch_chain_job.sh $script resume-${tag}"
else
  bash lens/scripts/launch_chain_job.sh "$script" "resume-${tag}" >> "$NOTES" 2>&1
  rc=$?
  echo "$now" >> "$STAMP"
  say "  launch_chain_job rc=$rc (unit resume-${tag})"
fi
exit 0
