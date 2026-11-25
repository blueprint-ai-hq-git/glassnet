#!/bin/bash
# THE ONE PLACE THAT DECIDES WHAT RUNS NEXT (2026-11-14, Yahya's instruction: "just do everything")
#
# WHY THIS EXISTS: at every boot the watchdog restarted two RESIDENT jobs that were written on 2026-11-04:
#   resident 1: stable_vs_plain.py        (long_compare)
#   resident 2: run_resume_best.sh        -> train_chat.py --d 256 --epochs 3 --out rb_best_d256
# So a reboot resumed a d256 arm from nine days earlier instead of whatever the current line is. On 2026-11-14 that cost a
# night: the PC went down at 21:39 and came back into the wrong arms. This script is what the watchdog and the boot service
# now call instead, so the queue - not a hardcoded 2026-11-04 setting - decides.
#
# RULES, all deliberate:
#   * never start a second trainer: if train_chat.py or train_copy_task.py is already alive, exit 0 and say so;
#   * never invent work: if no queued script is pending, exit 0 and say so (an idle GPU is visible, a fake run is not);
#   * never launch the same script twice: every launch is appended to lens/runs/LAUNCHED.txt and anything listed there is
#     skipped, so a reboot cannot re-run a finished experiment;
#   * always launch through glassnet_chain.sh so the finish wakes the agent;
#   * respect the game rule: while Roblox/CS is running, do nothing heavy.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
QUEUE=lens/runs/QUEUE.txt
LEDGER=lens/runs/LAUNCHED.txt
LOG=lens/runs/NEXT-QUEUED.txt
mkdir -p lens/runs
touch "$LEDGER"

say() { echo "$(date '+%F %H:%M:%S') $*" | tee -a "$LOG"; }

if pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; then
  say "SKIP: a game is running (sober/RobloxPlayer/cs2). No heavy work."
  exit 0
fi
if pgrep -f "train_chat.py" > /dev/null || pgrep -f "train_copy_task.py" > /dev/null; then
  say "SKIP: a trainer is already running ($(pgrep -af 'train_chat.py|train_copy_task.py' | grep -v pgrep | sed 's/.*--out /out=/' | cut -d' ' -f1 | head -1)). Never a second one."
  exit 0
fi

# FORMAT GATE IN THE LAUNCH PATH (2026-11-25). Before this, a truncated prose sentence sitting on line 1 of
# lens/runs/QUEUE.txt was executed as a command every ~360 s (bash: "syntax error near unexpected token `('",
# status 2/INVALIDARGUMENT) and re-queued itself forever. The gate refuses the whole tick rather than launch prose.
if ! python3 lens/scripts/check_queue_format.py > lens/runs/QUEUE-FORMAT-GATE-LAST.txt 2>&1; then
  say "QUEUE FORMAT GATE FAILED: a queue line is prose, not an existing script. Nothing launched this tick."
  sed -n '2,6p' lens/runs/QUEUE-FORMAT-GATE-LAST.txt | while read -r l; do say "  $l"; done
  exit 0
fi

# queued scripts, in file order, that are not in the ledger
next=""
while read -r cand; do
  [ -z "$cand" ] && continue
  grep -qxF "$cand" "$LEDGER" && continue
  [ -f "$cand" ] || { say "SKIP $cand (not a file)"; continue; }
  next="$cand"; break
# FORMAT-ONLY READING (2026-11-25 16:46). This used to be
#   grep -oE 'lens/scripts/[A-Za-z0-9_.-]+\.sh' "$QUEUE"
# i.e. it harvested script paths out of the WHOLE file, comments included. Measured consequence: at 16:40:54 it launched
# lens/scripts/run_custom_arch_direct.sh and at 16:44:24 lens/scripts/run_decorr_cancel.sh, purely because those paths were
# MENTIONED in a comment describing work that was deliberately NOT queued. A queue line is now the only thing that can start
# work: field 1 before '|', comments and blank lines are documentation and nothing else. Same rule as check_queue_format.py.
done < <(grep -vE '^[[:space:]]*#|^[[:space:]]*$' "$QUEUE" 2>/dev/null | awk -F'|' '{gsub(/^[ \t]+|[ \t]+$/,"",$1); print $1}' | awk '!seen[$0]++')

if [ -z "$next" ]; then
  say "IDLE: no queued script is pending (every lens/scripts/*.sh named in $QUEUE is already in $LEDGER)."
  exit 0
fi

label=$(basename "$next" .sh | tr -c 'a-z0-9' '-' | cut -c1-24)
say "LAUNCH $next as glassnet-$label"
echo "$next" >> "$LEDGER"
bash /home/yahya/.local/bin/glassnet_chain.sh "$next" "$label" >> "$LOG" 2>&1
say "chain returned rc=$? for $next"
