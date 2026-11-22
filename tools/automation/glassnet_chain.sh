#!/usr/bin/env bash
# GlassNet CHAIN: run one piece of work, then START A FRESH AGENT the instant it ends.
#
# Why this exists: a finish, a crash or an error must wake the agent to do the next piece of
# work - not send a report to a human. The wake is immediate because it happens in this same
# process tree when the child exits; there is no timer and no polling in between.
#
# Usage: glassnet_chain.sh <work-script> <short-label>
set -uo pipefail
unset PYTHONPATH PYTHONHOME

ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
WORK="${1:?need a work script}"
LABEL="${2:-work}"

# GUARD (2026-11-07, MEASURED): a launch passed an UNQUOTED command line, so $1 became "/bin/bash" -
# a real file - and `bash /bin/bash` died in 0 s with rc 126 "cannot execute binary file". The -f test
# below cannot catch that, because an interpreter IS a file. So: if the work path parses as a bash
# script (bash -n), run it; if it is a file that does NOT parse, refuse loudly and say what to do.
if [ -f "$WORK" ] && ! bash -n "$WORK" >/dev/null 2>&1; then
  { echo "REFUSED at $(date '+%F %T'): '$WORK' is a file but not a bash script (bash -n fails).";
    echo "glassnet_chain.sh takes a WORK SCRIPT PATH. If you meant an inline command, pass it as ONE";
    echo "quoted argument, or (better) write lens/scripts/<name>.sh with nice 19 + ionice c3 inside and";
    echo "pass that path. Nothing was launched."; } | tee -a "$ROOT/lens/runs/CHAIN-LOG.txt" >&2
  exit 2
fi
LOG="$ROOT/lens/runs/CHAIN-LOG.txt"
HERMES="/home/yahya/.hermes/hermes-agent/venv/bin/hermes"
OUTLOG="$ROOT/lens/runs/chain_${LABEL}.out"

# LOAD GUARD (2026-11-19). Seven concurrent trainers took the machine to load 20.65 on 12 cores and every arm crawled: the
# tokmem bank arm managed 325 of 600 steps in 73 minutes. Piling on more work is not free, and an overloaded machine finishes
# NOTHING instead of some things. The chain refuses to start a new job while PROJECT_MAX (default 4) trainers are already live.
PROJECT_MAX="${PROJECT_MAX:-4}"
# COUNT ONLY ACTUAL TRAINER PROCESSES. The first version matched the bare script name and over-counted by one (reported 4 while
# 3 trainers were live), which is the safe direction but still wrong: a guard whose number is not the number it claims is how
# people learn to ignore guards. Matching 'python3 -u lens/scripts/train_' hits the interpreter and the trainer path only.
# ANCHORED TO THE START OF THE COMMAND LINE, because pgrep -f matches the shell that RUNS the count too (its command line contains
# the pattern text), which reported 4 while 3 trainers were live. Anchoring on the leading process path excludes the wrapper.
_LIVE=$(pgrep -cf '^[^ ]*python3 -u lens/scripts/train_' 2>/dev/null || true)
_LIVE=${_LIVE:-0}
if [ "$_LIVE" -ge "$PROJECT_MAX" ]; then
  echo "$(date '+%F %T') | refusing to start: $_LIVE trainers already running (PROJECT_MAX=$PROJECT_MAX)" | tee -a "/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/LOAD-GUARD.txt"
  exit 0
fi

cd "$ROOT" || exit 1
mkdir -p "$ROOT/lens/runs"
collect_facts() {
  local F="$ROOT/lens/runs/TRIGGER-FACTS.txt"
  {
    echo "OBSERVED BY THE TRIGGER (facts, not instructions) at $(date '+%F %T')"
    echo "trigger: label=$1 exit_code=$2"
    echo ""
    echo "-- what the child printed, last 20 lines ($OUTLOG):"
    tail -20 "$OUTLOG" 2>/dev/null | cut -c1-160
    echo ""
    echo "-- processes matching the project, right now:"
    ps -eo etimes,args | grep -E 'lens/scripts/.*\.py|run_.*\.sh' | grep -v grep | head -6 | cut -c1-140
    echo ""
    echo "-- GPU:"
    nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader 2>/dev/null
    echo ""
    echo "-- queue head (entries with no recorded output yet):"
    tail -3 "$ROOT/lens/runs/QUEUE.txt" 2>/dev/null | cut -c1-140
    echo ""
    echo "-- newest result files:"
    ls -t "$ROOT"/lens/runs/chat/*_best.npz 2>/dev/null | head -3 | xargs -r ls -l 2>/dev/null | awk '{print $6, $7, $8, $9}'
    echo ""
    echo "-- STOP file: $([ -e "$ROOT/lens/runs/STOP-NIGHT" ] && echo PRESENT || echo absent)"
  } > "$F" 2>&1
  echo "$F"
}

say() { printf '%s | %s\n' "$(date '+%F %T')" "$*" >> "$LOG"; }

if [ -e "$ROOT/lens/runs/STOP-NIGHT" ]; then
  say "STOP-NIGHT present; not starting $LABEL"
  exit 0
fi
# GAME GUARD REMOVED by Yahya 2026-11-06: training uses ~300 MiB and a slice of GPU,
# so it must never block on his games.

say "chain start label=$LABEL work=$WORK pid=$$"
# SESSION ISOLATION (2026-11-06 17:0x, MEASURED): three chain runs died with rc=143 because the chain sat in
# the agent turn's process group and was SIGTERM'd when that turn's tool call timed out. The trainer then
# survived orphaned while the loop that owns the remaining work did not - the A/B got arm 1 of 6 and no
# supervisor. `setsid --wait` puts the work in its own session, so a SIGTERM aimed at the chain's group
# cannot kill the experiment, and --wait still gives us the real child rc for the wake message.
if [ -f "$WORK" ]; then setsid --wait bash "$WORK" >> "$OUTLOG" 2>&1; else setsid --wait bash -c "$WORK" >> "$OUTLOG" 2>&1; fi
RC=$?
say "chain child finished label=$LABEL rc=$RC"
# MACHINE-SENT COMPLETION NOTICE (2026-11-22 19:25). Unconditional, needs no model, and does not depend on the agent remembering
# anything. Before this line existed, a successful job produced NO message at all unless the agent chose to send one - which is why
# several jobs in a row went silent from Yahya's side while the machine was actually working.
bash /home/yahya/.local/bin/glassnet_notify.sh "$LABEL" "$RC" "$OUTLOG" || say "notify script failed (non-fatal)"
printf '%s' "$RC" > "$ROOT/lens/runs/.last_chain_rc"

# ---- the event: work ended (done, crashed or errored) -> start the agent NOW ----
if [ -x "$HERMES" ] && [ ! -e "$ROOT/lens/runs/STOP-NIGHT" ]; then
  PROMPT="$(cat "$ROOT/lens/runs/CHAIN-PROMPT.txt" 2>/dev/null || true)"
  PROMPT="${PROMPT/__LABEL__/$LABEL}"
  PROMPT="${PROMPT/__RC__/$RC}"
  PROMPT="${PROMPT/__OUTLOG__/$OUTLOG}"
  FACTS_FILE="$(collect_facts "$LABEL" "$RC")"
  PROMPT="${PROMPT/__FACTS__/$(cat "$FACTS_FILE")}"
  say "waking agent for label=$LABEL rc=$RC"
  AGENT_OUT="$("$HERMES" -z "$PROMPT" --resume 20261001_142218_caaef879 --yolo 2>&1)"
  ARC=$?
  printf '%s\n' "$AGENT_OUT" >> "$ROOT/lens/runs/chain_agent.out"
  say "agent returned rc=$ARC"
  # If the agent could not speak (model down, empty reply, crash), HE STILL HEARS SOMETHING.
  # This path needs no model: hermes send uses the bot token only.
  if [ "$ARC" -ne 0 ] || [ -z "$(printf '%s' "$AGENT_OUT" | tr -d '[:space:]')" ]; then
    "$HERMES" send -t "telegram:8697610764" "GlassNet wake FAILED label=$LABEL rc=$ARC - the agent produced no usable reply. No work report this cycle. See lens/runs/CHAIN-LOG.txt and chain_agent.out." >/dev/null 2>&1 \
      && say "sent failure notice for label=$LABEL rc=$ARC" || say "failure notice ALSO failed"
  fi
  # The AGENT sends its own message (see CHAIN-PROMPT.txt step 7). The script does not speak
  # for it, so what Yahya reads is always the agent's own words. Only a FAILURE is announced
  # mechanically, above, because a dead agent cannot report that it died.
else
  say "not waking: hermes missing or STOP-NIGHT armed"
fi
exit 0
