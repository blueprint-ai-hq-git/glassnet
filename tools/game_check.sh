#!/bin/bash
# Is a game actually running? This exists because the inline check was WRONG and it lied to the user twice.
#
# THE BUG: `pgrep -f RobloxPlayer` matches against the full command line, and the check itself contains the string "RobloxPlayer". So the check matched ITS OWN
# `bash -c pgrep -f RobloxPlayer ...` process and reported a game whenever it was run. That false positive cost CPU (an arm was paused) and produced a false statement
# to him ("Roblox is running") while he was actually away from the machine.
#
# THE FIX, three separate rules so one mistake cannot repeat:
#   1. `pgrep -x NAME` matches the process NAME exactly, and a check can never match its own command line that way. Process names over 15 characters cannot be matched
#      with -x (the kernel truncates them), so those get rule 2.
#   2. for long names use a bracket trick: `pgrep -f '[R]obloxPlayer'` - the literal command line contains "[R]obloxPlayer", which does not match the pattern itself.
#   3. exclude our own PID and our own process group explicitly as a belt-and-braces check.
#
# Exit 0 = a game is running (be gentle), exit 1 = nothing running (use the whole machine).
SELF=$$
found=0
for n in cs2 sober steam wine wineserver; do
  pids=$(pgrep -x "$n" 2>/dev/null | grep -v "^$SELF$" || true)
  if [ -n "$pids" ]; then echo "RUNNING: $n ($pids)"; found=1; fi
done
for pat in '[R]obloxPlayer' '[R]obloxPlayerBeta' '[s]ober' '[c]s2'; do
  pids=$(pgrep -f "$pat" 2>/dev/null | grep -v "^$SELF$" || true)
  if [ -n "$pids" ]; then
    # a match inside our own shell's command line would share our process group; ignore those
    real=""
    for p in $pids; do
      cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
      case "$cmd" in
        *game_check*|*pgrep*) ;;                       # our own machinery
        *) real="$real $p" ;;
      esac
    done
    if [ -n "$real" ]; then echo "RUNNING: $pat ($real)"; found=1; fi
  fi
done
if [ "$found" -eq 0 ]; then echo "NO GAME RUNNING - full machine available"; exit 1; fi
exit 0
