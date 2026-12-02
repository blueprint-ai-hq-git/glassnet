#!/bin/bash
# GAME GUARD v2 - his games always win, and a paused job loses nothing.
#
# WHAT WAS WRONG WITH v1 (kept on disk as game_guard_v1_kill.sh, not deleted):
#   1. It KILLED the trainer on game detection. A 55-epoch arm killed at epoch 14 keeps its checkpoint but loses the run, and
#      the rule is "never delete results or checkpoints" in spirit as well as letter. v2 PAUSES with SIGSTOP and resumes with
#      SIGCONT, so a gaming session costs him nothing and costs the run nothing.
#   2. It matched "train_chat.py" and friends. The trainer this project actually runs is train_chat_prefix3.py, so v1 was a
#      silent no-op: it would have reported "training killed; GPU freed" while the training kept running and his game stuttered.
#      A guard that cannot fail loudly is worse than no guard.
#   3. It hardcoded the machine path and the disk label inside the script, which is both non-portable and a publication leak.
#      v2 resolves its root from its own location or GLASSNET_ROOT and refuses rather than guessing.
#
# WHAT IT DOES:
#   Every 20 s it checks for sober, RobloxPlayer, cs2, hl2_linux, counter-strike or a wine-hosted Roblox. While one is running
#   it holds this project's own trainers paused and keeps the disk quiet. After TWO consecutive clear checks (40 s, so a game
#   restart does not cause thrash) it resumes them exactly where they stood.
#
# WHAT IT NEVER DOES:
#   It never touches another track's process, never kills anything, and never matches its own command line.
#
# USAGE:
#   bash game_guard.sh --once     one check, prints the decision, changes nothing
#   systemd-run --user --unit=gn-guard --collect --working-directory=<tree> /bin/bash <this script>
set -uo pipefail
ONCE=0
[ "${1:-}" = "--once" ] && ONCE=1
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}" || exit 1
[ -d "$ROOT/lens" ] || { echo "REFUSING: $ROOT does not look like the project tree" >&2; exit 2; }
STATE="$ROOT/lens/runs/GAME-GUARD.txt"
GAMES='sober|RobloxPlayer|RobloxPlayerBeta|cs2|hl2_linux|counter-strike|wine.*[Rr]oblox'
OURS='train_chat_prefix3|train_image\.py|train_genmem_arm|train_selectivity_arm|train_shift_arm'

pids_matching() {
    pgrep -f "$1" 2>/dev/null | while read -r pid; do
        [ "$pid" = "$$" ] && continue
        cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) || continue        # process gone
        # NEVER match our own machinery. The wake prompt handed to the agent contains the literal words
        # "pgrep for sober, RobloxPlayer, cs2", so a full-command-line search matches the WAKE PROCESS and paused the
        # trainer every 15 minutes on 2026-12-02 (guard log 20:56 resumed, 21:00 paused, no game running). The fix is
        # to require a real game process: the binary's own name, or a wine command line that names Roblox, and to
        # exclude anything that is an agent, a prompt, a grep or this guard.
        case "$cmd" in
            *game_guard*|*pgrep*|*hermes*|*"RULES FOR THIS WAKE"*|*"ALWAYS SEND ONE MESSAGE"*|*grep*) continue ;;
        esac
        echo "$pid"
    done
}

note() { echo "$(date '+%F %H:%M:%S') $*" >> "$STATE"; }

paused=0
clear=0
while :; do
    # native games by exact process name first - a name cannot appear in a prompt
    g=""
    for nm in sober RobloxPlayerBeta cs2 hl2_linux; do
        pid=$(pgrep -x "$nm" 2>/dev/null | head -1)
        [ -n "$pid" ] && { g=$pid; break; }
    done
    # then a wine-hosted Roblox, which needs a command-line match with the exclusions above
    [ -z "$g" ] && g=$(pids_matching "$GAMES" | head -1)
    if [ -n "$g" ]; then
        clear=0
        if [ "$paused" = 0 ]; then
            n=0; list=""
            if [ "$ONCE" = 1 ]; then                      # read-only: never act in a dry run
                for pid in $(pids_matching "$OURS"); do n=$((n+1)); list="$list $pid"; done
                echo "DECISION: game running (pid $g), would pause $n trainer(s):$list"; exit 0
            fi
            for pid in $(pids_matching "$OURS"); do
                if kill -STOP "$pid" 2>/dev/null; then n=$((n+1)); list="$list $pid"; fi
            done
            paused=1
            note "GAME pid=$g -> paused $n trainer(s):$list (SIGSTOP, checkpoints untouched, VRAM still held)"
            # EVIDENCE, not policy: a game process can sit open and idle for hours. Sampling the card every 5 minutes while paused
            # lets the owner decide whether an idle Roblox should hold the runs, with numbers instead of a guess. One short line per
            # sample, because the volume is damaged and every write while he plays is a risk.
            echo "$(date '+%F %H:%M') gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')" >> "$ROOT/lens/runs/GAME-GUARD-SAMPLES.txt"
        fi
    else
        clear=$((clear+1))
        if [ "$paused" = 1 ] && [ "$clear" -ge 2 ]; then
            n=0
            if [ "$ONCE" = 1 ]; then
                for pid in $(pids_matching "$OURS"); do n=$((n+1)); done
                echo "DECISION: no game, would resume $n trainer(s)"; exit 0
            fi
            for pid in $(pids_matching "$OURS"); do kill -CONT "$pid" 2>/dev/null && n=$((n+1)); done
            paused=0
            note "CLEAR for $clear checks -> resumed $n trainer(s) from where they stood"
        fi
        [ "$ONCE" = 1 ] && { echo "DECISION: no game running, clear-count=$clear, nothing to change (read-only)"; exit 0; }
    fi
    # while a game is held, sample the card every fifth check (about 100 s) so "was he actually playing" is recorded
    if [ -n "${g:-}" ]; then
        tick=$(( ${tick:-0} + 1 ))
        if [ $((tick % 5)) -eq 0 ]; then
            echo "$(date '+%F %H:%M') gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')" >> "$STATE.samples"
        fi
    else
        tick=0
    fi
    sleep 20
done
