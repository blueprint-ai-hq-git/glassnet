#!/usr/bin/env bash
# HOLD THE CAPACITY-MATCHED CONTROL UNTIL THE MACHINE IS BOTH FREE AND HIS.
#
# Two gates, in this order, because both have bitten before:
#   1. gn-widechain must be inactive - one training job at a time in this project.
#   2. no game running (Sober/Main, cs2, RobloxPlayer) - he plays on this machine and a trainer that starts under
#      his game is exactly the "why is it lagging" conversation. The guard re-checks every 60 s rather than giving up.
# Then it hands over to run_wide_matched.sh, which carries the pre-registered readings A/B.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
LOG="$ROOT/lens/runs/chat/WIDE-MATCHED-CHAIN-LOG.txt"
echo "=== matched-control chain armed $(date '+%F %T') ===" >> "$LOG"

game_running() {
    pgrep -x Main >/dev/null 2>&1 && return 0
    pgrep -x cs2 >/dev/null 2>&1 && return 0
    pgrep -x RobloxPlayer >/dev/null 2>&1 && return 0
    return 1
}

for i in $(seq 1 240); do          # up to 4 hours at 60 s
    if [ "$(systemctl --user is-active gn-widechain 2>/dev/null)" != "active" ] && ! game_running; then
        break
    fi
    sleep 60
done
echo "--- gates at $(date '+%F %T'): widechain=$(systemctl --user is-active gn-widechain 2>/dev/null) game=$(game_running && echo running || echo clear)" >> "$LOG"
if [ "$(systemctl --user is-active gn-widechain 2>/dev/null)" = "active" ]; then
    echo "--- still training with gn-widechain after the wait: not starting a second job" >> "$LOG"; exit 4
fi
if game_running; then
    echo "--- he is still playing after the wait: holding, not starting under his game" >> "$LOG"; exit 5
fi
echo "--- starting the capacity-matched control $(date '+%F %T')" >> "$LOG"
bash "$ROOT/lens/scripts/run_wide_matched.sh" >> "$LOG" 2>&1
echo "=== matched-control chain COMPLETE $(date '+%F %T') ===" >> "$LOG"
