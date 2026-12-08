#!/usr/bin/env bash
# WAIT FOR SEED 0, THEN REPLICATE. Chains the widened arm's seed 0 into the pre-registered seeds 1 and 2.
#
# WHY A CHAIN AND NOT A PARALLEL LAUNCH: only one training job at a time in this project (CPU caps and the one-GPU-job
# rule exist because he games on this machine). This script waits for gn-wideall to go inactive, checks that seed 0
# actually reached epoch 30, then hands over to run_wide_all_seeds.sh, which carries the pre-registered bar.
set -uo pipefail
ROOT="${GLASSNET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT" || exit 2
LOG="$ROOT/lens/runs/chat/WIDEALL-CHAIN-LOG.txt"
echo "=== chain armed $(date '+%F %T'): waiting for gn-wideall to finish ===" >> "$LOG"

for i in $(seq 1 240); do   # up to 2 hours at 30 s
    st="$(systemctl --user is-active gn-wideall 2>/dev/null)"
    [ "$st" != "active" ] && break
    sleep 30
done
echo "--- gn-wideall is now: $(systemctl --user is-active gn-wideall 2>/dev/null) at $(date '+%F %T')" >> "$LOG"

H="$ROOT/lens/runs/chat/ours30wide_s0_history.jsonl"
if [ ! -f "$H" ]; then echo "--- REFUSING: seed 0 history missing" >> "$LOG"; exit 4; fi
LAST_EP="$("$ROOT/.venv-gpu/bin/python3" -c "import json;rows=[json.loads(l) for l in open('$H') if l.strip()];print(rows[-1]['epoch'])" 2>/dev/null)"
if [ "${LAST_EP:-0}" -lt 30 ]; then
    echo "--- seed 0 stopped at epoch ${LAST_EP:-?}: NOT replicating a partial arm. Investiga first." >> "$LOG"
    exit 5
fi
echo "--- seed 0 complete at epoch $LAST_EP, starting the replication" >> "$LOG"
bash "$ROOT/lens/scripts/run_wide_all_seeds.sh" >> "$LOG" 2>&1
echo "=== chain COMPLETE $(date '+%F %T') ===" >> "$LOG"
