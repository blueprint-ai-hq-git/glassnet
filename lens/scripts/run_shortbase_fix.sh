#!/bin/bash
# run_shortbase_fix.sh - queue entry for base-pool fix v5 (docs/history/SHORT-STOP-LADDER.md).
# Fixed 2-D latent-bank path; pre-registered gate: stop_by_eos>=4/5 AND loops<=1/5 AND
# held-out chat CE (fixed path, base 3.2653) <= 3.3653.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
bash shortbase_fix_chain.sh
echo "OUTCOME: SHORTBASE_FIX_DONE"
exit 0
