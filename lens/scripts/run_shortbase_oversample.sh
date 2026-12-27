#!/bin/bash
# run_shortbase_oversample.sh - queue entry for base-pool arm v6 (POOL_SHORT_P 0.8, 12000 steps).
# Pre-registered gate in shortbase_oversample_chain.sh: stop>=4/5, loops<=1/5, held-out chat CE
# <= 3.3653, selfcheck exact >= 6/30, answer CE <= 1.50 (v5 was 0/30 and 2.1527).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
bash shortbase_oversample_chain.sh
echo "OUTCOME: SHORTBASE_OVS_DONE"
exit 0
