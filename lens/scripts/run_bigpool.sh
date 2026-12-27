#!/bin/bash
# run_bigpool.sh - queue entry for the 15x-data arm (big_pool_chain.sh).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
bash big_pool_chain.sh
echo "OUTCOME: BIGPOOL_DONE"
exit 0
