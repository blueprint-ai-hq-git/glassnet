#!/bin/bash
# run_bigpool2.sh - queue entry for the big-pool continuation arm (90000 steps from roll-BIG-100M/latest.pt;
# best.pt of arm 1 is step-249 weights, so latest.pt is the intended source).
# Pre-registered gate in big_pool2_chain.sh: stop>=4/5, loops<=1/5, best val CE < the BIG arm's own best
# VAL (3.2635 so far), probe exact answers > 0/16.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
bash big_pool2_chain.sh
echo "OUTCOME: BIGPOOL2_DONE"
exit 0
