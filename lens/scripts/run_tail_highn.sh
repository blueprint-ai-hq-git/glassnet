#!/bin/bash
# THE TAIL TEST AT HIGH N: turn "0 of 888" into a defensible upper bound.
#
# WHY THIS EXISTS. Every frequency-split so far measured the rare-token band on 104 windows, which yields only ~890 tail positions
# (rank > 500). At that size, 0 hits is consistent with a true rate anywhere up to ~0.4%, so "rare-token recall is zero" is too strong a
# claim for the data - it is "no evidence above ~0.4%". This runs 1040 windows (10x) on the two strongest arms so the bound tightens by
# roughly a factor of 3.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 tail band (rank > 500) records ZERO hits out of roughly 8,900 positions, giving a 95% upper bound below 0.05%
#   P2 the frequent band reproduces the low-N measurement within ~2 points (81.74% top-20 for td4, 16.15% for td16), i.e. the
#      measurement is stable under a 10x sample change - if it is NOT stable, the low-N numbers are unreliable and every band claim
#      built on them needs withdrawing
# FALSIFIER: ANY tail hit > 0 means rare-token delayed recall exists at some small rate and the "zero" language must be replaced with
#   the measured rate.
#
# The 95% upper bound for 0 hits in n trials is 1 - 0.05^(1/n); it is printed for each arm.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/TAIL-HIGHN.txt
: > "$OUT"
echo "=== tail test at 1040 windows (10x the usual), $(date '+%F %T') ===" | tee -a "$OUT"
for spec in "4:td4_r090_ep7000.npz" "16:td16_r090_ep7000.npz"; do
  d="${spec%%:*}"; ck="${spec##*:}"
  echo "" | tee -a "$OUT"
  echo "--- delay $d : $ck" | tee -a "$OUT"
  env -u PYTHONPATH -u PYTHONHOME DELAY="$d" EVAL_CHUNKS=1040 nice -n 19 ionice -c3 taskset -c 0 \
    .venv-gpu/bin/python3 -u tools/eval_delayed_split.py "lens/runs/chat/$ck" 2>&1 | tail -7 | tee -a "$OUT"
done
echo "" | tee -a "$OUT"
echo "--- 95% upper bound for ZERO hits, by tail size ---" | tee -a "$OUT"
env -u PYTHONPATH -u PYTHONHOME .venv-gpu/bin/python3 -c "
for n in (888, 8900):
    print('  n=%-5d  0 hits -> true rate < %.4f%%' % (n, 100*(1 - 0.05**(1.0/n))))
" 2>&1 | tee -a "$OUT"
echo "TAIL-HIGHN COMPLETE" | tee -a "$OUT"
