#!/bin/bash
# DATA JUDGE: does capping |z| pass the gate the judge could never pass? (2026-11-13 13:30)
#
# MEASURED: the judge's deviation features reach |z| = 1e9 on the one-token-loop corruption, because five features have zero MAD
# over clean text and the floor is 1e-9. One column at 1e9 with a signed weight decides the score, so whether a window that is
# ENTIRELY one repeated token gets caught depends on that column's sign - hence 69.5% (bar 80%) and a 7.30% false alarm (bar 5%).
# Clean text is NOT the excuse: only 0.11% of held-out windows are that degenerate (measured, p99 max_run = 0.12 of the window).
#
# ARMS: clipped at |z| <= 50 (3 seeds), plus the UNCLIPPED control on seed 0 which must reproduce the old failure.
# PREDICTION, WRITTEN BEFORE THE RUN: clipped passes G1/G2/G3 on all three seeds; the unclipped control reproduces ~0.073 false
# alarm and ~69% one-token loops. If the control does NOT reproduce the old numbers, the clip is not what changed the outcome and
# the result is void.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p runs/judge logs/judge
RUN="taskset -c 2 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/loop_judge.py --windows 20000"
for S in 1 2; do
  $RUN --seed $S > logs/judge/clip_s$S.log 2>&1
  echo "clip s$S rc=$?"
done
$RUN --seed 0 --zclip-off > logs/judge/noclip_s0.log 2>&1
echo "noclip s0 rc=$?"
echo "JUDGE-CLIP COMPLETE"
