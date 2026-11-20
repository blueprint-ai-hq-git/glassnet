#!/bin/bash
# A REAL second draw of the re-warm: same weights, DIFFERENT data order.
#
# The first attempt at this arm was a bit-identical replay, not a second draw, and the reason is now documented in train_scan9.py: a resumed run restores
# `rng.bit_generator.state` from the checkpoint, which overrides SEED entirely, and the weights come from the checkpoint too - so SEED has no effect at all on a resume.
# Measured: the SEED=1 resume reproduced seed 0's step-6025 line exactly (loss 5.7901, ema 6.0146, acc 15.78%). That arm was stopped; it wrote no checkpoints.
#
# THIS ARM sets RESUME_NEWSHUFFLE=1, which keeps the resumed weights and does NOT restore the sampler state, so the batch order differs while the starting model is identical.
# That still is not a fully independent draw - the base 6000-step model is seed 0's - but it does test the claim that matters here: whether the +1.31-point re-warm effect survives a
# different data stream at the same starting weights.
#
# MEASURED BASE (lens/runs/LR-REWARM.txt, 104 chunks, SE 0.50): plateau step 6000 = 25.89% / loss 6.0640; re-warm endpoint 27.20% / 5.8903 = +1.31 points at 1.85 SE.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 held-out at the endpoint above the old band top (26.01%), as seed 0 did
#   P2 the two draws agree on the size of the effect within 2 points (the gap sd measured at this scale was 2.02)
#   P3 loss falls below 6.0640 again
# FALSIFIER: held-out inside 25.24-26.01% -> the +1.31 points was a shuffle artifact; the claim on the public page is withdrawn and the plateau stands as capacity-limited.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/LR-REWARM-S1-NEWSHUFFLE.txt
: > "$OUT"
env -u PYTHONPATH -u PYTHONHOME CK_PREFIX=rewarm_s1b_r090 BATCH=32 STEPS=1500 TARGET_RADIUS=0.9 DEC_LAMBDA=0.5 \
  READOUT_NORM=1 EVAL_CHUNKS=104 SEED=1 RESUME_NEWSHUFFLE=1 RESUME=lens/runs/chat/scan12_r090_6k_ep6000.npz \
  LOG="$OUT" taskset -c 4,5,6,7 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_scan9.py 2>&1 | tail -40
echo "LR-REWARM-S1-NEWSHUFFLE COMPLETE" | tee -a "$OUT"
