#!/bin/bash
# TRAIN BOTH MISSING MODELS, ONE AFTER THE OTHER, AND EXPORT BOTH AS SEPARATE FILES
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
echo "=== subtraction (2-digit, with borrow) ==="
bash lens/scripts/run_train_sub.sh
echo "=== addition (3-digit) ==="
bash lens/scripts/run_train_three.sh
echo "MATH-MODELS COMPLETE"
