#!/bin/bash
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
CK=lens/runs/chat/math_nodirect_ep3.npz
echo "=== EVAL, no direct route ==="; EVAL_W=32 EVAL_MAXNEW=120 EVAL_BATCH=50 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/eval_math500.py $CK data/math/prepared_v2; echo "EVAL EXIT=$?"
echo "=== FORENSICS, no direct route ==="; FOR_N=4000 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/forensics_math_model.py $CK; echo "FORENSICS EXIT=$?"
