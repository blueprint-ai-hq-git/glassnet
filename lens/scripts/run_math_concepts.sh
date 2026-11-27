#!/bin/bash
# THE DAY'S FIX, from the autopsy: the solver was naming CHAT concepts (colours, apologies) while the direct route decided 78.7% of
# the answer. This run keeps the architecture, data, window and budget identical to math_explain_v2 (2.4% / 2.0%) and changes ONE
# thing: the concept module, to MATHS concepts.
# PREDICTION: end-to-end in-domain answer accuracy rises above 3.0% to at least 5%, AND the concept route's share of the decision
# rises above the 21.3% measured before (forensics rerun on this checkpoint).
# FALSIFIER: if the concept route still supplies under 30% of the logits, the direct route is structural and naming alone cannot fix it.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export PYTHONPATH="/run/media/yahya/HARD DISK 4/GlassNet:/run/media/yahya/HARD DISK 4/GlassNet/lens/scripts:/run/media/yahya/HARD DISK 4/GlassNet/lens/runs/_tmp"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CHAT_DATA_DIR="/run/media/yahya/HARD DISK 4/GlassNet/data/math/prepared_v2"
export TC_CONCEPTS="chat_concepts_maths"
echo "=== TRAIN WITH MATHS CONCEPTS, window 32, 3 epochs ==="; date '+%H:%M:%S'
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/runs/_tmp/train_chat_prefix3.py \
  --d 512 --window 32 --epochs 3 --batch 128 --direct --direct-mode tied --device gpu \
  --assistant-only --seed 0 --out math_concepts --max-windows 900000
echo "TRAIN EXIT=$?"; date '+%H:%M:%S'
echo "=== FORENSICS ON THE NEW CHECKPOINT ==="
FOR_N=4000 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/forensics_math_model.py lens/runs/chat/math_concepts_ep3.npz
echo "FORENSICS EXIT=$?"
