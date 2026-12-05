#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# STRUCTURAL IMMUNITY, CORRECTED DESIGN (2026-11-13 11:30).
#
# WHY THIS IS A REDESIGN, NOT A RETRY. The first version of this experiment (run_struct_arms.sh) was VOID BY CONSTRUCTION, and the
# proof is in its own log: logs/struct/struct_id.log line 10 reads "before training: taught 18.0% | held-out 0.0%". Enabling
# --sep-emb creates a FRESHLY RANDOM (12002, 512) pemb table and --identity-pointer replaces the trained ptrW with the identity,
# so the copy pathway had nothing trained to read from BEFORE a single language batch ran. It then measured held-out 0.2% for
# 4000 steps, which is a broken model, not a decay result. The error was changing a trained model's configuration at load time and
# expecting its ability to survive: the new tensors were never trained. The void arm is recorded in docs/history/COPY-VOID-ARM.md
# rather than deleted, because the same mistake is easy to make again.
#
# THE CORRECTION: give the new construction its own training BEFORE testing decay, exactly as the memorisation-split experiment did
# with its memory warm-up (docs/MEM-SPLIT.md). Phase A trains the copy path alone until it can copy again; Phase B is language-only
# with nothing frozen, and the question is whether language erodes a copy path that language never wrote.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1  warm-up recovers held-out copy to >= 60% (else the identity + own-embedding construction cannot copy at all and the
#       experiment stops there - that would be the finding).
#   P2  Phase B costs held-out copy less than 7 points. The reference decay for a SHARED, trained copy path over the same 4000
#       language-only steps is -14.2 points (71.0 -> 56.8, logs/keep/keep_none.log, docs/COPY-FREEZE.md).
#   P3  language accuracy after Phase B is >= 16%, since nothing is frozen (measured 16.49 +/- 0.07 for the unprotected arm).
# FALSIFIERS: warm-up below 60% -> construction unusable. Decay of 10+ points (within noise of the reference) -> construction does
# not immunise. Language below 15% -> forcing language through an identity pointer costs language, and the trade fails.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/struct2
FLAGS="--pointer --pointer-qk --identity-pointer --sep-emb --device gpu"

# PHASE A - warm-up: copy batches only, so the new pemb table and the identity readout learn to copy.
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
    --steps 3000 --batch 128 --corpus-frac 0.0 --eval-every 500 \
    --ckpt-from lens/runs/chat/early_s0_ep1000.npz $FLAGS --out warm_id > logs/struct2/warm_id.log 2>&1
echo "phase A warm_id done rc=$?"

# PHASE B - language only, nothing frozen, from the warmed construction.
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py \
    --steps 4000 --batch 128 --corpus-frac 1.0 --eval-every 500 \
    --ckpt-from lens/runs/chat/warm_id_final.npz $FLAGS --out id_after_lang > logs/struct2/id_after_lang.log 2>&1
echo "phase B id_after_lang done rc=$?"
echo "STRUCT2 COMPLETE"
