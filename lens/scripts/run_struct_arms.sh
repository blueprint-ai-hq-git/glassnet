#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# STRUCTURAL IMMUNITY ARMS (queued 2026-11-13 11:20, launches when no game is running).
#
# Why this shape: freezing ptrW/Wq/Wk protected the copy path only partly (+8.2 points) because the pointer reads the SHARED
# embedding table, which language batches keep updating - a note in lens/model.py records that all-frozen matrices with a shared
# table fell from 58.0% to 0.2%. The per-batch freeze (77.3 +/- 1.4) still cost 0.85 language points because language is not
# allowed to touch the copy tensors.
#
# The version with no trade is not freezing but CONSTRUCTION: the identity pointer readout leaves no learned matrix for language
# to overwrite (lens/model.py records 71.5% -> 85.3% held-out from that change alone), and --sep-emb gives the copy pathway its
# own V x D table so language cannot erode the space it copies from.
#
# PREDICTION, written before the run: with identity pointer + separate embedding, a LANGUAGE-ONLY continuation keeps held-out
# copy within 5 points of its start, while language accuracy matches the no-protection arm (since nothing is frozen). If held-out
# copy still falls by more than 5, construction is not enough and the private-Wq/Wk duplication is the remaining option.
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/struct
COMMON="--steps 4000 --batch 128 --corpus-frac 1.0 --ckpt-from lens/runs/chat/early_s0_ep1000.npz --eval-every 500 --device gpu"
# arm 1: structural immunity (identity readout + own embedding), nothing frozen
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py $COMMON \
    --pointer --pointer-qk --identity-pointer --sep-emb --out struct_id > logs/struct/struct_id.log 2>&1
echo "arm struct_id done rc=$?"
# arm 2: same but WITHOUT the identity readout, to show how much of the effect is the identity alone
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py $COMMON \
    --pointer --pointer-qk --sep-emb --out struct_emb > logs/struct/struct_emb.log 2>&1
echo "arm struct_emb done rc=$?"
# arm 3: reference, nothing protected and nothing structural
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py $COMMON \
    --out struct_none > logs/struct/struct_none.log 2>&1
echo "arm struct_none done rc=$?"
echo "STRUCT ARMS COMPLETE"
