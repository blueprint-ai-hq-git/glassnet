#!/bin/bash
# STOP TRAINING THE MODEL TO GIVE UP: the --drop-unk arm (2026-11-14, follow-up to docs/history/UNK-AUDIT.md)
#
# WHAT WAS MEASURED, and why this arm exists: on exposure_d1024_e9_s0_best the model PREDICTS <unk> on 21.73% of held-out
# positions when only 5.40% of targets are <unk>, and 86% of those predictions are wrong (tools/unk_audit.py). So a fifth
# of its answers go to a token that costs it accuracy. The raw headline also overstates real token prediction by 1.55
# points: 29.34% raw becomes 27.79% with <unk> targets excluded.
#
# WHAT THIS CHANGES: exactly ONE flag. Everything else is copied verbatim from the d1024 9-epoch reference arm in
# lens/scripts/run_exposure_test.sh (d1024, window 32, 9 epochs, batch 512, lr 0.4 decaying 0.5, lam-concept 0.3,
# assistant-only, train-turn-end, direct tied, matched split, seed 0). Added: --drop-unk, which sets the TRAINING weight to
# 0 at every target position whose target id is 0, so the model is no longer paid to emit <unk>.
# Also added --no-epoch-ckpts, which was already verified not to change any recorded number (history.jsonl keeps every
# epoch) and saves ~1.2 GB of disk per arm.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1  the <unk> prediction rate falls from 21.73% to below 10% of positions;
#   P2  accuracy with <unk> TARGETS EXCLUDED rises from 27.79% to at least 28.8% (>= +1.0 point) - this is the real test,
#       because it measures prediction of tokens that actually exist;
#   P3  the RAW headline falls (it must: <unk> targets were being scored at 56.41% and are now untrained), but by less
#       than 2 points.
# FALSIFIER: if <unk>-excluded accuracy does not improve by at least 1 point, then dropping <unk> targets does not buy real
# token prediction on this corpus, the 17.32% generative ceiling is not caused by a <unk> dumping ground, and the next
# lever must be sought elsewhere (data mix or the generative path itself).
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
mkdir -p logs/exposure
while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
while pgrep -f "train_chat.py" > /dev/null; do sleep 30; done

CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 1024 --window 32 --epochs 9 --batch 512 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 --drop-unk --no-epoch-ckpts \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out dropunk_d1024_s0 > logs/exposure/dropunk_d1024_s0.log 2>&1
rc=$?
echo "drop-unk arm rc=$rc"
tail -4 logs/exposure/dropunk_d1024_s0.log
if [ "$rc" -ne 0 ]; then echo "DROPUNK FAILED rc=$rc"; exit "$rc"; fi

echo "=== now the <unk> audit on the new checkpoint ==="
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/unk_audit.py \
  --ckpt lens/runs/chat/dropunk_d1024_s0_best.npz --windows 20000 > lens/runs/UNK-DROP-RESULT.txt 2>&1
rc2=$?
echo "unk audit rc=$rc2"
tail -14 lens/runs/UNK-DROP-RESULT.txt
if [ "$rc2" -ne 0 ]; then echo "DROPUNK-AUDIT FAILED rc=$rc2"; exit "$rc2"; fi
echo "DROPUNK COMPLETE"
