#!/bin/bash
# d512 REFERENCE SEEDS 1 AND 2, THEN d1024 AT MATCHED TOKENS (2026-11-13 19:50)
#
# WHY THIS ORDER. The headline claim of the day is "d1024 at 47.5M beats the d512 reference by +3.86 points". d1024 now has two
# finished seeds - 29.38 and 29.45, a 0.07-point spread - and the d512 side still has ONE. A three-seed winner against a one-seed
# loser is not a comparison, so the missing reference seeds come first and the matched-token run (caveat 2) goes behind them.
#
# ARM A - d512 seeds 1 and 2, recipe identical to matched_d512_s0 (the reference): d 512, window 32, 3 epochs, batch 1024, lr 0.4
#         NOTE 2026-11-13 19:55: I first wrote --lr 0.6 here and caught it before the arm ran by diffing against run_matched_d512.sh,
#         which uses --lr 0.4. Reference seeds with a different learning rate would not be reference seeds. Corrected.
#         with decay 0.5, lam-concept 0.3, matched split, --direct --direct-mode tied, no route.
# ARM B - d1024 seed 0 for 7 epochs: the same per-epoch budget run 6.6 times, because the trainer's own ratio is (windows x 32)/params
#         = 1.348 at d1024 against 8.91 for the reference, so 7 epochs reaches the reference's tokens-per-parameter.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   A1  d512 seeds 1 and 2 land within 3 points of the reference's 25.52% at epoch 3. This is a loose band on purpose: the reference
#       is a single run and I do not know its spread, which is the whole reason for this arm;
#   A2  the three-seed d512 mean stays BELOW d1024's 29.4%, i.e. the width effect survives seed averaging on both sides.
#   B1  d1024 at 7 epochs beats its own 3-epoch 29.38% by at least 1.5 points (>= 30.88%), and the trainer prints
#       tokens-per-parameter >= 8.9 so the match is proven rather than assumed.
#       P3 IS VOID (2026-11-13 21:30): the diagnostic is tpp = len(Xtr)*window/params, ONE PASS, and ignores epochs, so no epoch count
#       can move it. Measured live: the 7-epoch arm still prints 1.35. Also 7 epochs is NOT a token match - cumulative exposure is
#       12.3 tokens/param for the reference against 9.4 here (76%); a true match needs 9.1 epochs
# FALSIFIERS: if either d512 seed reaches 29.0% or higher, the +3.86 shrinks to noise and docs/D1024-BEATS-D512.md must be corrected to
# say width is not established. If the 7-epoch d1024 run fails to beat 29.38% by 1.0 point, more data does not help this model and the
# comparison must be described as two under-trained sizes rather than evidence about width.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2
while pgrep -f "train_chat.py" > /dev/null; do sleep 30; done
for S in 1 2; do
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 \
    --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed $S --device gpu --assistant-only \
    --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
    --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
    --out matched_d512_r2_s$S > logs/d512/matched_d512_r2_s$S.log 2>&1
  echo "d512 s$S rc=$?"
done
echo "D512-SEEDS COMPLETE"
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 1024 --window 32 --epochs 7 --batch 512 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 0 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out d1024_e7_s0 > logs/d1024/d1024_e7_s0_r1.log 2>&1
echo "d1024_e7 rc=$?"
echo "D512-SEEDS-AND-MATCHED COMPLETE"
