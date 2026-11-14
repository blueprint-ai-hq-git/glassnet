#!/bin/bash
# HIS ITEM 8, TESTED AT FULL SIZE: separated memory table + learning part (2026-11-14 03:55)
#
# WHAT HE ASKED FOR: a small separated memorisation part for words/emojis/numbers, and a learning part that keeps
# aligning, so learning cannot erase what was memorised, and the dictionary can grow by composing pieces.
#
# WHAT ALREADY EXISTS: --sep-emb builds a real separate table (m.pemb, V x D) in lens/scripts/train_copy_task.py and
# lens/model.py uses it for the pointer and readout path (lines 375-395). So this is not a new feature, it is the first
# SEEDED test of it at d512 against the two alternatives.
#
# EVIDENCE ALREADY IN HAND: the memory-split toy test kept memory at 100% (joint fell 100% -> 3.9%), and freezing the
# pointer matrices protects copy by +2.07 points at a cost of -0.79 language. The open question is whether a SEPARATE
# TABLE beats freezing, which is exactly what his design claims.
#
# ARMS (d512, 4000 copy steps then 4000 language steps, 2 seeds each - the schedule the copy line already uses):
#   A  sep_mem    --sep-emb on, nothing frozen      (his design: memory has its own space)
#   B  freeze     --freeze-extra ptrW,Wq,Wk         (the current best protection, +2.07 copy / -0.79 language)
#   C  none       no protection                     (control)
#
# PREDICTION, WRITTEN BEFORE THE RUN:
#   P1  sep_mem holds held-out copy at least as well as freeze does (within 1 point), i.e. a separate table is at
#       least as good a protector as freezing;
#   P2  sep_mem costs LESS language than freeze does, because freezing blocks gradient on shared weights while a
#       separate table leaves the shared path fully trainable - so language should be >= freeze's language;
#   P3  both A and B beat the unprotected control on held-out copy by at least 1.5 points.
# FALSIFIER: if sep_mem is more than 1 point WORSE than freeze on held-out copy, his split does not protect memory
# better than the cheap approach and the design needs a different mechanism, not a bigger table.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/split51m
while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
while pgrep -f "train_chat.py" > /dev/null; do sleep 30; done
RUN="taskset -c 2,3 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py"
BASE="--steps 4000 --batch 128 --corpus-frac 0.5 --ckpt-from lens/runs/chat/matched_d512_s0_best.npz --eval-every 500 --device gpu --pointer --pointer-qk"
for S in 0 1; do
  $RUN $BASE --seed $S --sep-emb      --out sp_sep_s$S   > logs/split51m/sep_s$S.log 2>&1;  echo "sep s$S rc=$?"
  $RUN $BASE --seed $S --freeze-extra ptrW,Wq,Wk --out sp_frz_s$S > logs/split51m/frz_s$S.log 2>&1; echo "frz s$S rc=$?"
  $RUN $BASE --seed $S                --out sp_non_s$S   > logs/split51m/non_s$S.log 2>&1;  echo "non s$S rc=$?"
done
echo "SPLIT51M COMPLETE"
