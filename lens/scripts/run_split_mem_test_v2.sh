#!/bin/bash
# HIS ITEM 8, TESTED PROPERLY (rewritten 2026-11-14 09:10 - the first attempt was VOID, see below)
#
# WHY THE FIRST ATTEMPT WAS VOID: I wrote the invocation from memory instead of copying the reference, and got two flags wrong:
#   mine:     --corpus-frac 0.5 --ckpt-from lens/runs/chat/matched_d512_s0_best.npz   (a LANGUAGE checkpoint)
#   reference: --corpus-frac 1.0 --ckpt-from lens/runs/chat/early_s0_ep1000.npz       (a COPY-capable base)
# The signature gave it away: all six arms reported TAUGHT copy 0.0%, which is impossible for a learnable copy task. This project
# has already measured that language training destroys copying (held-out 71.0 -> 45.8, docs/COPY-DECAY-CURVE.md), so starting a copy
# experiment from a language checkpoint cannot work. The void logs are kept as logs/split51m/*.VOID-wrong-base.log.
#
# WHAT HE ASKED FOR (his item 8): a small separated memorisation part plus a learning part that keeps aligning, so learning cannot
# erase what was memorised, and the dictionary can grow by composing pieces.
#
# WHAT EXISTS: --sep-emb builds a real separate table (m.pemb, V x D) in lens/scripts/train_copy_task.py and lens/model.py uses it
# for the pointer and readout path (lines 375-395). Evidence already in hand: the memory-split toy test kept memory at 100% while the
# joint model fell 100% -> 3.9%, and freezing the pointer matrices protects copy by +2.07 points for -0.79 language.
#
# ARMS (d512, from early_s0_ep1000, 4000 steps, language-only batches, 2 seeds each):
#   A sep_mem   --sep-emb                  his design: memory has its own space
#   B freeze    --freeze-extra ptrW,Wq,Wk  the current best protection (+2.07 copy / -0.79 language)
#   C none      nothing                    control
#
# PREDICTIONS, WRITTEN BEFORE THIS RUN:
#   P1 sep_mem holds held-out copy within 1 point of freeze;
#   P2 sep_mem costs LESS language than freeze, because freezing blocks gradient on shared weights while a separate table leaves
#      the shared path trainable;
#   P3 both A and B beat the unprotected control on held-out copy by at least 1.5 points;
#   P4 sanity: every arm must show TAUGHT copy above 50% at step 4000. If any arm reports taught 0.0%, the arm is VOID and no
#      conclusion may be drawn from it - that is the check that would have caught the first attempt.
# FALSIFIER: if sep_mem is more than 1 point WORSE than freeze on held-out copy, his split does not protect memory better than the
# cheap approach and needs a different mechanism, not a bigger table.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/split51m
while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
# COMMON copied VERBATIM from lens/scripts/run_freeze_arms.sh, which produced the known-good freeze numbers
COMMON="--steps 4000 --batch 128 --corpus-frac 1.0 --ckpt-from lens/runs/chat/early_s0_ep1000.npz --eval-every 500 --device gpu"
RUN="nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py"
for S in 0 1; do
  $RUN $COMMON --seed $S --sep-emb                --out sp2_sep_s$S > logs/split51m/sep2_s$S.log 2>&1; echo "sep s$S rc=$?"
  $RUN $COMMON --seed $S --freeze-extra ptrW,Wq,Wk --out sp2_frz_s$S > logs/split51m/frz2_s$S.log 2>&1; echo "frz s$S rc=$?"
  $RUN $COMMON --seed $S                            --out sp2_non_s$S > logs/split51m/non2_s$S.log 2>&1; echo "non s$S rc=$?"
done
echo "=== P4 SANITY: taught copy must be above 50% in every arm ==="
for f in logs/split51m/*2_s*.log; do
  echo "$f -> $(grep -oE 'TAUGHT [0-9.]+%' "$f" | tail -1)"
done
echo "SPLIT51M-V2 COMPLETE"
