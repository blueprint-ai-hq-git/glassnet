#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# HIS ITEM 8, THIRD ATTEMPT - and this time the arm can actually differ from the control (2026-11-14 09:20)
#
# WHY ATTEMPT 2 WAS VOID: the `if a.sep_emb:` block was NESTED inside `if a.pointer:`. My arms copied COMMON from
# run_freeze_arms.sh, which does not pass --pointer, so the block never ran. Proof: the "split memory" arms matched the
# control to the decimal (held-out 56.7 / 61.3, language 17.70 / 17.62 on both seeds) and no "SEPARATE embedding" line
# appears in their logs. An arm that duplicates its control measures nothing.
#
# WHY --pointer CANNOT BE USED HERE: inside that block the trainer also sets conf_gate/amp_gate/route from the flags and
# rebuilds ptrW/Wq/Wk. Measured on this base: before training 83.0% taught / 71.0% held-out without --pointer, and
# 19.2% / 0.0% with it. Even with the new --keep-pointer-weights, flipping the gates alone drops held-out to 0.0%. So any
# arm that re-attaches the pointer destroys the ability being protected.
#
# THE FIX (made this wake, in lens/scripts/train_copy_task.py): the sep-emb block now lives OUTSIDE the pointer block and
# refuses to run silently - it either builds the table or exits with a message. Verified: `--sep-emb` alone prints
# "SEPARATE embedding ... pemb (12002, 512)" AND keeps the base at 83.0% taught / 71.0% held-out.
#
# ARMS (d512, from early_s0_ep1000, 4000 steps, language-only batches, 2 seeds):
#   A  sep      --sep-emb                  his design, now actually engaged
#   A0 control  (nothing)                  the matched control for A - same command, same seed
#   B  freeze   --freeze-extra ptrW,Wq,Wk  already measured in attempt 2: 67.2 vs 59.0 control
#
# PREDICTIONS, WRITTEN BEFORE THIS RUN:
#   P1 sanity: every arm must report before-training taught 83.0% / held-out 71.0%, and taught > 50% at step 4000.
#      seed 0 was already verified at step 0; this run re-checks it on both seeds.
#   P2 sep holds held-out copy at least 3 points above its control after 4000 language-only steps
#      (the whole claim of his design: learning must not erase what is memorised);
#   P3 sep pays no more than 0.5 points of language accuracy against that control.
# FALSIFIER: if sep is within 1 point of its control on held-out copy, the separate table does not protect memory at all
# in this configuration, and his item 8 needs a different mechanism (not a bigger or better-initialised table).
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
mkdir -p logs/split51m
while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
COMMON="--steps 4000 --batch 128 --corpus-frac 1.0 --ckpt-from lens/runs/chat/early_s0_ep1000.npz --eval-every 500 --device gpu"
RUN="nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_copy_task.py"
for S in 0 1; do
  $RUN $COMMON --seed $S --sep-emb --out sp3_sep_s$S > logs/split51m/sep3_s$S.log 2>&1; echo "sep3 s$S rc=$?"
  $RUN $COMMON --seed $S           --out sp3_ctl_s$S > logs/split51m/ctl3_s$S.log 2>&1; echo "ctl3 s$S rc=$?"
done
echo "=== P1 SANITY: did the table engage, and is the base intact? ==="
for f in logs/split51m/sep3_s*.log logs/split51m/ctl3_s*.log; do
  echo "$f | table: $(grep -c 'SEPARATE embedding' "$f") | before: $(grep -o 'before training: taught [0-9.]*% | held-out [0-9.]*%' "$f") | final: $(grep -oE 'TAUGHT [0-9.]+%  HELD-OUT [0-9.]+%' "$f" | tail -1)"
done
echo "SPLIT51M-V3 COMPLETE"
