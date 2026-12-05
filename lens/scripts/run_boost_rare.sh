#!/bin/bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# THE DIAL IS CHARACTERISED. TARGET THE TWO CONCEPTS THAT ACTUALLY FAIL.
#
# MEASURED on readable d512, seed 0, uniform activation pressure (lens/runs/CONCEPT-ACT.txt + CONCEPT-ACT2.txt):
#   lam-act   pass     mean AUROC   mean fire   failing
#   0.0      30/36      0.6886        47.4%     is_a_list, mentions_a_name, mentions_a_quantity, mentions_body, mentions_family, mentions_sport
#   0.3      32/36      0.7038        36.2%     mentions_a_name, mentions_a_quantity, mentions_body, mentions_sport
#   1.0      34/36      0.7370        20.1%     mentions_body, mentions_sport
#   1.5      34/36      0.7573        14.2%     mentions_body, mentions_sport
#   2.0      32/36      0.7767        10.5%     mentions_a_quantity, mentions_body, mentions_sport, mentions_time
#
# Predictions for conceptact2, scored: P1 (AUROC >= 0.76 at 2.0) HELD at 0.7767. P2 (no NEW failures) FAILED - two new ones appeared at 2.0. P3 (>= 35/36) FAILED.
# The falsifier (AUROC not above 0.7370) did NOT fire, so the dial is not saturated in AUROC - but the PASS COUNT peaked at 34/36 and fell, which is exactly the
# mechanism the arm predicted: uniform pressure that keeps climbing stops helping the rare concepts and starts suppressing the COMMON ones (mentions_a_quantity
# has 13.9% support and started failing at 2.0).
#
# So uniform pressure is finished as a mechanism. The next step is the one the falsifier branch named: PER-CONCEPT positive weighting, aimed only at the two
# concepts that fail at every pressure - mentions_body (1.32% support) and mentions_sport (1.43%). The trainer already supports it via TALK_BOOST=name:mult.
#
# THIS ARM: lam-act 1.5 (the best pass count AND the better AUROC at that count) + TALK_BOOST="mentions_body:3,mentions_sport:3".
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1 pass count reaches 36/36 - the two boosted concepts pass
#   P2 no concept that passed at lam-act 1.5 fails now (means AUROC stays >= 0.7573 within noise, and the failing set shrinks, not moves)
#   P3 the two boosted concepts' firing rates rise toward their true support (1.32%, 1.43%) instead of staying far below it
# FALSIFIER: mentions_body and mentions_sport still fail at 3x boost. Then per-concept weighting is not the mechanism either, and per this project's doctrine a concept
# that cannot be made label-honest is DROPPED rather than forced: the next report becomes 34/34 = 100% honest on a concept set of the 34 that can be verified.
#
# Queued behind glassnet-memchan so the machine is never oversubscribed.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
while systemctl --user is-active --quiet glassnet-memchan; do sleep 30; done
OUT=lens/runs/BOOST-RARE.txt
: > "$OUT"
echo "=== readable d512, lam-act 1.5 + pos_weight x3 on mentions_body and mentions_sport, seed 0 ===" | tee -a "$OUT"
export OPENBLAS_NUM_THREADS=4 TALK_BOOST="mentions_body:3,mentions_sport:3"
CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 8,9,10,11 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 3 --batch 1024 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 1.5 --seed 0 --device gpu --assistant-only \
  --train-turn-end --max-windows 2000000 \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out boostrare_d512_s0 >> lens/runs/BOOST-RARE-TRAIN.log 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then echo "ARM FAILED rc=$rc" | tee -a "$OUT"; tail -20 lens/runs/BOOST-RARE-TRAIN.log | tee -a "$OUT"; exit 1; fi
grep -E "BOOST concept" lens/runs/BOOST-RARE-TRAIN.log | tee -a "$OUT"
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/concept_label_audit.py \
  "lens/runs/chat/boostrare_d512_s0_best.npz" "lens/runs/chat/matched_d512_s0_best.npz" 2>&1 \
  | grep -E "readable-only|mean AUROC|mean fire rate|failing in readable only" | tee -a "$OUT"
echo "BOOST-RARE COMPLETE" | tee -a "$OUT"
