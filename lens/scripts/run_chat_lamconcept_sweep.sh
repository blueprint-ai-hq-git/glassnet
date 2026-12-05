#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # resolved from this file, no machine path
# DOES CONCEPT SUPERVISION SET CHAT CONCEPT HONESTY? lam-concept sweep, 3 arms.
#
# WHY THIS IS THE NEXT QUESTION. Two explanations for chat concept dishonesty have now been measured and eliminated:
#   * redundant labels in VOCABULARY - chat concepts share almost no words (worst jaccard 0.08, docs/history/CHAT-CONCEPT-OVERLAP.md)
#   * redundant labels IN EFFECT - max pairwise phi 0.415 and that one was a single shared token, now fixed
#     (docs/history/CHAT-CONCEPT-CORRELATION.md)
# So the labels are clean and the remaining suspect is TRAINING PRESSURE - the same lever that governed honesty on the image line,
# where alpha (concept supervision) set concept fidelity and lam (L1) set rule structure (CONCEPT-ALPHA-HONESTY.md, ALPHA-CLEAN-SWEEP.md).
# On chat the analogous knob is --lam-concept. This sweeps it and watches the trainer's OWN fidelity audit (n_pass/n_concepts).
#
# INVOCATION: copied VERBATIM from lens/scripts/run_dropunk_d1024.sh (the project rule is to copy a known-good reference and diff,
# never write flags from memory). Changes, and only these: --d 1024 -> 512, --epochs 9 -> 2, --max-windows 2000000 -> 600000,
# --lam-concept varied, --out tag varied. --drop-unk is KEPT because the reference arm has it.
#
# PREDICTIONS, WRITTEN BEFORE THE RUN:
#   P1  the fidelity pass count RISES with lam-concept: pass(0.6) >= pass(0.3) >= pass(0.1). If concept pressure is the honesty knob
#       on chat as it is on images, more pressure should mean more concepts passing their own-name audit.
#   P2  validation accuracy FALLS as lam-concept rises, and the total drop from 0.1 to 0.6 is at most 3 points at 2 epochs.
#   P3  no arm collapses: every arm's VAL accuracy is within 5 points of the best arm's.
# FALSIFIER: if the pass count is IDENTICAL across all three arms, chat concept honesty is NOT governed by supervision pressure -
# which would contradict what the image line measured - and the lever must be the concept-to-rule wiring or the architecture, not
# alpha/lam. That negative result would be reported as plainly as a positive one.
#
# Runs one arm at a time on ONE GPU, refuses to start while a game is running, and re-checks before every arm.
set -uo pipefail
cd "$ROOT" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/CHAT-LAMCONCEPT-SWEEP.txt
mkdir -p logs/exposure
: > "$OUT"

game_running() { pgrep -x sober >/dev/null || pgrep -x RobloxPlayer >/dev/null || pgrep -x cs2 >/dev/null; }

for LAM in 0.1 0.3 0.6; do
  if game_running; then
    echo "SKIP: a game is running, not starting lam-concept $LAM (re-queue this script)" | tee -a "$OUT"
    exit 0
  fi
  TAG="lamconc_${LAM/./p}"
  echo "=== lam-concept $LAM -> $TAG ===" | tee -a "$OUT"
  CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
    .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 2 --batch 512 \
    --lr 0.4 --lr-decay 0.5 --lam-concept "$LAM" --lam-act 0.0 --seed 0 --device gpu --assistant-only \
    --train-turn-end --direct --direct-mode tied --max-windows 600000 --drop-unk --no-epoch-ckpts \
    --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
    --out "$TAG" > "logs/exposure/$TAG.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "ARM FAILED rc=$rc  (see logs/exposure/$TAG.log)" | tee -a "$OUT"
    tail -5 "logs/exposure/$TAG.log" | tee -a "$OUT"
    continue
  fi
  grep -E "final VAL|-> [0-9]+/[0-9]+ pass|concepts [0-9]+/[0-9]+" "logs/exposure/$TAG.log" | tail -3 | tee -a "$OUT"
done

echo "" | tee -a "$OUT"
echo "=== summary ===" | tee -a "$OUT"
for LAM in 0.1 0.3 0.6; do
  TAG="lamconc_${LAM/./p}"
  F="logs/exposure/$TAG.log"
  [ -f "$F" ] || { echo "lam $LAM : no log"; continue; }
  ACC=$(grep -oE "final VAL ppl [0-9.]+ *acc [0-9.]+%" "$F" | tail -1 | grep -oE "acc [0-9.]+%" || echo "acc ?")
  PASS=$(grep -oE "concepts [0-9]+/[0-9]+" "$F" | tail -1 || echo "pass ?")
  echo "lam $LAM : $ACC | $PASS" | tee -a "$OUT"
done
echo "CHAT-LAMCONCEPT-SWEEP COMPLETE" | tee -a "$OUT"
