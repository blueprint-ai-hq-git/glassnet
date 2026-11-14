#!/bin/bash
# RESUME AFTER THE EXTERNAL STOP (2026-11-14 morning)
#
# WHAT HAPPENED: d512 seed 2 was killed at 21:39:35 by an external `systemctl --user stop glassnet-expseeds4`. The trainer took a
# SIGTERM and exited 143 after epoch 6 (best 27.11 at ep4). No cron, no user timer and no script in the project or in ~/.local/bin
# issues that stop, so the caller is not identifiable from here - recorded, not explained away.
#
# WHAT THIS DOES, IN ORDER:
#   1. keeps the interrupted arm's log and history under .INTERRUPTED names (never deleted),
#   2. re-runs d512 seed 2 with the IDENTICAL flags of run_exposure_seeds_lean.sh (a 6-epoch run is not the arm),
#   3. computes the paired verdict on all six arms,
#   4. launches his split-memory test (his item 8), which is the next queued experiment.
#
# WHY A FRESH RUN AND NOT A RESUME: --no-epoch-ckpts means there is no per-epoch checkpoint to resume from, and resuming into the
# middle of a linear 0.4->0.2 decay would put the arm on a different schedule from its five siblings, which is exactly the confound
# that has already forced one correction to this comparison.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=2

mkdir -p logs/exposure
[ -f logs/exposure/d512_e9_s2.log ] && cp logs/exposure/d512_e9_s2.log logs/exposure/d512_e9_s2.INTERRUPTED-2139.log
[ -f lens/runs/chat/d512_e9_s2_history.jsonl ] && cp lens/runs/chat/d512_e9_s2_history.jsonl lens/runs/chat/d512_e9_s2.INTERRUPTED-2139_history.jsonl
echo "interrupted record preserved: $(ls -la logs/exposure/d512_e9_s2.INTERRUPTED-2139.log 2>/dev/null | awk '{print $5}') bytes"

while pgrep -x sober > /dev/null || pgrep -x RobloxPlayer > /dev/null || pgrep -x cs2 > /dev/null; do sleep 60; done
echo "free before: $(df -BG . | awk 'NR==2{print $4}')"

CHAT_DATA_DIR="$PWD/data/chat/prepared_mix_ctrl_honest" taskset -c 2,3 nice -n 19 ionice -c3 \
  .venv-gpu/bin/python3 -u lens/scripts/train_chat.py --d 512 --window 32 --epochs 9 --batch 1024 \
  --lr 0.4 --lr-decay 0.5 --lam-concept 0.3 --lam-act 0.0 --seed 2 --device gpu --assistant-only \
  --train-turn-end --direct --direct-mode tied --max-windows 2000000 --no-epoch-ckpts \
  --split-file "$PWD/data/chat/prepared_mix_ctrl_honest/split_matched_v1.npy" \
  --out "d512_e9_s2" > "logs/exposure/d512_e9_s2.log" 2>&1
echo "d512_e9_s2 rc=$? free=$(df -BG . | awk 'NR==2{print $4}')"

echo "=== now the paired verdict on all six arms ==="
bash lens/scripts/run_paired_verdict.sh
echo "=== now his split test (item 8) ==="
bash lens/scripts/run_split_mem_test.sh
echo "RESUME-NIGHT COMPLETE"
