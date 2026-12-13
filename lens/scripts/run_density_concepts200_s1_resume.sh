#!/usr/bin/env bash
# CON200 arm S1 RESUME - identical to run_density_concepts200_s1.sh, but continues an arm that was KILLED.
# WHY THIS EXISTS (2026-12-09 18:11): the first S1 launch (pid 7035, bare `bash run_density_concepts200_s1.sh`)
# died mid-epoch-19 with NO "--- train exit=" line and no traceback in
#   lens/runs/chat/DENSITY-CONCEPTS200-S1-LOG.txt
# i.e. the process group was killed from outside, not a crash. The log's last line is ep 19 (18:11:01) and
# lens/runs/chat/denscon200_s1_ep19.npz + denscon200_s1_ep19_rng.json exist, so the run is exactly recoverable:
# the trainer has --resume/--resume-ep and writes the RNG sidecar that makes the shuffle order exact
# (train_chat_prefix3_density.py:271-277, 745-750).
# Best held-out before the kill: 27.45 % ASST (by position) at epoch 17 -> lens/runs/chat/denscon200_s1_best.npz (17:56).
# LAUNCH THIS THROUGH gpu_job.sh WITH GPU_JOB_DETACH=1 so "launched" and "still running" are the same statement:
#   GPU_JOB_DETACH=1 bash lens/scripts/gpu_job.sh denscon200_s1_resume lens/scripts/run_density_concepts200_s1_resume.sh
# PRE-REGISTRATION IS UNCHANGED from S1 (PLANS.md 416.G415 / 421.C3): ASST >= 50 % cheap, <= 35 % withdraw,
# 35-50 % publish the curve and fund m = 500. VOID if the final checkpoint is not in-degree 1.34 +- 0.05 and reach 100 %.
set -u
ROOT="/run/media/yahya/HARD DISK 4/GlassNet"
cd "$ROOT" || exit 2
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
export PYTHONPATH="$ROOT:$ROOT/lens/scripts:$ROOT/lens/runs/_tmp"
export TC_CONCEPTS=chat_concepts_wide_all
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || PY=python3
"$PY" -c "import numpy" 2>/dev/null || { echo "REFUSING: no numpy in $PY" >&2; exit 3; }
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
LOG="$ROOT/lens/runs/chat/DENSITY-CONCEPTS200-S1-LOG.txt"
RESUME_CK="$ROOT/lens/runs/chat/denscon200_s1_ep19.npz"
RESUME_EP=19
[ -f "$RESUME_CK" ] || { echo "REFUSING: resume checkpoint missing: $RESUME_CK" >&2; exit 4; }
{
  echo "=== CON200-PARTITION arm S1 RESUME, start $(date '+%F %T') ==="
  echo "=== resuming from $(basename "$RESUME_CK") at epoch $RESUME_EP (first launch was killed at 18:11 with no exit line) ==="
  echo "=== pre-registration unchanged; best so far 27.45 % ASST at ep17 (denscon200_s1_best.npz) ==="
} >> "$LOG"
nice -n 19 ionice -c 3 "$PY" lens/runs/_tmp/train_chat_prefix3_density.py --d 256 --window 64 --epochs 30 \
    --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --lam-concept 0.6 --density-topk-concepts 200 --density-partition --out denscon200_s1 \
    --resume "$RESUME_CK" --resume-ep "$RESUME_EP" >> "$LOG" 2>&1
rc=$?
echo "--- train exit=$rc $(date '+%F %T')" >> "$LOG"
exit "$rc"
