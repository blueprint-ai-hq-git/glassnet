#!/usr/bin/env bash
# Resume the activation-sparsity probe after the machine restart, without redoing what is already done.
# State found on 2026-12-08 after reboot: lam 0 finished both epochs (21.59, 27.51), lam 0.5 finished both (21.04, 26.24),
# lam 1.0 finished epoch 1 only (20.66), lam 2.0 never started. So: finish lam 1.0 from its epoch-1 checkpoint, then run lam 2.0 whole.
# CAPS: 2 BLAS threads + 2 cores, because this machine is shared with a game and the first version of this probe took 5.4 of 12 cores.
# The pre-registered bar is unchanged: candidate only if misleading rate < 6.0% AND accuracy within 1.5 points of the lam-act 0 control.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
unset PYTHONPATH PYTHONHOME TC_CONCEPTS
ROOT="$PWD"
export PYTHONPATH="$ROOT:$ROOT/lens:$ROOT/lens/scripts"
export TC_CONCEPTS=chat_concepts_wide_all
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || { echo "REFUSING: no interpreter at $PY"; exit 1; }
LOG="$ROOT/lens/runs/chat/ACTIVATION-PROBE-LOG.txt"
COMMON="--d 256 --window 64 --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 --lam-concept 0.6 --density-topk 20 --device gpu"
echo "=== probe RESUME after restart, $(date '+%F %T') ===" >> "$LOG"
nice -n 19 ionice -c3 "$PY" "$ROOT/lens/runs/_tmp/train_chat_prefix3_density.py" $COMMON \
  --epochs 2 --lam-act 1.0 --resume "$ROOT/lens/runs/chat/probeact_lam1.0_s0_ep1.npz" --resume-ep 1 \
  --out "probeact_lam1.0_s0_res" >> "$LOG" 2>&1
echo "--- lam 1.0 resumed exit=$? $(date '+%F %T') ---" >> "$LOG"
nice -n 19 ionice -c3 "$PY" "$ROOT/lens/runs/_tmp/train_chat_prefix3_density.py" $COMMON \
  --epochs 2 --lam-act 2.0 --out "probeact_lam2.0_s0" >> "$LOG" 2>&1
echo "--- lam 2.0 exit=$? $(date '+%F %T') ---" >> "$LOG"
N=0
for T in probeact_lam0_s0 probeact_lam0.5_s0 probeact_lam1.0_s0_res probeact_lam2.0_s0; do
  [ -f "$ROOT/lens/runs/chat/${T}_best.npz" ] && N=$((N+1))
done
if [ "$N" -eq 4 ]; then echo "=== probe COMPLETE: 4 of 4 arms have a checkpoint $(date '+%F %T') ===" >> "$LOG"
else echo "=== probe FAILED: only $N of 4 arms produced a checkpoint $(date '+%F %T') ===" >> "$LOG"; fi
