#!/usr/bin/env bash
# CALIBRATION PROBE: does penalising concept ACTIVATIONS remove the misleading-activation effect?
# PRE-REGISTERED BEFORE ANY RUN (2026-12-08 10:05):
#   Baseline to beat is the same arm with --lam-act 0: 2-epoch accuracy and misleading rate measured the same way.
#   A value is a CANDIDATE only if BOTH hold at 2 epochs:
#     (a) misleading rate of loud concepts < 6.0%  (the lam-act 0 arms sit at 12.0% at 20 wires, 0.48% at 42 wires)
#     (b) accuracy no more than 1.5 points below the --lam-act 0 control at the same epoch count
#   If no value passes, the honest reading is that this lever is too blunt and the probe is reported as such.
#   Nothing here is a claim; 2 epochs is a probe, not a result. A pass earns one 30-epoch arm, nothing more.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
unset PYTHONPATH PYTHONHOME
ROOT="$PWD"
# the trainer imports chat_concepts from lens/scripts, so PYTHONPATH must be rebuilt after the unset above. The first version of this script
# cleared it and never re-exported, so all four runs died in 1 second with ModuleNotFoundError and the probe reported "complete" with no runs.
export PYTHONPATH="$ROOT:$ROOT/lens:$ROOT/lens/scripts"
# the machine is shared with a game on the same CPU, so background arms are capped to 2 BLAS threads (matching the OMP/MKL caps the older
# known-good launchers set). Without this a numpy matmul takes every core and the game drops to 20 fps.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CHAT_DATA_DIR="$ROOT/data/chat/prepared_bpe" TC_CONCEPTS=chat_concepts_wide_all
PY="$ROOT/.venv-gpu/bin/python3"; [ -x "$PY" ] || { echo "REFUSING: no interpreter at $PY"; exit 1; }
LOG="$ROOT/lens/runs/chat/ACTIVATION-PROBE-LOG.txt"
echo "=== activation-sparsity probe v2 (PYTHONPATH fixed), start $(date '+%F %T') ===" >> "$LOG"
for LAM in 0 0.5 1.0 2.0; do
  echo "--- lam-act $LAM ---" >> "$LOG"
  nice -n 19 ionice -c3 "$PY" "$ROOT/lens/runs/_tmp/train_chat_prefix3_density.py" \
    --d 256 --window 64 --epochs 2 --batch 32 --assistant-only --opt relgrad --opt-lr 0.4 --seed 0 --max-windows 400000 \
    --lam-concept 0.6 --density-topk 20 --lam-act "$LAM" --device cpu --out "probeact_lam${LAM}_s0" >> "$LOG" 2>&1
  echo "--- lam-act $LAM exit=$? $(date '+%F %T') ---" >> "$LOG"
done
N=0; for L in 0 0.5 1.0 2.0; do [ -f "$ROOT/lens/runs/chat/probeact_lam${L}_s0_best.npz" ] && N=$((N+1)); done
if [ "$N" -eq 4 ]; then echo "=== probe COMPLETE: 4 of 4 runs produced a checkpoint $(date '+%F %T') ===" >> "$LOG"
else echo "=== probe FAILED: only $N of 4 runs produced a checkpoint $(date '+%F %T') ===" >> "$LOG"; fi
