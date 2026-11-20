#!/usr/bin/env bash
# DECODE GATE FOR THE lam 0.5 ARM. Its VAL 26.52% clears the VAL half of the promotion criterion (>=25.2); the coverage half decides.
# Criterion fixed in lens/runs/LAM-NEXT-PREDICTIONS.txt BEFORE the arm ran: promotable only if coverage >= 0.27 AND VAL >= 25.2.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/LAM05-DECODE.txt
: > "$OUT"
CK=lens/runs/chat/nodirect1024_nexttarget_lam0.5_data4m_e12_s0_best.npz
[ -f "$CK" ] || { echo "MISSING $CK" | tee -a "$OUT"; echo "LAM05-DECODE FAILED" | tee -a "$OUT"; exit 1; }
echo "=== lam 0.5 decode | ckpt $CK | PROMPTS=12 | gen 40 ===" | tee -a "$OUT"
echo "=== METRICS THIS SCRIPT MUST CAPTURE: repetition coverage kl ===" | tee -a "$OUT"
fail=0
for SPEC in "greedy:--mode greedy" "T0.7:--mode sample --temp 0.7"; do
  LBL="${SPEC%%:*}"; ARGS="${SPEC#*:}"
  echo "--- decoder $LBL ---" | tee -a "$OUT"
  raw=$(mktemp)
  env -u PYTHONPATH -u PYTHONHOME taskset -c 6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_real.py \
    --ckpt "$CK" --prompts 12 --gen 40 $ARGS > "$raw" 2>&1
  rc=$?
  grep -iE 'repetition|self_repeat|coverage|KL\(' "$raw" | tee -a "$OUT"
  if [ "$rc" -ne 0 ]; then echo "DECODER $LBL FAILED rc=$rc" | tee -a "$OUT"; head -3 "$raw" | tee -a "$OUT"; fail=1; fi
  for m in repetition coverage kl; do grep -qi "$m" "$raw" || { echo "MISSING METRIC: $m ($LBL)" | tee -a "$OUT"; fail=1; }; done
  rm -f "$raw"
done
echo "=== REFERENCE: shipped 24.58%% coverage 0.292 rep 0.027 KL 17.73 | next-target lam1.0 coverage 0.173 | PROMOTE IF coverage >= 0.27 ===" | tee -a "$OUT"
if [ "$fail" -ne 0 ]; then echo "LAM05-DECODE FAILED" | tee -a "$OUT"; exit 1; fi
echo "LAM05-DECODE COMPLETE" | tee -a "$OUT"
