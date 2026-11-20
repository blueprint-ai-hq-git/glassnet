#!/bin/bash
# Resume untied6k (the clean TIE=0 attribution test) from its last checkpoint after the GPU-fix shutdown.
# Same config as the original launch; only RESUME is added. Predictions unchanged and still pre-registered:
#   P1 ranks 50-100 above the tied baseline 0.22% | P2 top-20 >= 35.81% | P3 overall >= 21.88%
#   FALSIFIER: ranks 50-100 at or below 0.22% -> capacity is not the lever either, the line closes.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
CK=lens/runs/chat/untied6k_K8_ep${FROM:-3250}.npz
echo "=== untied6k RESUME from $CK, target 6000, $(date '+%F %T') ===" | tee lens/runs/UNTIED6K-resume.txt
[ -f "$CK" ] || { echo "RESUME SKIPPED: no checkpoint $CK" | tee -a lens/runs/UNTIED6K-resume.txt; exit 1; }
env -u PYTHONPATH -u PYTHONHOME BANK_IMPL=window K=8 TIE=0 STEPS=6000 BATCH=16 SEED=0 \
  CK_PREFIX=untied6k LOG=lens/runs/UNTIED6K-arm-resume.txt EVAL_CHUNKS=104 RESUME="$CK" \
  taskset -c 6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/scripts/train_tokmem_chat.py >> lens/runs/chain_untied6k2.out 2>&1
RC=$?
echo "trainer rc=$RC" | tee -a lens/runs/UNTIED6K-resume.txt
[ "$RC" -ne 0 ] && { echo "UNTIED6K RESUME FAILED (rc=$RC)" | tee -a lens/runs/UNTIED6K-resume.txt; exit 1; }
echo "--- trainer line vs the paired tied control ---" | tee -a lens/runs/UNTIED6K-resume.txt
grep -E 'HELD-OUT' lens/runs/UNTIED6K-arm-resume.txt | tail -2 | tee -a lens/runs/UNTIED6K-resume.txt
grep -E 'HELD-OUT' lens/runs/WIN6K-on.txt | tail -1 | tee -a lens/runs/UNTIED6K-resume.txt
echo "--- sub-band split: untied vs tied (P1/P2), draw seed printed ---" | tee -a lens/runs/UNTIED6K-resume.txt
for ck in win6kon_K8_ep6000 untied6k_K8_ep6000; do
  if [ -f "lens/runs/chat/${ck}.npz" ]; then
    echo "[$ck]" | tee -a lens/runs/UNTIED6K-resume.txt
    env -u PYTHONPATH -u PYTHONHOME NWIN=104 nice -n 19 ionice -c3 taskset -c 8,9 \
      .venv-gpu/bin/python3 -u tools/midband_split.py "lens/runs/chat/${ck}.npz" 2>&1 | grep -E 'DRAW_SEED|sub-band|^    [0-9]|r21-500|top-20 accuracy' | tee -a lens/runs/UNTIED6K-resume.txt
  else
    echo "[$ck] MISSING - cannot compare" | tee -a lens/runs/UNTIED6K-resume.txt
  fi
done
echo "UNTIED6K-RESUME COMPLETE" | tee -a lens/runs/UNTIED6K-resume.txt
