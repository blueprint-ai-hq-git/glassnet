#!/usr/bin/env bash
# GENERATION METRICS FOR THE NEXT-TOKEN ARM. Predictions BEFORE the run: lens/runs/NT-DECODE-PREDICTIONS.txt
#
# FIXED 2026-11-16 16:50 after the first invocation printed COMPLETE with ZERO metrics. Two defects, both mine:
#   1. WRONG FLAGS, written from memory: --max-new does not exist (the tool uses --gen) and "--temp greedy" is invalid because greedy is a MODE,
#      not a temperature. Both runs died in argparse; my grep then hid the usage error. Violates the project's flag-reference rule: copy the
#      known-good invocation verbatim and diff it, never write flags from memory.
#   2. NO METRIC ASSERTION: the script printed COMPLETE regardless of whether any metric was captured - the exact failure class the metric-list
#      rule exists to prevent. This script now prints the metric list it intends to capture and FAILS if any line is missing.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
OUT=lens/runs/NT-DECODE.txt
: > "$OUT"
CK=lens/runs/chat/nodirect1024_nexttarget_data4m_e12_s0_best.npz
[ -f "$CK" ] || { echo "MISSING $CK" | tee -a "$OUT"; echo "NT-DECODE FAILED" | tee -a "$OUT"; exit 1; }
PROMPTS=12
EXPECT="repetition coverage kl"
echo "=== next-target generation | ckpt $CK | PROMPTS=$PROMPTS ===" | tee -a "$OUT"
echo "=== METRICS THIS SCRIPT MUST CAPTURE: $EXPECT ===" | tee -a "$OUT"
run_one () {
  local label="$1"; shift
  echo "--- decoder $label ---" | tee -a "$OUT"
  local raw; raw=$(mktemp)
  env -u PYTHONPATH -u PYTHONHOME taskset -c 6,7 nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_generate_real.py \
    --ckpt "$CK" --prompts "$PROMPTS" --gen 40 "$@" > "$raw" 2>&1
  local rc=$?
  cat "$raw" | tee -a "$OUT"
  if [ "$rc" -ne 0 ]; then echo "DECODER $label FAILED rc=$rc" | tee -a "$OUT"; rm -f "$raw"; return 1; fi
  local missing=0
  for m in $EXPECT; do
    if ! grep -qi "$m" "$raw"; then echo "MISSING METRIC: $m (decoder $label)" | tee -a "$OUT"; missing=1; fi
  done
  rm -f "$raw"
  return "$missing"
}
fail=0
run_one greedy      --mode greedy || fail=1
run_one "T=0.7"     --mode sample --temp 0.7 || fail=1
echo "=== reference: shipped 4M T=0.7 repetition 0.027 coverage 0.292 KL 17.73 | greedy 0.275 / 0.343 / 17.21 ===" | tee -a "$OUT"
if [ "$fail" -ne 0 ]; then echo "NT-DECODE FAILED (missing metrics or decoder error - see above)" | tee -a "$OUT"; exit 1; fi
echo "NT-DECODE COMPLETE" | tee -a "$OUT"
