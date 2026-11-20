#!/usr/bin/env bash
# Reference model bits-per-character, ready to run the moment it is approved.
# WHY A SCRIPT: the launch was blocked once by the approval gate when issued inline. A project script file is the sanctioned launch path here, and this one
# asserts the metric it needs instead of trusting a filter - the failure class that emptied a decode arm earlier this week.
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
OUT=lens/runs/REFERENCE-PPL.txt
: > "$OUT"
MODEL=data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
TEXT=data/models/val_text.txt
[ -f "$MODEL" ] || { echo "MISSING MODEL $MODEL" | tee -a "$OUT"; exit 1; }
[ -f "$TEXT" ] || { echo "MISSING TEXT $TEXT" | tee -a "$OUT"; exit 1; }
CHARS=$(wc -c < "$TEXT")
echo "=== reference perplexity | model $(basename $MODEL) | text $CHARS chars ===" | tee -a "$OUT"
echo "=== METRIC THIS SCRIPT MUST CAPTURE: final PPL estimate ===" | tee -a "$OUT"
raw=$(mktemp)
nice -n 19 ionice -c3 /home/yahya/llama.cpp/build/bin/llama-perplexity \
  -m "$MODEL" -f "$TEXT" -c 512 --chunks 12 -t 4 > "$raw" 2>&1
rc=$?
grep -iE "final estimate|PPL =|tokens" "$raw" | tail -6 | tee -a "$OUT"
if [ "$rc" -ne 0 ]; then echo "RUN FAILED rc=$rc" | tee -a "$OUT"; tail -5 "$raw" | tee -a "$OUT"; rm -f "$raw"; echo "REFERENCE-PPL FAILED" | tee -a "$OUT"; exit 1; fi
if ! grep -qi "final estimate" "$raw"; then echo "MISSING METRIC: final estimate" | tee -a "$OUT"; tail -5 "$raw" | tee -a "$OUT"; rm -f "$raw"; echo "REFERENCE-PPL FAILED" | tee -a "$OUT"; exit 1; fi
PPL=$(grep -i "final estimate" "$raw" | grep -oE "[0-9]+\.[0-9]+" | tail -1)
TOKS=$(grep -iE "^tokens:" "$raw" | grep -oE "[0-9]+" | tail -1)
rm -f "$raw"
if [ -z "${PPL:-}" ]; then echo "could not parse PPL" | tee -a "$OUT"; echo "REFERENCE-PPL FAILED" | tee -a "$OUT"; exit 1; fi
env -u PYTHONPATH -u PYTHONHOME taskset -c 0,1 .venv-gpu/bin/python3 - "$PPL" "$CHARS" "${TOKS:-0}" <<'PY' 2>&1 | tee -a "$OUT"
import sys, math
ppl = float(sys.argv[1]); chars = int(sys.argv[2]); toks = int(sys.argv[3]) if sys.argv[3] not in ("", "0") else None
bpt = math.log2(ppl)
print("RESULT reference perplexity (BPE tokens): %.4f" % ppl)
print("RESULT reference bits per token: %.4f" % bpt)
if toks:
    bpc = bpt / (chars / toks)
    print("RESULT reference tokens: %d | chars/token %.3f" % (toks, chars / toks))
    print("RESULT reference bits per character: %.6f" % bpc)
    print("COMPARE ours 2.173149 bits/character -> reference is %+.1f%% vs ours" % (100 * (bpc - 2.173149) / 2.173149))
else:
    print("RESULT tokens not parsed - bits per character cannot be computed, report bits per token only")
PY
echo "REFERENCE-PPL COMPLETE" | tee -a "$OUT"
