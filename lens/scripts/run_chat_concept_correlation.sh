#!/usr/bin/env bash
# Chat concept co-occurrence check. CPU-only, but it loads the 1.1 GB token-id file, so run it only when no game is up.
# Predictions are in the tool's own header. Launcher: run_next_queued.sh (respects the game rule).
set -uo pipefail
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/chat_concept_correlation.py 2>&1 | tee lens/runs/CHAT-CONCEPT-CORRELATION.txt
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then echo "CHAT-CONCEPT-CORRELATION FAILED rc=$rc"; exit "$rc"; fi
echo "CHAT-CONCEPT-CORRELATION COMPLETE"
