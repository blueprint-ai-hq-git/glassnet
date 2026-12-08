#!/usr/bin/env bash
# Prints the newest thinking-face output so the worker reads it BEFORE acting.
# Why this exists: yesterday's two mistakes (a premature "published" claim, and label text leaking into python args) were made with a think
# log sitting unread in the tree. The thinking face was writing; nothing forced the worker to read. This is that missing link.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
echo "=== newest THINK-LOG.txt (tail 30) ==="
tail -30 lens/runs/THINK-LOG.txt 2>/dev/null || echo "no think log"
echo
f=$(ls -t lens/runs/ROUND-THINK-*.md 2>/dev/null | head -1)
if [ -n "$f" ]; then echo "=== $f (head 40) ==="; head -40 "$f"; fi
