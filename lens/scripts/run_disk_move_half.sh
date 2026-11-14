#!/bin/bash
# MOVE HALF THE OLD CHECKPOINTS TO HARD DISK 2 AND KEEP HALF HERE (Yahya's instruction, 2026-11-14)
# His words: "Just move half of the part and keep half on that".
# Method: tools/archive_old_runs.py --dest <HARD DISK 2> --limit-gb 74 --remove-source
# It writes a sha256 manifest BEFORE copying, verifies every copied file, and only then removes the local copies.
# If any verification fails it removes nothing. Current lines, *_best.npz, *_final.npz and all logs/documents are never touched.
cd "/run/media/yahya/HARD DISK 4/GlassNet" || exit 1
unset PYTHONPATH PYTHONHOME
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u tools/archive_old_runs.py \
  --dest "/run/media/yahya/HARD DISK 2/GlassNet-archive" --limit-gb 74 --remove-source \
  > lens/runs/DISK-MOVE-HALF.log 2>&1
echo "move rc=$?"
tail -3 lens/runs/DISK-MOVE-HALF.log
df -BG . | tail -1
echo "DISK-MOVE-HALF COMPLETE"
