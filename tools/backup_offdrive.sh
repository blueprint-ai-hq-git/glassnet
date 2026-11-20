#!/bin/bash
# A REAL off-drive backup of the part of GlassNet that cannot be regenerated.
#
# WHY THIS IS SEPARATE FROM THE DISK-2 MIRROR
#   HARD DISK 1/2/3/4 are all partitions of ONE physical drive (/dev/sdc, WDC WD20EZAZ). sdb is a DIFFERENT drive (ST1000LM035), and
#   "AI models" on sdb5 has ~100G free. The project is 166G, but almost all of it regenerates:
#       123G  lens/runs  training checkpoints (regenerable at the cost of many hours)
#        38G  data       the prepared corpus (re-derivable)
#   What cannot be regenerated is the reasoning: code, docs, measured results, logs, gate reports. That is well under 1G.
#
#   This copies an EXPLICIT LIST rather than using --exclude patterns, because rsync with excludes still walks the whole 166G tree to
#   decide what to skip, which took over 5 minutes on this NTFS volume while training was running. Listing what we want is O(small).
#
# Additive, resumable, never deletes. Safe to run while training.
set -uo pipefail
SRC="/run/media/yahya/HARD DISK 4/GlassNet"
DST="/run/media/yahya/AI models/GlassNet-safecopy"
LOG="$SRC/lens/runs/BACKUP-OFFDRIVE.txt"
unset PYTHONPATH PYTHONHOME

[ -d "/run/media/yahya/AI models" ] || { echo "sdb target not mounted - refusing" | tee -a "$LOG"; exit 1; }
mkdir -p "$DST"
echo "=== off-drive backup start $(date '+%F %T') ===" | tee -a "$LOG"

copy_dir() {
  local rel="$1"
  if [ -d "$SRC/$rel" ]; then
    mkdir -p "$DST/$rel"
    nice -n 19 ionice -c3 rsync -rt --partial "$SRC/$rel/" "$DST/$rel/" 2>/dev/null
    echo "  $rel: $(du -sh "$DST/$rel" 2>/dev/null | cut -f1) ($(find "$DST/$rel" -type f 2>/dev/null | wc -l) files)" | tee -a "$LOG"
  fi
}

for rel in docs tools scripts logs gates runs publish_staging lens/scripts lens/tests; do copy_dir "$rel"; done

# the lens package modules themselves (no checkpoints live here)
mkdir -p "$DST/lens"
for f in "$SRC"/lens/*.py; do [ -f "$f" ] && cp -u "$f" "$DST/lens/" 2>/dev/null; done
echo "  lens/*.py: $(find "$DST/lens" -maxdepth 1 -name '*.py' | wc -l) files" | tee -a "$LOG"

# every text result under lens/runs - the measured history - and none of the .npz checkpoints
mkdir -p "$DST/lens/runs"
( cd "$SRC/lens/runs" && find . -maxdepth 2 -type f \( -name '*.txt' -o -name '*.md' -o -name '*.json' -o -name '*.csv' -o -name '*.jsonl' -o -name '*.log' \) -printf '%P\0' 2>/dev/null \
  | nice -n 19 ionice -c3 rsync -rt --partial --from0 --files-from=- "$SRC/lens/runs/" "$DST/lens/runs/" 2>/dev/null )
echo "  lens/runs text results: $(find "$DST/lens/runs" -type f 2>/dev/null | wc -l) files, $(du -sh "$DST/lens/runs" 2>/dev/null | cut -f1)" | tee -a "$LOG"

# root-level files only (LICENSE, README, DATA_LICENSES.md, requirements, top-level scripts)
for f in "$SRC"/*; do
  [ -f "$f" ] && cp -u "$f" "$DST/" 2>/dev/null
done
echo "  root files: $(find "$DST" -maxdepth 1 -type f | wc -l)" | tee -a "$LOG"

echo "=== OFFDRIVE TOTAL: $(du -sh "$DST" 2>/dev/null | cut -f1), $(find "$DST" -type f 2>/dev/null | wc -l) files ===" | tee -a "$LOG"
echo "OFFDRIVE-BACKUP COMPLETE $(date '+%F %T')" | tee -a "$LOG"
