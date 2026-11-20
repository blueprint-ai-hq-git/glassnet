#!/bin/bash
# Mirror the WHOLE GlassNet project onto HARD DISK 2.
#
# WHAT THIS PROTECTS AGAINST, stated because "backup" carries a lot of weight:
#   HARD DISK 1/2/3/4 are all partitions of ONE physical drive (/dev/sdc). A copy to sdc3 survives an
#   accidental delete, a bad edit, or one corrupted partition. It does NOT survive that drive dying.
#   tools/backup_offdrive.sh covers the irreplaceable part onto a DIFFERENT physical drive (sdb). Use both.
#
# THREE DEFECTS FIXED IN THIS VERSION (2026-11-18), all found by verifying instead of trusting:
#   1. NO LOCK. publish.sh launches this after every push, so several copies overlapped on one destination and
#      interfered - rsync was killed mid-walk (code 20 SIGTERM) and whole directories (tools, runs, logs) ended
#      up MISSING while the log still said COMPLETE. Now flock-serialised: a second caller exits immediately.
#   2. FALSE COMPLETION. The old script echoed "BACKUP-DISK2 COMPLETE" unconditionally. It now counts files per
#      top-level directory on both sides and prints FAILED with the shortfall, exiting non-zero.
#   3. LOG POLLUTION. rsync's progress output went into this log through `tail -5`, so per-file errors were both
#      discarded AND the progress lines drowned the log (438 KB of transfer noise). Progress now goes to its own
#      file; this log holds the summary only.
#
# Additive, resumable, NEVER deletes (no --delete anywhere).
set -uo pipefail
SRC="/run/media/yahya/HARD DISK 4/GlassNet"
DST="/run/media/yahya/HARD DISK 2/GlassNet"
LOG="$SRC/lens/runs/BACKUP-DISK2.txt"
PROG="$SRC/lens/runs/BACKUP-DISK2-progress.log"
LOCK="/tmp/glassnet-backup2.lock"
unset PYTHONPATH PYTHONHOME

[ -d "/run/media/yahya/HARD DISK 2" ] || { echo "DISK 2 NOT MOUNTED - refusing to run" | tee -a "$LOG"; exit 1; }

# one copy at a time: without this, publish hooks stack up and corrupt the destination
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another disk-2 mirror is already running - this call exits without doing anything" | tee -a "$LOG"
  exit 0
fi

if [ "${STATUS:-0}" = "1" ]; then
  # same excludes as the copy, or the report invents shortfalls for files that were never meant to be copied
  cnt() { find "$1" -type f ! -path '*/__pycache__/*' ! -name '*.pyc' 2>/dev/null | wc -l; }
  for d in docs tools scripts logs gates runs lens data glassnet; do
    a=$(cnt "$SRC/$d"); b=$(cnt "$DST/$d")
    printf "  %-8s src %7d  dst %7d  %s\n" "$d" "$a" "$b" "$([ "$a" -le "$b" ] && echo OK || echo "SHORT $((a-b))")"
  done
  exit 0
fi

COPY_START=$(date +%s)
mkdir -p "$DST"
echo "=== mirror start $(date '+%F %T') | free: $(df -h '/run/media/yahya/HARD DISK 2' | tail -1 | awk '{print $4}') ===" | tee -a "$LOG"

# -r -t preserves structure and timestamps (an NTFS target has no meaningful unix permissions)
# --partial lets an interrupted transfer resume; --info=progress2 is one aggregate line, to its own file
nice -n 19 ionice -c3 rsync -rt --partial --info=progress2 \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='*.lock' \
  "$SRC/" "$DST/" > "$PROG" 2>&1
RC=$?
tail -1 "$PROG" | cut -c1-120 | tee -a "$LOG"

# DAMAGED SOURCE FILES ARE NOT COPY FAILURES. Two files on this volume cannot be stat'd at all (EINVAL from the ntfs3
# driver - see lens/runs/DATA-DAMAGE-INVENTORY.txt), so rsync can never copy them and a naive count reports FAILED on
# every single run, forever. A check that can only fail is worse than no check. So: enumerate the unreadable files with a
# dry-run walk, subtract them from the expected count, and report the mirror COMPLETE while naming them explicitly.
DAMAGED="$SRC/lens/runs/BACKUP-DAMAGED-SOURCES.txt"
nice -n 19 ionice -c3 rsync -rt --dry-run --info=none --exclude='__pycache__' --exclude='*.pyc' \
  "$SRC/" /tmp/.rsync-dry-probe/ 2>&1 | grep 'readlink_stat' | sed 's/.*readlink_stat("//; s/") failed.*//' > "$DAMAGED"
NDAM=$(wc -l < "$DAMAGED")
echo "--- unreadable at source (cannot be copied, not a mirror failure): $NDAM ---" | tee -a "$LOG"
[ "$NDAM" -gt 0 ] && sed "s|$SRC/|    |" "$DAMAGED" | tee -a "$LOG"

# EXACT, CLASSIFIED VERIFICATION.
# Counting files per directory was too blunt: it cannot tell a copy failure from the two files this volume cannot stat,
# and it cannot tell either from files the trainers WROTE WHILE THE COPY RAN. Both of those are expected and neither is a
# mirror failure, so a count-based check reports FAILED forever on a healthy mirror - which is a check nobody can act on.
# This walks the actual difference and classifies every missing file:
#   DAMAGED  unreadable at source (EINVAL) - cannot ever be copied
#   NEWER    written after this copy started - the next run picks it up
#   GENUINE  anything else - this is the only class that means the mirror is broken
echo "--- exact verification: which files are missing, and why ---" | tee -a "$LOG"
( cd "$SRC" && find . -type f ! -path '*/__pycache__/*' ! -name '*.pyc' 2>/dev/null | LC_ALL=C sort ) > /tmp/.ver_src.txt
( cd "$DST" && find . -type f ! -path '*/__pycache__/*' ! -name '*.pyc' 2>/dev/null | LC_ALL=C sort ) > /tmp/.ver_dst.txt
LC_ALL=C comm -23 /tmp/.ver_src.txt /tmp/.ver_dst.txt > /tmp/.ver_missing.txt
NMISS=$(wc -l < /tmp/.ver_missing.txt)
NDAMAGED=0; NNEWER=0; NGENUINE=0
while IFS= read -r rel; do
  [ -z "$rel" ] && continue
  full="$SRC/${rel#./}"
  if grep -qxF "$full" "$DAMAGED" 2>/dev/null; then NDAMAGED=$((NDAMAGED+1)); continue; fi
  if [ -e "$full" ] && [ "$(stat -c %Y "$full" 2>/dev/null || echo 0)" -ge "$COPY_START" ]; then NNEWER=$((NNEWER+1)); continue; fi
  NGENUINE=$((NGENUINE+1)); echo "    GENUINE GAP: $rel" | tee -a "$LOG"
done < /tmp/.ver_missing.txt
echo "  source files: $(wc -l < /tmp/.ver_src.txt)  |  mirrored: $(wc -l < /tmp/.ver_dst.txt)  |  missing: $NMISS" | tee -a "$LOG"
echo "  of the missing: $NDAMAGED damaged at source, $NNEWER written during the copy, $NGENUINE genuine gaps" | tee -a "$LOG"

if [ "$NGENUINE" -gt 0 ]; then
  echo "BACKUP-DISK2 FAILED: $NGENUINE files genuinely missing. The mirror is NOT complete." | tee -a "$LOG"
  exit 1
fi
echo "BACKUP-DISK2 COMPLETE $(date '+%F %T') - every readable, non-newer file is mirrored ($NDAMAGED unreadable at source, $NNEWER newer than this run)" | tee -a "$LOG"
