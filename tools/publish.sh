#!/usr/bin/env bash
# The only sanctioned way to push this repo. Runs the PII gate FROM THE PROJECT DIR (the gate lives here, not in the public tree) and refuses to push on any
# hit. Added 2026-11-17 after a push went out with a HIGH personal-name hit because the gate and the push were chained without checking the result.
set -uo pipefail
PROJ="/run/media/yahya/HARD DISK 4/GlassNet"
PUB="/home/yahya/glassnet-public-prep"
MSG="${1:?commit message required}"
cd "$PROJ" || exit 1
GATE=$(env -u PYTHONPATH -u PYTHONHOME python3 tools/check_pii.py "$PUB" 2>&1)
if ! echo "$GATE" | grep -q "HITS: none"; then
  echo "PUBLISH REFUSED - PII gate did not pass:"
  echo "$GATE" | sed -n '/HITS/,$p' | head -20
  exit 1
fi
echo "PII gate: HITS: none"
cd "$PUB" || exit 1
git add -A || exit 1
git commit -q -m "$MSG" || echo "(nothing to commit)"
git push origin main 2>&1 | tail -2
git ls-remote origin main | cut -c1-12

# ---------------------------------------------------------------------------------------------------
# MIRROR TO HARD DISK 2 (Yahya's request, 2026-11-18): every push also carries the new files over to the
# backup copy, so a shutdown never leaves the backup behind.
# Incremental by construction - rsync only transfers what is missing or changed, so after the first full
# mirror this costs seconds. It runs even if the push failed, because a backup should not depend on
# GitHub being reachable; and it can never delete anything on either side.
# NOTE ON WHAT THIS IS: HARD DISK 1/2/3/4 are all partitions of ONE physical drive (/dev/sdc), so this
# survives a mistake, a bad edit or a corrupted partition - it does NOT survive that drive dying.
# ---------------------------------------------------------------------------------------------------
if [ -d "/run/media/yahya/HARD DISK 2" ]; then
  echo "[publish] mirroring new files to HARD DISK 2"
  bash tools/backup_disk2.sh >/dev/null 2>&1 &
  echo "[publish] disk-2 mirror started (background, incremental)"
else
  echo "[publish] HARD DISK 2 not mounted - mirror skipped, backup is now BEHIND"
fi
# The off-drive copy on sdb5 is the one that survives this physical drive dying, so it must not fall behind
# either. Incremental and cheap: it copies an explicit list, so it never walks the 166G tree.
if [ -d "/run/media/yahya/AI models" ]; then
  bash tools/backup_offdrive.sh >/dev/null 2>&1 &
  echo "[publish] off-drive safe copy started (background, incremental)"
else
  echo "[publish] sdb target not mounted - OFF-DRIVE COPY IS NOW BEHIND"
fi
