#!/bin/bash
# Drive health, in two halves: everything readable WITHOUT a password, then the root-only commands to paste.
#
# Run:  bash tools/check_drives.sh
#
# Why the split exists: SMART data and ntfsfix both need root, and this agent does not type or ask for passwords. The bottom of this
# output prints the exact lines to paste into a terminal, so nothing has to be remembered.
set -uo pipefail
unset PYTHONPATH PYTHONHOME

echo "======================= NO PASSWORD NEEDED ======================="
echo
echo "--- physical drives (model / serial / size) ---"
lsblk -d -o NAME,MODEL,SERIAL,SIZE,ROTA,TRAN | grep -E 'NAME|sd'
echo
echo "--- partitions, filesystems, free space ---"
df -h | grep -E 'Filesystem|/run/media'
echo
echo "--- mount flags (look for 'force': it means the volume is not clean) ---"
for m in 1 2 3 4; do
  d="/run/media/yahya/HARD DISK $m"
  printf 'DISK %s: ' "$m"; mount | grep -o "on $d type [a-z0-9]* ([^)]*)" | head -1
done
echo
echo "--- kernel complaints this boot (MFT = directory-record inconsistency; I/O error = hardware) ---"
journalctl -k -b --no-pager 2>/dev/null | grep -icE 'ntfs3\(sdc[0-9]\): MFT' | sed 's/^/  MFT sequence mismatches: /'
journalctl -k -b --no-pager 2>/dev/null | grep -oE 'ntfs3\(sdc[0-9]\): MFT' | sort | uniq -c | sed 's/^/  /'
echo "  I/O errors:"
journalctl -k -b --no-pager 2>/dev/null | grep -iE 'i/o error|critical medium|medium error|unrecovered read' | tail -5 | sed 's/^/    /'
echo
echo "--- quick read speed per partition (non-destructive, 256 MB) ---"
for m in 1 2 3 4; do
  d="/run/media/yahya/HARD DISK $m"
  f=$(find "$d" -maxdepth 2 -type f -size +50M 2>/dev/null | head -1)
  if [ -n "$f" ]; then printf '  DISK %s: ' "$m"; dd if="$f" of=/dev/null bs=1M count=256 2>&1 | tail -1 | sed 's/.*, //'; fi
done

echo
echo "======================= NEEDS YOUR PASSWORD ======================="
cat <<'EOS'

Copy-paste these yourself. Nothing here is destructive unless marked.

(1) THE DRIVE'S OWN HEALTH AND WEAR - this is the ONLY thing that answers "how much life is left":

      sudo smartctl -H /dev/sdc
      sudo smartctl -a /dev/sdc

      sudo smartctl -H /dev/sdb
      sudo smartctl -a /dev/sdb

    Read these lines:
      SMART overall-health self-assessment test result: PASSED | FAILED
      Reallocated_Sector_Ct     raw value 0 = good, growing = bad
      Current_Pending_Sector     raw value 0 = good, ANY nonzero = bad sectors waiting
      Offline_Uncorrectable      raw value 0 = good
      Percentage used / Wear_Leveling... (SSDs only; these are spinning disks)
      Power_On_Hours             how long the drive has run

    A real surface test (about 2 minutes for a short one, read-only, safe while mounted):

      sudo smartctl -t short /dev/sdc
      # wait ~2 minutes, then:
      sudo smartctl -l selftest /dev/sdc

(2) THE FILESYSTEM REPAIR - only AFTER the disk-2 copy has finished and the trainers are stopped.
    ntfsfix cannot repair a mounted volume, and a half-repaired NTFS holding your only copy is worse than a dirty one.

      # stop anything writing to the project first
      systemctl --user stop 'glassnet-*'

      # dry run: reports what it sees, changes nothing
      sudo ntfsfix -n /dev/sdc5

      # the actual repair (this writes - it clears the dirty flag and fixes some inconsistencies)
      sudo ntfsfix /dev/sdc5

    LIMIT, stated plainly: ntfsfix is NOT chkdsk. It fixes the dirty flag and simple inconsistencies; it cannot rebuild
    a damaged MFT the way Windows chkdsk /f can. If you can reach Windows, chkdsk is the stronger repair.

(3) WHAT "HEALTH" MEANS HERE, so the numbers are not misread:
      MFT sequence mismatches  = filesystem bookkeeping damage. Fixable, and a copy of the data protects you.
      SMART reallocated/pending = physical surface wear. NOT fixable, and it is what "10% left" would actually mean.
    We have measured only the first kind so far. The second kind is still unknown.
EOS
