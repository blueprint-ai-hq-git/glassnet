"""Report whether the live trainer still matches the copy under version control.

WHY: lens/runs/_tmp/train_chat_prefix3.py cannot be committed (lens/runs is gitignored), so the tracked copy
lens/scripts/train_chat_prefix3_ARCHIVED.py is what git can recover. An archive that silently drifts from the live file is worse
than no archive - it looks authoritative and describes a model nobody is running. This compares the two by sha256 and says plainly
which one is newer.
"""
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE = os.path.join(ROOT, "lens", "runs", "_tmp", "train_chat_prefix3.py")
ARCH = os.path.join(ROOT, "lens", "scripts", "train_chat_prefix3_ARCHIVED.py")


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


if not os.path.exists(LIVE):
    print("MISSING live trainer: %s" % LIVE)
    sys.exit(1)
if not os.path.exists(ARCH):
    print("MISSING archived copy: %s" % ARCH)
    sys.exit(1)
a, b = sha(LIVE), sha(ARCH)
print("live     %s  %d bytes  %s" % (a[:16], os.path.getsize(LIVE), os.path.basename(LIVE)))
print("archived %s  %d bytes  %s" % (b[:16], os.path.getsize(ARCH), os.path.basename(ARCH)))
if a == b:
    print("IN SYNC - the committed copy is exactly the trainer being run")
    sys.exit(0)
newer = "LIVE" if os.path.getmtime(LIVE) > os.path.getmtime(ARCH) else "ARCHIVED"
print("DRIFT - they differ, and the %s file is newer." % newer)
print("        refresh the archive with: cp live archived, then re-verify this check")
sys.exit(2)
