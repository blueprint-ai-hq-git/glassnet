#!/usr/bin/env python3
"""Move per-epoch checkpoints of SUPERSEDED runs off this disk so the current line has room.

CORRECTION (2026-11-14 01:35, measured): an earlier version of this tool moved files into a folder INSIDE the project
(lens/runs/archive/), which is the SAME filesystem. That frees nothing. Verified by moving a real checkpoint and reading
`df`: free space changed by 0 KB. To free space the bytes must go to a DIFFERENT disk, and the copies here must be
removed. Removing is deletion, so it only happens with an explicit flag.

SAFETY RULES, from Yahya's standing instructions:
  * never delete a result: copy -> verify sha256 -> only then remove the source, and only with --remove-source
  * a sha256 manifest is written before anything moves
  * current lines (KEEP_PREFIXES) are never touched
  * *_best.npz / *_final.npz / *.jsonl / *.json / *.md are never touched
  * refuses a destination on the SAME filesystem, because that frees nothing

Usage:
  python3 tools/archive_old_runs.py                                  # dry run: what would move, how much
  python3 tools/archive_old_runs.py --dest /run/media/yahya/HARD\\ DISK\\ 2/GlassNet-archive            # copy + verify only
  python3 tools/archive_old_runs.py --dest "..." --remove-source     # copy, verify, then remove the local copies
"""
import argparse, hashlib, os, re, shutil, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHAT = os.path.join(ROOT, "lens", "runs", "chat")
KEEP_PREFIXES = ("exposure_", "d1024_s", "d1024_e7", "e6_", "matched_d512", "rb_best_d256")
EPOCH_RE = re.compile(r"_ep\d+\.npz$")

def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

def same_fs(a, b):
    try:
        return os.stat(a).st_dev == os.stat(b).st_dev
    except OSError:
        return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=None, help="folder on a DIFFERENT disk")
    ap.add_argument("--remove-source", action="store_true", help="remove local copies after verification")
    ap.add_argument("--limit-gb", type=float, default=None, help="stop after roughly this many GB")
    a = ap.parse_args()

    files = []
    for name in sorted(os.listdir(CHAT)):
        p = os.path.join(CHAT, name)
        if not os.path.isfile(p) or name.startswith(KEEP_PREFIXES) or not EPOCH_RE.search(name):
            continue
        files.append(p)
    total = sum(os.path.getsize(p) for p in files)
    print("superseded per-epoch checkpoints: %d files, %.1f GB" % (len(files), total / 1e9))
    print("protected: current lines, *_best.npz, *_final.npz, all logs and documents")
    if not a.dest:
        print("\nDRY RUN. To free space these bytes must leave this filesystem; a folder inside the project frees 0 KB (measured).")
        print("Available other disks (df): HARD DISK 2 has ~303 GB free, HARD DISK 3 ~330 GB, HARD DISK 1 ~355 GB.")
        return
    dest = os.path.expanduser(a.dest)
    os.makedirs(dest, exist_ok=True)
    if same_fs(CHAT, dest):
        sys.exit("REFUSED: destination is on the same filesystem as the source - that frees nothing (measured 0 KB).")
    arch = os.path.join(dest, "epoch-checkpoints-" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(arch, exist_ok=True)
    manifest = os.path.join(arch, "MANIFEST.sha256")
    picked, acc = [], 0
    for p in files:
        s = os.path.getsize(p)
        if a.limit_gb and acc + s > a.limit_gb * 1e9:
            break
        picked.append(p); acc += s
    print("\ncopying %d files (%.1f GB) to %s" % (len(picked), acc / 1e9, arch))
    with open(manifest, "w") as m:
        for p in picked:
            m.write("%s  %s\n" % (sha256(p), os.path.basename(p)))
    for p in picked:
        shutil.copy2(p, os.path.join(arch, os.path.basename(p)))
    bad = []
    for line in open(manifest):
        h, name = line.split("  ", 1); name = name.strip()
        d = os.path.join(arch, name)
        if not os.path.exists(d) or sha256(d) != h:
            bad.append(name)
    print("copied and sha256-verified: %d ok, %d BAD" % (len(picked) - len(bad), len(bad)))
    if bad:
        sys.exit("REFUSING to remove any source: %d files failed verification" % len(bad))
    if not a.remove_source:
        print("sources KEPT (pass --remove-source to free the space after this verification)")
        return
    freed = 0
    for p in picked:
        freed += os.path.getsize(p); os.remove(p)
    print("removed %d local copies, freeing %.1f GB on this disk" % (len(picked), freed / 1e9))

if __name__ == "__main__":
    main()
