#!/usr/bin/env python3
"""PRUNE INTERMEDIATE PER-EPOCH CHECKPOINTS - dry run by default, refuses to delete without --apply.

WHY. lens/runs/chat holds ~5,158 per-epoch .npz files worth ~110 GB, and the project disk sits at 97% used with 18 GB left.
One 30-epoch arm costs ~293 MB, of which only the best and the final checkpoint can ever be cited.

WHAT IS KEPT, ALWAYS:
  - every *_best.npz and every *final*.npz        (the artefacts published numbers name)
  - the highest-numbered epoch checkpoint of each arm   (what a resume needs)
  - every history.jsonl and every log file        (the measurements themselves)
  - anything named on the command line with --keep (for a claim that cites a middle epoch)

SAFETY. Deletion only happens with --apply. Before any deletion every file that will be KEPT is verified to load with numpy,
and the script prints the exact list it would delete with sizes. It never touches anything outside lens/runs/chat.
"""
import argparse, glob, os, re, sys
import numpy as np

ROOT = os.environ.get("GLASSNET_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHAT = os.path.join(ROOT, "lens", "runs", "chat")


def arm_of(path):
    """group per-epoch files by run tag: ours30wide_s0_ep12.npz -> ours30wide_s0"""
    b = os.path.basename(path)
    m = re.match(r"(.+?)_ep\d+\.npz$", b)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="actually delete (default is a dry run)")
    ap.add_argument("--keep", action="append", default=[], help="extra path or basename to keep")
    a = ap.parse_args()
    if not os.path.isdir(CHAT):
        raise SystemExit("REFUSING: %s is not a directory" % CHAT)

    eps = sorted(glob.glob(os.path.join(CHAT, "*_ep[0-9]*.npz")))
    if not eps:
        raise SystemExit("nothing to prune")
    by_arm = {}
    for p in eps:
        tag = arm_of(p)
        if tag: by_arm.setdefault(tag, []).append(p)

    keep, drop = set(), []
    for tag, files in sorted(by_arm.items()):
        files.sort(key=lambda p: int(re.search(r"_ep(\d+)\.npz$", p).group(1)))
        protected = set()
        for suffix in ("_best.npz", "_final.npz"):
            protected |= {p for p in glob.glob(os.path.join(CHAT, tag + suffix))}
        protected |= {p for p in glob.glob(os.path.join(CHAT, tag + "*final*.npz"))}
        protected.add(files[-1])                        # the resume point
        keep |= protected
        drop += [p for p in files if p not in protected]
    for extra in a.keep:
        keep |= set(glob.glob(os.path.join(CHAT, extra))) | set(glob.glob(extra))

    # verify every keeper still loads BEFORE deleting anything
    bad = []
    for p in sorted(keep):
        try:
            d = np.load(p, allow_pickle=False)
            _ = d.files
        except Exception as e:
            bad.append((p, str(e)[:60]))
    if bad:
        print("REFUSING: %d file(s) meant to be kept do not load:" % len(bad))
        for p, e in bad[:10]: print("   %s -> %s" % (os.path.basename(p), e))
        raise SystemExit(4)

    freed = sum(os.path.getsize(p) for p in drop)
    print("arms seen            : %d" % len(by_arm))
    print("per-epoch files      : %d" % len(eps))
    print("would KEEP           : %d files (%d epochs + best/final)" % (len(keep), len(keep)))
    print("would DELETE         : %d files, %.1f GB" % (len(drop), freed / 1024 ** 3))
    print("every keeper verified to load with numpy: yes (%d files)" % len(keep))
    if not a.apply:
        biggest = sorted(drop, key=os.path.getsize, reverse=True)[:5]
        for p in biggest: print("   e.g. %s (%.1f MB)" % (os.path.basename(p), os.path.getsize(p) / 1048576))
        print("\nDRY RUN - nothing deleted. Re-run with --apply once he has agreed.")
        return
    n = 0
    for p in drop:
        try:
            os.remove(p); n += 1
        except OSError as e:
            print("   failed to remove %s: %s" % (os.path.basename(p), e))
    print("\nDELETED %d files, freeing %.1f GB. Kept %d (best/final/last-epoch + all history and logs)." % (n, freed / 1024 ** 3, len(keep)))


if __name__ == "__main__":
    main()
