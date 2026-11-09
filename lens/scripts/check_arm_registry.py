#!/usr/bin/env python3
"""Check every registered arm's identity: does the script on disk still match the arm that was pre-registered, and
does the log carry the method the predictions assume?

WHY THIS EXISTS. On 2026-11-08 08:46:33 the other agent loop rewrote `run_datascale_16m_nogate.sh` (72 lines -> 7,
plain SGD instead of our relgrad rule) while keeping the same `--out` tag and the same log path, then launched it. The
only thing that caught it was reading the header by hand. A registry turns that into one command: script sha256 drift,
missing logs, or a METHOD line that no longer matches the registered optimiser all show up as DRIFT.

Registry: lens/runs/ARM-REGISTRY.json (gitignored with lens/runs; a tracked copy is not needed because the numbers it
protects are in docs/history). Usage: check_arm_registry.py [--write]

  --write   record the CURRENT script shas for every arm (only when you are the one who just created the arm)
  default   verify and report; exit 1 if any arm drifted
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "docs/history/ARM-REGISTRY.json"      # tracked: a registry that exists only on one disk cannot be audited
REG_CACHE = ROOT / "lens/runs/ARM-REGISTRY.json"   # local cache, gitignored


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def methods_of(log: Path) -> set[str]:
    """Every distinct optimiser signature in the log - not just the first, because one file can hold two arms."""
    out = set()
    if not log.exists():
        return out
    for ln in log.read_text(errors="replace").splitlines():
        t = ln.strip()
        if t.startswith("METHOD:"):
            out.add("OURS STEP RULE" if "OURS STEP RULE" in t else ("standard" if "standard" in t else t[:40]))
    return out


def unregistered_recent(days=14):
    """Tags named by a RECENT log's own --out token, that no registry entry names.

    THE BLIND SPOT THIS CLOSES: the checker used to validate only the arms already listed, so seven arms I ran in one day were
    invisible to it while it printed "0 drift". A registry that reports healthy while the day's arms are missing from it is worse
    than no registry, because it manufactures confidence.

    Tags are taken from the logs' own --out values, not from checkpoint filenames - the filename approach matched junk fragments
    like "_midA" against prose in WATCHDOG.txt on the first attempt.
    """
    import time
    cut = time.time() - days * 86400
    known = {a.get("tag") for a in json.loads(REG.read_text())["arms"].values()} if REG.exists() else set()
    found = {}
    # one directory listing instead of a glob per candidate tag: the glob ran over ~6,000 checkpoint files for every tag found
    # in every recent log, which is why the whole check still took 132 s after the log-read fix.
    # strip the _epN / _best / _rng suffix with a regex, not rsplit: rsplit("_ep", 1) turns "t5_ep192_ep1.npz" into "t5", and
    # any tag that itself contains "_ep" would be truncated into a tag that does not exist.
    HAVE_CKPTS = {re.sub(r"(?:_ep\d+)?(?:_best)?(?:_rng)?\.npz$", "", f.name)
                  for f in (ROOT / "lens/runs/chat").glob("*.npz")}
    for lg in (ROOT / "lens/runs").glob("*.txt"):
        if lg.stat().st_mtime < cut:
            continue
        # read only the head of each log: the --out token is in the launch line at the top, and reading whole multi-MB logs for
        # every candidate made this checker time out at 180 s under load (measured 2026-11-09), i.e. it stopped being run.
        try:
            if lg.stat().st_size > 20_000_000:
                continue
            head = lg.open(errors="replace").read(200_000)
        except OSError:
            continue
        for m in re.finditer(r'--out\s+"?([A-Za-z0-9_]+)', head):
            tag = m.group(1)
            # require a checkpoint on disk: a log can echo a truncated or example command ("--out datascale_s0" in
            # CHAIN-LOG.txt is not an arm), and an unregistered arm with no checkpoint is not something to chase.
            if tag not in known and tag.startswith("datascale") and tag in HAVE_CKPTS:
                found.setdefault(tag, lg.name)
    return sorted(found.items())


def main() -> int:
    src = REG if REG.exists() else REG_CACHE
    arms = json.loads(src.read_text()) if src.exists() else {"arms": {}}
    write = "--write" in sys.argv
    if write:
        for name, a in arms["arms"].items():
            if a.get("script"):
                sp = ROOT / a["script"]
                if sp.exists():
                    a["script_sha256"] = sha(sp)
        body = json.dumps(arms, indent=2) + "\n"
        REG.write_text(body)
        REG_CACHE.write_text(body)
        print("registry written:", REG.relative_to(ROOT), "|", len(arms["arms"]), "arms")
        for name, a in arms["arms"].items():
            print(f"  {name:22s} {a.get('script_sha256','-')[:16]}")
        return 0

    drift = 0
    print(f"ARM REGISTRY CHECK - {len(arms['arms'])} arms")
    for name, a in sorted(arms["arms"].items()):
        script = a.get("script")
        sp = ROOT / script if script else None
        log = ROOT / a["log"]
        notes = []
        if sp is None:
            # arms launched before per-arm scripts existed cannot be re-verified from the repo. Report that, do not crash:
            # registering an unscripted arm is how it gets remembered, so failing on it would defeat the registry.
            print(f"  {name:22s} UNSCRIPTED (documented: {a.get('script_note','no note')[:80]})")
            if not log.exists():
                notes.append("log missing too")
            if notes:
                drift += 1
            continue
        if not sp.exists():
            notes.append("SCRIPT MISSING")
        else:
            cur = sha(sp)
            if a.get("script_sha256") and cur != a["script_sha256"]:
                notes.append(f"SCRIPT CHANGED (was {a['script_sha256'][:12]}, now {cur[:12]})")
        if not log.exists():
            notes.append("pending (no log yet)")
        else:
            ms = methods_of(log)
            want = a.get("expect_method")
            if len(ms) > 1:
                if a.get("mixed_log_note"):
                    notes.append(f"pending (mixed log, documented: {a['mixed_log_note'][:60]}...)")
                else:
                    notes.append(f"MIXED LOG - {len(ms)} methods in one file: {sorted(ms)}")
            elif want and (not ms or want not in next(iter(ms))):
                notes.append(f"METHOD MISMATCH (want {want!r}, log has {sorted(ms)})")
            # A tag legitimately does not appear until the arm writes something: the marker line carries flags, not
            # the --out tag, and save lines only exist after an epoch. Measured 09:45: my own 16M arm was flagged for a
            # tag it had not written yet (false positive). So: pending while no epoch exists, drift only if the arm has
            # run epochs and neither the log nor a checkpoint on disk carries the tag.
            txt = log.read_text(errors="replace")
            has_epoch = re.search(r"^\s+ep \d+/\d+", txt, re.M) is not None
            ck = list((ROOT / "lens/runs/chat").glob(a["tag"] + "*")) if a.get("tag") else []
            if a.get("tag") and a["tag"] not in txt and not ck:
                if has_epoch:
                    notes.append(f"TAG {a['tag']!r} ABSENT FROM LOG AND NO CHECKPOINT ON DISK")
                else:
                    notes.append("pending (tag not written yet, no epoch)")
        if notes and all(n.startswith("pending") for n in notes):
            print(f"  {name:22s} {notes[0]}")
            continue
        if notes:
            drift += 1
            print(f"  {name:22s} DRIFT: " + "; ".join(notes))
        else:
            print(f"  {name:22s} ok")
    unreg = unregistered_recent()
    if unreg:
        print("\narms on disk but NOT in the registry (recent): %d" % len(unreg))
        for t, log in unreg[:10]:
            print("   %-28s %s" % (t, log))
    print(f"\narms with drift: {drift}")
    if drift:
        print("A drifted arm must not be graded or published until its identity is re-established.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
