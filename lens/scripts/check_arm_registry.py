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


def main() -> int:
    src = REG if REG.exists() else REG_CACHE
    arms = json.loads(src.read_text()) if src.exists() else {"arms": {}}
    write = "--write" in sys.argv
    if write:
        for name, a in arms["arms"].items():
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
        sp = ROOT / a["script"]
        log = ROOT / a["log"]
        notes = []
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
    print(f"\narms with drift: {drift}")
    if drift:
        print("A drifted arm must not be graded or published until its identity is re-established.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
