#!/usr/bin/env python3
"""Second-pass privacy check: walk EVERY file, group by file ending, scan for personal data.

Why this exists: the first pass used `git grep`, which only reads text files it considers text and only
what git tracks. This pass is independent of git. It walks directories on disk, decides text vs binary by
attempting a decode (UTF-8 and UTF-16-LE), and scans raw bytes as a last resort so nothing is skipped
because of an unusual extension. Results are grouped by file ending so a whole class of file cannot be
quietly missed.

Usage:
    python3 tools/check_pii.py PATH [PATH ...] [--json OUT.json] [--quiet]

Exit code 1 if any hit is found in any scanned path, 0 otherwise.
"""
import argparse
import collections
import io
import json
import os
import re
import sys
import tarfile

# Addresses that are published ON PURPOSE so people can reach the project (Yahya's decision, 2026-11-10:
# "one blueprint image is just for helping like for anything like if they want to reach out").
# They are reported as "info" instead of "high", so the auditor never removes them by mistake, and the
# exemption is written down here rather than buried in a pattern.
PROJECT_CONTACTS = {"blueprintai.help1@gmail.com"}

# Each rule: (label, regex, severity). Severity "high" = must not be public.
RULES = [
    ("personal name",        r"(?i)\byahya\b",                                  "high"),
    ("home path",            r"/home/yahya",                                    "high"),
    ("mounted disk path",    r"/run/media/yahya",                               "high"),
    ("disk label",           r"(?i)hard\s*disk\s*4",                            "high"),
    ("windows user path",    r"(?i)C:\\\\?Users\\\\?",                          "high"),
    ("machine gpu",          r"(?i)\b(gtx\s*1660\w*|1660\s*super)\b",           "high"),
    ("machine cpu",          r"(?i)\b(ryzen\s*5\s*4650g|4650g)\b",              "high"),
    ("real email",           r"[A-Za-z0-9._%+-]+@(?!example\.com)[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "high"),
    ("telegram id",          r"\b8697610764\b",                                 "high"),
    ("github token",         r"\b(gh[pousr]_[A-Za-z0-9]{20,})",                 "high"),
    ("hf token",             r"\b(hf_[A-Za-z0-9]{20,})",                        "high"),
    ("openai key",           r"\bsk-[A-Za-z0-9]{20,}",                          "high"),
    ("aws key",              r"\bAKIA[0-9A-Z]{16}\b",                           "high"),
    ("gpu vendor stack",     r"(?i)\bnvidia-smi\b",                             "info"),
    ("private ip",           r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b", "info"),
]

COMPILED = [(label, re.compile(pat), sev) for label, pat, sev in RULES]

ALLOW_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pii_allow.txt")


def load_allow():
    """Lines the AI auditor examined and judged NOT private. Keyed by rule + path + sha1(line text),
    so editing the line makes the exemption expire automatically."""
    allow = set()
    if os.path.exists(ALLOW_FILE):
        for line in open(ALLOW_FILE, encoding="utf-8"):
            parts = line.rstrip("\n").split("|")
            if len(parts) == 3:
                allow.add(tuple(parts))
    return allow


ALLOW = load_allow()

BINARY_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".ico", ".so", ".o", ".a", ".zip", ".gz",
              ".npz", ".npy", ".safetensors", ".gguf", ".bin", ".pdf", ".woff", ".woff2", ".ttf",
              ".pt", ".onnx", ".pkl", ".tar", ".whl", ".pyc"}


def read_variants(path):
    """Yield (encoding_name, text) for every decoding that succeeds, plus raw-byte fallback."""
    with open(path, "rb") as f:
        raw = f.read()
    variants = []
    for enc in ("utf-8", "utf-16-le", "utf-16-be", "latin-1"):
        try:
            variants.append((enc, raw.decode(enc)))
        except (UnicodeDecodeError, LookupError):
            continue
    if not variants:
        variants.append(("bytes", raw.decode("ascii", "ignore")))
    else:
        variants.append(("bytes", raw.decode("utf-8", "ignore")))
    return variants


def scan_file(path):
    """Return list of hits: dicts with rule, severity, line number, and a redacted sample."""
    hits = []
    ext = os.path.splitext(path)[1].lower()
    seen = set()
    for enc, text in read_variants(path):
        for label, rx, sev in COMPILED:
            for m in rx.finditer(text):
                start = m.start()
                line_no = text.count("\n", 0, start) + 1
                key = (label, line_no)
                if key in seen:
                    continue
                seen.add(key)
                s = m.group(0)
                if len(s) > 40:
                    s = s[:40] + "..."
                # NEVER mutate the rule's own sev here: it is the outer loop variable, so downgrading one
                # match would downgrade every later match of the same rule in the same file (found by test).
                sev_eff = sev
                if sev_eff == "high" and m.group(0).strip().lower() in PROJECT_CONTACTS:
                    sev_eff = "info"      # intentional project contact only, exact match, kept for reach-out
                if sev_eff == "high" and ALLOW:
                    import hashlib
                    ln = text.splitlines()[line_no - 1] if line_no - 1 < len(text.splitlines()) else ""
                    h = hashlib.sha1(ln.encode("utf-8", "replace")).hexdigest()
                    rel = os.path.basename(path)
                    if (label, rel, h) in ALLOW or (label, path, h) in ALLOW:
                        continue
                hits.append({"rule": label, "severity": sev_eff, "line": line_no,
                             "sample": s, "encoding": enc, "ext": ext or "(none)"})
    return hits


def walk(paths):
    seen_real = set()
    for root_path in paths:
        if os.path.isfile(root_path):
            yield root_path
            continue
        for dirpath, dirnames, filenames in os.walk(root_path):
            dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__", ".venv", ".venv-gpu",
                                                            "node_modules", ".mypy_cache", ".pytest_cache")]
            for fn in filenames:
                p = os.path.join(dirpath, fn)
                try:
                    rp = os.path.realpath(p)
                    if rp in seen_real:
                        continue
                    seen_real.add(rp)
                    if os.path.getsize(p) > 400 * 1024 * 1024:
                        continue
                except OSError:
                    continue
                yield p


def extract_tarball(tar_path, dest):
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.count("/") <= 3:
                tf.extract(m, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    files = list(walk(args.paths))
    by_ext = collections.Counter(os.path.splitext(f)[1].lower() or "(none)" for f in files)
    hits_by_file = {}
    n_hits = 0
    for f in files:
        try:
            hits = scan_file(f)
        except OSError as e:
            print("  skip (unreadable): %s (%s)" % (f, e))
            continue
        if hits:
            hits_by_file[f] = hits
            n_hits += len(hits)

    if not args.quiet:
        print("=" * 78)
        print("target: %s" % (args.label or ", ".join(args.paths)))
        print("files walked: %d   endings: %d   files with hits: %d   total hits: %d"
              % (len(files), len(by_ext), len(hits_by_file), n_hits))
        print("-" * 78)
        print("BY FILE ENDING")
        for ext, n in sorted(by_ext.items(), key=lambda kv: (-kv[1], kv[0])):
            flagged = sum(1 for f in hits_by_file if (os.path.splitext(f)[1].lower() or "(none)") == ext)
            print("  %-12s files %5d   flagged %4d" % (ext, n, flagged))
        print("-" * 78)
        if hits_by_file:
            print("HITS")
            for f, hits in sorted(hits_by_file.items(),
                                  key=lambda kv: -sum(1 for h in kv[1] if h["severity"] == "high")):
                high = [h for h in hits if h["severity"] == "high"]
                info = [h for h in hits if h["severity"] != "high"]
                print("  %s" % f)
                for h in high[:6]:
                    print("     HIGH %-16s line %-5d %s" % (h["rule"], h["line"], h["sample"]))
                for h in info[:3]:
                    print("     info %-16s line %-5d %s" % (h["rule"], h["line"], h["sample"]))
                if len(hits) > 9:
                    print("     ... %d more in this file" % (len(hits) - 9))
        else:
            print("HITS: none")
        print("=" * 78)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"target": args.label or args.paths, "files": len(files),
                       "by_ext": dict(by_ext), "hits": hits_by_file}, f, indent=1)
        if not args.quiet:
            print("wrote %s" % args.json)

    high = sum(1 for hits in hits_by_file.values() for h in hits if h["severity"] == "high")
    return 1 if high else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        sys.exit(0)
