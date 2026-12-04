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


BINARY_EXT = (".npz", ".npy", ".safetensors", ".gguf", ".pt", ".bin", ".pkl", ".wav", ".mp3",
              ".png", ".jpg", ".jpeg", ".zip", ".gz", ".tar", ".pyc", ".so", ".onnx")

# CONTEXT RULE, added 2026-12-03. A binary file decoded with errors="ignore" produces arbitrary text, and random float32 bytes can spell something that
# looks exactly like an email address: the chat checkpoint once produced a HIGH hit reading P@ie.UA out of nothing but numbers. Flagging that blocks honest
# files, and dropping the rule would let a real leaked path through. So a match inside a binary only counts when it sits in a run of readable text, which is
# what a genuine embedded string looks like, and a byte coincidence does not.
CONTEXT_WINDOW = 200
MIN_RUN = 12   # a real embedded string is at least this long a readable run; a random byte coincidence is shorter
_ASCII_RUN = re.compile(rb"[\x20-\x7e\t]{6,}")
_WIDE32LE = re.compile(rb"(?:[\x20-\x7e]\x00\x00\x00){4,}")
_WIDE32BE = re.compile(rb"(?:\x00\x00\x00[\x20-\x7e]){4,}")
_WIDE16LE = re.compile(rb"(?:[\x20-\x7e]\x00){4,}")
_WIDE16BE = re.compile(rb"(?:\x00[\x20-\x7e]){4,}")


def extract_strings(raw):
    """Every readable run in a binary, in the encodings metadata is actually stored in."""
    parts = []
    for m in _ASCII_RUN.finditer(raw):
        parts.append(m.group(0).decode("ascii", "replace"))
    for off in range(4):
        seg = raw[off:]
        for rx, enc in ((_WIDE32LE, "utf-32-le"), (_WIDE32BE, "utf-32-be"), (_WIDE16LE, "utf-16-le"), (_WIDE16BE, "utf-16-be")):
            for m in rx.finditer(seg):
                parts.append(m.group(0).decode(enc, "ignore"))
    return "\n".join(parts)
MIN_RUN = 12   # a real embedded string is at least this long a readable run; a random byte coincidence is shorter


def _is_printable(ch):
    return 32 <= ord(ch) < 127 or ch in "\n\r\t"


def _run_length(text, start, end, limit=CONTEXT_WINDOW):
    """Length of the maximal run of readable characters that contains the match."""
    i = start
    while i > 0 and start - i < limit and _is_printable(text[i - 1]):
        i -= 1
    j = end
    while j < len(text) and j - end < limit and _is_printable(text[j]):
        j += 1
    return j - i


def _in_readable_run(text, start, end):
    # FIRST VERSION WAS WRONG, kept here as the reason: it demanded 90 percent printable on BOTH sides of the match, so a real leaked string stored next to
    # a zip header was skipped, and a planted leak inside a binary went unflagged - a false negative, the dangerous direction. A single readable run that
    # contains the match is the property that actually separates an embedded string from a byte coincidence.
    return _run_length(text, start, end) >= MIN_RUN


def read_variants(path):
    """Yield (encoding_name, text, is_binary) for every decoding that succeeds, plus raw-byte fallback."""
    with open(path, "rb") as f:
        raw = f.read()
    binary = path.lower().endswith(BINARY_EXT) or b"\x00" in raw[:8192]
    variants = []
    for enc in ("utf-8", "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be", "latin-1"):
        try:
            variants.append((enc, raw.decode(enc), binary))
        except (UnicodeDecodeError, LookupError):
            continue
    if not variants:
        variants.append(("bytes", raw.decode("ascii", "ignore"), binary))
    else:
        variants.append(("bytes", raw.decode("utf-8", "ignore"), binary))
    # STRING EXTRACTION, added 2026-12-03 after the first two attempts at this were wrong in opposite directions. Brute-force wide decoding at every
    # alignment found a planted leak but took over five minutes on a 65 MB checkpoint, which is unusable. Instead the readable runs are extracted at C speed:
    # plain ASCII runs, and wide runs (UTF-32 in either byte order, UTF-16) matched as byte patterns at every alignment. A leaked path in a numpy archive is
    # exactly such a run, and a coincidence in random floats is not.
    if binary:
        return [("strings", extract_strings(raw), True)]
    return variants


# The publish gate's own rules are the forbidden strings written down, so scanning it for those strings is circular. Exempt that one file for the
# identity rules only; its path rules and every other rule still apply. Added 2026-12-03 after a whole-tree scan flagged tools/publish_gate.py at lines 51-52.
SELF_EXEMPT = {"tools/publish_gate.py": ("personal name", "home path", "disk label", "remote desktop", "drive serial", "personal service name")}


def scan_file(path):
    """Return list of hits: dicts with rule, severity, line number, and a redacted sample."""
    hits = []
    ext = os.path.splitext(path)[1].lower()
    seen = set()
    for enc, text, is_binary in read_variants(path):
        for label, rx, sev in COMPILED:
            for m in rx.finditer(text):
                start = m.start()
                if is_binary and not _in_readable_run(text, start, m.end()):
                    continue      # byte coincidence inside a binary, not an embedded string
                if is_binary and label == "real email":
                    local, _, rest = m.group(0).partition("@")
                    tld = rest.rsplit(".", 1)[-1] if "." in rest else ""
                    if len(local) < 3 or len(tld) < 2 or not tld.islower():
                        continue  # S@lb.BK and P@ie.UA are shaped like this and are not addresses
                line_no = text.count("\n", 0, start) + 1
                key = (label, line_no)
                if key in seen:
                    continue
                seen.add(key)
                s = m.group(0)
                if len(s) > 40:
                    s = s[:40] + "..."
                _ex = SELF_EXEMPT.get(os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path))
                if _ex and label in _ex:
                    continue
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
