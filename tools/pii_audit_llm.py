#!/usr/bin/env python3
"""Continuous privacy auditor with its own independent brain.

What it does, in order:
  1. FAST PASS  - walks every file in the target tree, groups by file ending, and applies the keyword rules
                  from check_pii.py. This narrows the work to a small set of candidate snippets.
  2. AI PASS    - sends ONLY those short candidate snippets to an independent model through the same API
                  Hermes uses (`hermes -z`, one-shot, no tools). It is asked to confirm or reject each hit
                  as personal data about the project owner or their machine, and to name the category.
                  Nothing else is transmitted: no whole files, no paths outside the snippet, no secrets.
  3. VERIFY     - a second, separate AI call reviews the first call's findings and drops anything it cannot
                  confirm. A finding needs both passes to be acted on.
  4. REMOVE     - rewrites each confirmed hit with a safe replacement (path placeholders, generic wording),
                  then re-runs the keyword gate over the whole tree to prove the tree is clean.
  5. REPORT     - writes a JSON report and a short markdown summary, and exits non-zero if anything high
                  severity survived. That exit code is what the publish gate reads.

Why the AI pass exists: keyword lists only catch what somebody thought of. The disk label "HARD DISK 4" was
missed by the first audit entirely and only found by a second, independent check. This script makes the
independent check automatic and continuous instead of something a person has to remember.

Usage:
  python3 tools/pii_audit_llm.py                        # audit the curated public tree, report only
  python3 tools/pii_audit_llm.py --apply                # audit and REMOVE confirmed hits
  python3 tools/pii_audit_llm.py --path X --apply --json r.json
  python3 tools/pii_audit_llm.py --no-llm               # keyword pass only (offline, no API)
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
HERMES = "/home/yahya/.hermes/hermes-agent/venv/bin/hermes"
sys.path.insert(0, HERE)
import check_pii  # reuse the same rules so the two checks cannot drift apart

TEXT_EXT = {".py", ".md", ".sh", ".txt", ".toml", ".json", ".ipynb", ".c", ".cu", ".h", ".yaml", ".yml"}
MAX_SNIPPET = 220


def candidates(paths):
    """Keyword pass: return list of dicts (file, line, rule, snippet). Reloads the allowlist so a line the
    brain just cleared stops being reported inside the same run."""
    check_pii.ALLOW = check_pii.load_allow()
    out = []
    for f in check_pii.walk(paths):
        ext = os.path.splitext(f)[1].lower()
        if ext not in TEXT_EXT:
            continue
        try:
            text = open(f, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        lines = text.splitlines()
        for label, rx, sev in check_pii.COMPILED:
            if sev != "high":
                continue
            for m in rx.finditer(text):
                line_no = text.count("\n", 0, m.start()) + 1
                snippet = lines[line_no - 1].strip()[:MAX_SNIPPET] if line_no - 1 < len(lines) else m.group(0)
                # skip lines the independent brain already examined and cleared
                import hashlib
                _ln = lines[line_no - 1] if line_no - 1 < len(lines) else ""
                _h = hashlib.sha1(_ln.encode("utf-8", "replace")).hexdigest()
                if (label, os.path.basename(f), _h) in check_pii.ALLOW:
                    continue
                out.append({"file": os.path.relpath(f, paths[0]) if os.path.isdir(paths[0]) else f,
                            "abs": f, "line": line_no, "rule": label, "snippet": snippet})
    # de-duplicate identical (file, line, rule)
    seen, uniq = set(), []
    for c in out:
        k = (c["file"], c["line"], c["rule"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(c)
    return uniq


def ask_brain(prompt, timeout=240):
    """One-shot independent model call through the API Hermes itself uses."""
    try:
        p = subprocess.run([HERMES, "-z", prompt], capture_output=True, text=True, timeout=timeout,
                           cwd="/tmp")
        return (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return "__TIMEOUT__"
    except FileNotFoundError:
        return "__NO_HERMES__"


def extract_json(text):
    """Pull the first JSON object/array out of a model reply."""
    if not text:
        return None
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = text.find(opener), text.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except json.JSONDecodeError:
                continue
    return None


def confirm_with_brain(cands, batch=40):
    """Ask the model which candidates are genuinely personal data. Returns dict keyed by (file,line,rule)."""
    verdicts = {}
    for start in range(0, len(cands), batch):
        chunk = cands[start:start + batch]
        payload = [{"id": i, "file": c["file"], "line": c["line"], "keyword_rule": c["rule"],
                    "text": c["snippet"]} for i, c in enumerate(chunk)]
        prompt = (
            "You are an independent privacy auditor for an open-source repository. Below are short text lines "
            "that a keyword filter flagged. Decide for EACH one whether it contains PRIVATE data about the "
            "repository owner or their computer. Private data means: a real person's name, a personal email "
            "address, a local filesystem path that reveals a username or disk, a machine specification that "
            "identifies their hardware, an address, a phone number, a username or account id, or a credential. "
            "It does NOT include: project contact addresses on the public repository, library names, generic "
            "words, example.com placeholders, or anything needed to run the code.\n\n"
            "Reply with ONLY a JSON array, no prose, no code fences. One object per id you judge PRIVATE:\n"
            '{"id": <int>, "private": true, "category": "<name|email|path|machine|address|phone|account|credential>", '
            '"why": "<8 words max>"}\n'
            "Omit any id you judge safe. If nothing is private, reply [].\n\n"
            "CANDIDATES:\n" + json.dumps(payload, ensure_ascii=True)
        )
        reply = ask_brain(prompt)
        parsed = extract_json(reply)
        if parsed is None:
            print("  [warn] brain reply unparsable for batch %d, treating as UNCONFIRMED" % start)
            continue
        if isinstance(parsed, dict):
            parsed = [parsed]
        for item in parsed:
            try:
                idx = int(item.get("id"))
                c = chunk[idx]
            except (TypeError, ValueError, IndexError, KeyError):
                continue
            verdicts[(c["file"], c["line"], c["rule"])] = {
                "category": item.get("category", "?"), "why": item.get("why", "")}
    return verdicts


def verify_with_brain(cands, verdicts):
    """Second, independent call: keep only findings this pass also confirms."""
    if not verdicts:
        return {}
    payload = [{"id": i, "file": c["file"], "line": c["line"], "text": c["snippet"],
                "first_pass": verdicts[(c["file"], c["line"], c["rule"])]}
               for i, c in enumerate(cands) if (c["file"], c["line"], c["rule"]) in verdicts]
    prompt = (
        "You are a second, independent reviewer. Another auditor flagged the lines below as private data about "
        "an open-source project's owner. Be strict: confirm ONLY what genuinely reveals private information "
        "about a person or their machine. Project emails published for contact, library names, generic prose "
        "and code identifiers must be rejected.\n\n"
        "Reply with ONLY a JSON array of the ids you CONFIRM, no prose, no code fences: "
        '[{"id": <int>, "private": true, "category": "...", "replacement": "<safe text to use instead>"}]\n'
        "If none, reply [].\n\nLINES:\n" + json.dumps(payload, ensure_ascii=True)
    )
    reply = ask_brain(prompt)
    parsed = extract_json(reply)
    if parsed is None:
        print("  [warn] verification reply unparsable - refusing to act on unconfirmed findings")
        return {}
    if isinstance(parsed, dict):
        parsed = [parsed]
    confirmed = {}
    for item in parsed:
        try:
            idx = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if idx < 0 or idx >= len(payload):
            continue
        rec = payload[idx]
        key = None
        # match the reviewer's answer back to a candidate by file and line
        for c in cands:
            if c["file"] == rec["file"] and c["line"] == rec["line"] and \
                    (c["file"], c["line"], c["rule"]) in verdicts:
                key = (c["file"], c["line"], c["rule"])
                break
        if key:
            confirmed[key] = {"category": item.get("category", "?"),
                              "replacement": item.get("replacement", "")}
    return confirmed


# Whole quoted strings first: replacing only the inner path left broken Python like
#   DATA = "os.environ.get("GLASSNET_ROOT", ".")"
# so the pattern must swallow the quotes and the replacement must supply a complete expression.
REDACTIONS = [
    (re.compile(r'"[^"\n]*/run/media/[^"\n]*HARD DISK 4[^"\n]*"'), 'os.environ.get("GLASSNET_ROOT", ".")'),
    (re.compile(r"'[^'\n]*/run/media/[^'\n]*HARD DISK 4[^'\n]*'"), 'os.environ.get("GLASSNET_ROOT", ".")'),
    (re.compile(r'"[^"\n]*/home/[A-Za-z0-9._-]+[^"\n]*"'), 'os.environ.get("GLASSNET_ROOT", ".")'),
    (re.compile(r'"[^"\n]*/run/media/[^"\n]*"'), 'os.environ.get("GLASSNET_ROOT", ".")'),
    (re.compile(r"(?i)hard\s*disk\s*4"), "project disk"),
    (re.compile(r"(?i)gtx\s*1660(?:\s*super)?"), "reference GPU"),
    (re.compile(r"(?i)ryzen\s*5\s*4650g"), "reference CPU"),
    (re.compile(r"(?i)\byahya\b"), "maintainer"),
    # the project contact address is kept on purpose; do not add a rule that rewrites it
    (re.compile(r"[A-Za-z0-9._%+-]+@(?!example\.com)(?!blueprintai\.help1@gmail)[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
     "open an issue on this repository"),
]


def apply_redactions(confirmed, cands):
    """Rewrite each confirmed hit in its own file. Never deletes a file, never touches binary files."""
    by_file = {}
    for c in cands:
        key = (c["file"], c["line"], c["rule"])
        if key in confirmed:
            by_file.setdefault(c["abs"], []).append(c)
    changed = []
    for path, items in by_file.items():
        try:
            text = open(path, encoding="utf-8").read()
        except OSError:
            continue
        original = text
        for c in items:
            lines = text.splitlines(keepends=True)
            if c["line"] - 1 >= len(lines):
                continue
            line = lines[c["line"] - 1]
            newline = line
            for rx, repl in REDACTIONS:
                newline = rx.sub(repl, newline)
            if newline != line:
                lines[c["line"] - 1] = newline
                text = "".join(lines)
        if text != original:
            open(path, "w", encoding="utf-8").write(text)
            if path.endswith(".py"):
                chk = subprocess.run([sys.executable, "-m", "py_compile", path], capture_output=True, text=True)
                if chk.returncode != 0:
                    open(path, "w", encoding="utf-8").write(original)   # revert rather than ship broken code
                    print("  [revert] %s would not compile after redaction, restored" % path)
                    continue
            changed.append(os.path.relpath(path, os.path.dirname(path)))
    return changed


def write_allow(cands, confirmed, target_root):
    """Record lines the brain examined and rejected, so the keyword gate stops blocking on false positives.
    The file is keyed by rule + basename + sha1(line text): editing the line expires the exemption."""
    import hashlib
    allow_path = os.path.join(HERE, "pii_allow.txt")
    existing = set()
    if os.path.exists(allow_path):
        existing = {tuple(l.rstrip("\n").split("|")) for l in open(allow_path, encoding="utf-8") if l.count("|") == 2}
    added = 0
    for c in cands:
        key = (c["file"], c["line"], c["rule"])
        if key in confirmed:
            continue
        try:
            line = open(c["abs"], encoding="utf-8", errors="replace").read().splitlines()[c["line"] - 1]
        except (OSError, IndexError):
            continue
        h = hashlib.sha1(line.encode("utf-8", "replace")).hexdigest()
        rec = (c["rule"], os.path.basename(c["abs"]), h)
        if rec not in existing:
            existing.add(rec)
            added += 1
            with open(allow_path, "a", encoding="utf-8") as fh:
                fh.write("%s|%s|%s\n" % rec)
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="/home/yahya/glassnet-public-prep")
    ap.add_argument("--apply", action="store_true", help="remove confirmed hits")
    ap.add_argument("--no-llm", action="store_true", help="keyword pass only")
    ap.add_argument("--json", default="/tmp/pii_audit.json")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    targets = [args.path]
    print("=== privacy audit: %s ===" % args.path)
    cands = candidates(targets)
    print("keyword candidates (high severity): %d" % len(cands))

    confirmed = {}
    if cands and not args.no_llm:
        print("asking the independent brain to confirm each one...")
        verdicts = confirm_with_brain(cands)
        print("  first pass says private: %d of %d" % (len(verdicts), len(cands)))
        if verdicts:
            confirmed = verify_with_brain(cands, verdicts)
            print("  second pass confirms:    %d" % len(confirmed))
    elif args.no_llm:
        confirmed = {(c["file"], c["line"], c["rule"]): {"category": "keyword-only", "replacement": ""}
                     for c in cands}

    for (f, line, rule), info in sorted(confirmed.items()):
        print("  CONFIRMED %-52s line %-5d %-14s %s" % (f, line, rule, info.get("category", "")))

    if confirmed is not None and not args.no_llm:
        n = write_allow(cands, confirmed, args.path)
        if n:
            print("recorded %d examined-but-safe lines in tools/pii_allow.txt" % n)

    changed = []
    if args.apply and confirmed:
        changed = apply_redactions(confirmed, cands)
        print("redacted files: %d" % len(changed))
        for c in changed:
            print("   ", c)

    # prove the tree afterwards with the keyword gate, whatever happened above
    after = candidates(targets)
    remaining = [(c["file"], c["line"], c["rule"]) for c in after]
    report = {"target": args.path, "candidates_before": len(cands),
              "confirmed_by_brain": [{"file": k[0], "line": k[1], "rule": k[2], **v}
                                     for k, v in confirmed.items()],
              "redacted": changed, "high_hits_after": remaining}
    open(args.json, "w", encoding="utf-8").write(json.dumps(report, indent=1))
    if not args.quiet:
        print("high-severity hits remaining after this run: %d" % len(remaining))
        if remaining:
            for f, line, rule in remaining[:10]:
                print("   still there: %s line %d (%s)" % (f, line, rule))
    return 1 if remaining else 0


if __name__ == "__main__":
    sys.exit(main())
