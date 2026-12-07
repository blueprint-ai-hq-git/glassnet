#!/usr/bin/env python3
"""THE PUBLISH GATE - refuses to let private or wrong material into the public tree.

WHY THIS EXISTS
On 2026-12-03 the file tools/game_guard.sh was found in the public repository. It is a personal machine tool: it stops a game on the owner's own desktop before
he plays it. It has nothing to do with a readable neural network, it names his processes and his workflow, and it was live on the public internet. The existing
PII scanner did not object, because a scanner that only looks for paths and addresses cannot know that a file is the wrong KIND of thing to publish.

WHAT IT CHECKS, and it refuses on any one of them
  1. FILE KIND. A denylist of names that mean "this belongs to the owner's machine, not to the project": guards, wake and think loops, autopilot drivers, timers,
     service units, no-game blockers, key stores, environment files, personal notes. A pattern match here is a refusal, not a warning.
  2. PRIVATE IDENTITY. The owner's name, his home path, the disk label, his remote-desktop product, his drive serials, and personal workflow strings. The one
     permitted exception is the project contact address, which is allowed by explicit policy and by nothing else.
  3. WRONG DIRECTORY. Files from the private tree's runs/ and _tmp/ directories: run outputs, checkpoints and scratch can never be published by accident. Only
     the curated models/ directory may carry weights, and only .npz files there.
  4. PLACEHOLDERS. Comments that promise something not written, like "TODO", "FIXME" or a stub marker, in a file being published for the first time.

HOW IT IS RUN
  python3 tools/publish_gate.py --staged     files staged for commit; this is the git pre-commit hook, so it runs on EVERY commit
  python3 tools/publish_gate.py --all        the whole tracked tree; this is the daily timer
  python3 tools/publish_gate.py FILE...      named files

Exit code 0 means clean, 1 means REFUSED, and the refused reason is printed for each file. The verdict is the exit code, never a string, because a string can
say "hits: none" while the hits are in the file.
"""
import argparse
import os
import base64
import re
import subprocess
import sys

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1. file-kind denylist: names that mean "the owner's machine", not "the project"
DENY_NAME = [
    (r"game_guard", "a personal machine tool that stops a game before the owner plays it"),
    (r"(^|/)gn_", "a personal helper script prefix"),
    # CALIBRATION 2026-12-03: a bare "autopilot" denied glassnet/autopilot.py, which is this project's own no-settings trainer - a feature, not personal
    # automation. Only the driver and wake/think loops belong to the owner's machine.
    (r"wake_loop|_wake\.sh|think_agent|autopilot_(driver|wake|loop)|\.timer$|\.service$", "personal workflow automation"),
    (r"nogame|STOP-NIGHT", "personal self-control machinery"),
    # CALIBRATION: a bare "token" denied two tokeniser design notes. Credentials only.
    (r"keys?\.env$|\.env$|api[_-]?key|secret[_-]?key|private[_-]?key|password", "credentials"),
    (r"hermes|rustdesk", "personal tooling"),
    (r"(^|/)PERSONAL-NOTES", "personal notes"),
]

# 2. private identity and workflow strings. The contact address is the one allowed exception.
ALLOW = [r"blueprintai\.help1@gmail\.com"]
DENY_TEXT = [
    (r"/home/yahya", "the owner's home path"),
    (r"/run/media/yahya", "the owner's disk path"),
    (r"HARD DISK 4", "the owner's disk label"),
    (r"\byahya\b", "the owner's name"),   # the contact address is stripped to <contact> before this runs
    (r"RustDesk", "the owner's remote desktop product"),
    # PATTERN, not the serial. Before 2026-12-06 this line carried the actual drive serials, which meant the tool that
    # exists to keep machine identifiers out of the public tree was itself publishing two of them.
    # A WD serial always carries a hyphen, which base64 cannot contain, so an exact-length pattern is safe here.
    (r"WD-[A-Z0-9]{12}", "a drive-serial-shaped string"),
    # The short serial has no hyphen and only 8 characters, and a generic 8-char alnum pattern false-positives on
    # base64 inside model weights (checked 2026-12-06: app/models/mathall.glassnet yielded three "WL..." hits that
    # were ordinary weight bytes). So it is stored base64-encoded here and matched exactly, which keeps this file
    # from republishing it in plaintext while still catching it anywhere in the tree.
    (re.escape(base64.b64decode("V0wxWTNYUVE=").decode()), "a drive serial"),
    (r"gn-nogame|gn_nogame|glassnet_wake|whitebox_wake", "a personal service name"),
    (r"\.var/app/org\.vinegarhq", "a personal application path"),
    # ADDED 2026-12-03 after a planted tools/leak.sh containing api_key = ... passed the gate: the credential patterns were only being applied to file
    # NAMES, so content was never checked for them.
    (r"api[_-]?key\s*[:=]", "an API key in content"),
    (r"secret[_-]?key\s*[:=]|password\s*[:=]", "a secret or password in content"),
    (r"sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}", "a credential-shaped string"),
    # ADDED 2026-12-07 after a negative test refused machine paths and AWS keys but ALLOWED three things this project
    # actually holds: a Hugging Face token, a fine-grained GitHub token, and the path of the credential file. A gate that
    # misses the exact credential shape the project uses is not a gate. Proven by tests/tools/negative test, see
    # docs below in this file's sibling test.
    (r"hf_[A-Za-z0-9]{30,}", "a Hugging Face token"),
    (r"github_pat_[A-Za-z0-9_]{20,}", "a fine-grained GitHub token"),
    (r"xox[baprs]-[A-Za-z0-9-]{10,}", "a Slack token"),
    (r"sk-ant-[A-Za-z0-9_-]{20,}", "an Anthropic key"),
    (r"AIza[0-9A-Za-z_-]{35}", "a Google API key"),
    (r"keys\.env|\.config/glassnet", "the credential file location"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "a private key block"),
]

# 3. directories that must never be published from
DENY_PATH = [
    (r"(^|/)runs/", "run outputs belong to the private tree"),
    (r"(^|/)_tmp/", "scratch files belong to the private tree"),
]

# 4. placeholders
DENY_STUB = [
    (r"\bTODO\b|\bFIXME\b|<stub>|placeholder text", "an unfinished placeholder"),
]


def tracked_files():
    out = subprocess.run(["git", "ls-files"], cwd=TREE, capture_output=True, text=True).stdout
    return [f for f in out.split("\n") if f.strip()]


def staged_files():
    out = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"], cwd=TREE,
                         capture_output=True, text=True).stdout
    return [f for f in out.split("\n") if f.strip()]


def read_text(path):
    try:
        with open(os.path.join(TREE, path), "rb") as fh:
            blob = fh.read()
    except OSError:
        return None
    if b"\x00" in blob[:4096]:
        return None                          # binary: text rules do not apply, path rules still do
    return blob.decode("utf-8", errors="replace")


SELF = "tools/publish_gate.py"


def check(path):
    reasons = []
    for pat, why in DENY_NAME:
        if re.search(pat, path, re.I):
            reasons.append("file kind: %s (%s)" % (path, why))
    for pat, why in DENY_PATH:
        if re.search(pat, path):
            reasons.append("directory: %s (%s)" % (path, why))
    # weights are allowed only as .npz inside models/
    if path.lower().endswith((".npz", ".npy", ".safetensors", ".gguf", ".pt", ".bin")):
        if not path.startswith("models/") or not path.lower().endswith(".npz"):
            reasons.append("weights outside the curated models/ directory: %s" % path)
    if path == SELF:
        # this file's whole job is to spell out the forbidden strings, so the text rules cannot apply to it. The name and
        # directory rules above still do. Found 2026-12-03 when the pre-commit hook refused to commit the gate itself.
        return reasons
    text = read_text(path)
    if text is None:
        return reasons
    for line_no, line in enumerate(text.splitlines(), 1):
        stripped = line
        for allowed in ALLOW:
            stripped = re.sub(allowed, "<contact>", stripped)
        for pat, why in DENY_TEXT:
            if re.search(pat, stripped):
                reasons.append("%s line %d: %s" % (path, line_no, why))
        for pat, why in DENY_STUB:
            if re.search(pat, stripped):
                reasons.append("%s line %d: %s" % (path, line_no, why))
    return reasons


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--staged", action="store_true")
    args = ap.parse_args(argv)

    if args.files:
        files = args.files
    elif args.staged:
        files = staged_files()
    elif args.all:
        files = tracked_files()
    else:
        files = staged_files() or tracked_files()

    if not files:
        print("publish gate: no files to check (clean)")
        return 0

    bad = {}
    for f in files:
        if not os.path.exists(os.path.join(TREE, f)):
            continue                          # deleted in this commit
        r = check(f)
        if r:
            bad[f] = r

    print("publish gate: checked %d file(s) in %s" % (len(files), TREE))
    if not bad:
        print("VERDICT: CLEAN - nothing here belongs to the owner's machine rather than to the project")
        return 0
    print("VERDICT: REFUSED - %d file(s) must not be published\n" % len(bad))
    for f, reasons in sorted(bad.items()):
        print("  %s" % f)
        for r in reasons[:8]:
            print("     %s" % r)
        if len(reasons) > 8:
            print("     ... and %d more" % (len(reasons) - 8))
    print("\nFix by removing the file from the public tree (git rm --cached <file>), not by editing this gate.")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
