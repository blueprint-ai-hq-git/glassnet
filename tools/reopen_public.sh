#!/bin/bash
# reopen_public.sh - put the curated repository back on public, but only if the privacy gate passes.
#
# Why this exists: the repository was set private on 2026-11-09 after a release download was found to contain
# internal files and personal identifiers. Re-opening it is a two-state operation and it must never be done by
# hand while a gate is failing, so the gate runs first and the script refuses on any high-severity hit.
#
# Usage:
#   bash tools/reopen_public.sh            # dry run: checks the gate and prints what it would do
#   bash tools/reopen_public.sh --apply    # actually set the repository public
#
# It does NOT touch the tag or the release. Re-point those separately if the tree changed:
#   git tag -f v0.1.0 && git push -f origin v0.1.0
set -u
unset PYTHONPATH PYTHONHOME

PROJ="/run/media/yahya/HARD DISK 4/GlassNet"
PUB="/home/yahya/glassnet-public-prep"
REPO="blueprint-ai-hq-git/glassnet"
APPLY=0
[ "${1:-}" = "--apply" ] && APPLY=1

cd "$PROJ" || exit 1

echo "== 1. privacy gate on the curated tree =="
"$PROJ/.venv-gpu/bin/python3" tools/check_pii.py "$PUB" --label "curated tree" --json /tmp/gate_pii.json
rc=$?
if [ $rc -ne 0 ]; then
  echo "GATE FAILED: high-severity personal data is still in the curated tree. Not touching visibility."
  exit 1
fi
echo "gate passed (exit 0)"

echo
echo "== 2. what would be public =="
echo -n "files in the curated tree: "
git -C "$PUB" ls-files | wc -l
echo -n "commit: "
git -C "$PUB" rev-parse --short HEAD
echo -n "tag v0.1.0 points at: "
git -C "$PUB" rev-parse --short v0.1.0 2>/dev/null || echo "(no tag)"

echo
echo "== 3. visibility =="
cur=$(gh api "/repos/$REPO" --jq '.private')
echo "current private flag: $cur"
if [ "$cur" = "false" ]; then
  echo "already public, nothing to do"
  exit 0
fi

if [ $APPLY -eq 0 ]; then
  echo "DRY RUN: would run 'gh api -X PATCH /repos/$REPO -f private=false'"
  echo "Re-run with --apply to do it."
  exit 0
fi

echo "setting public..."
gh api -X PATCH "/repos/$REPO" -f private=false --jq '"now private=" + (.private|tostring)'
echo -n "anonymous reachability check: "
curl -s -o /dev/null -w '%{http_code}\n' "https://api.github.com/repos/$REPO"
echo "NOTE: old pre-fix commits may still be fetchable by direct SHA until GitHub garbage-collects them."
echo "      If that matters, file a support request to purge cached views before announcing the repo."
