#!/bin/bash
# publish.sh - the ONLY way anything reaches the public repository.
#
# Why this exists: on 2026-11-10 I ran the privacy gate by hand with an unquoted interpreter path
# ("/run/media/yahya/HARD DISK 4/GlassNet/.venv-gpu/bin/python3"), got exit code 127 (command not found,
# the path split on the space), and pushed anyway. The tree happened to be clean, but the gate had not run.
# The quoting now lives in one place, inside this script, so that mistake cannot repeat.
#
# Usage:
#   bash tools/publish.sh              # gate + show what would be published (no push)
#   bash tools/publish.sh --apply      # gate, commit, push to the public repository
set -u
unset PYTHONPATH PYTHONHOME

PROJ="/run/media/yahya/HARD DISK 4/GlassNet"
PUB="/home/yahya/glassnet-public-prep"
PY="$PROJ/.venv-gpu/bin/python3"
REPO="blueprint-ai-hq-git/glassnet"
APPLY=0
[ "${1:-}" = "--apply" ] && APPLY=1

# a missing or empty folder makes os.walk yield nothing, which would make the gate pass vacuously
if [ ! -d "$PUB" ]; then echo "TARGET MISSING: $PUB - refusing"; exit 2; fi
nfiles=$(git -C "$PUB" ls-files 2>/dev/null | wc -l)
if [ "$nfiles" -lt 1 ]; then echo "TARGET EMPTY: $PUB has 0 tracked files - refusing"; exit 2; fi
echo "target: $PUB ($nfiles tracked files)"

echo "== 1. privacy gate (keyword) =="
"$PY" "$PROJ/tools/pii_audit_llm.py" --path "$PUB" --no-llm --quiet
rc_kw=$?
echo "   keyword gate exit: $rc_kw"

echo "== 2. privacy gate (independent brain) =="
"$PY" "$PROJ/tools/pii_audit_llm.py" --path "$PUB" --json /tmp/publish_gate.json > /tmp/publish_gate.log 2>&1
rc_ai=$?                       # captured directly: piping into tail would report tail's status, not the audit's
tail -6 /tmp/publish_gate.log
echo "   audit exit: $rc_ai"

if [ $rc_kw -ne 0 ] || [ $rc_ai -ne 0 ]; then
  echo "GATE FAILED. Nothing will be published."
  exit 1
fi

echo "== 3. what would go public =="
git -C "$PUB" ls-files | wc -l | xargs echo "   files:"
git -C "$PUB" rev-parse --short HEAD | xargs echo "   commit:"
git -C "$PUB" status --porcelain | head -20

if [ $APPLY -eq 0 ]; then
  echo "DRY RUN. Re-run with --apply to commit and push."
  exit 0
fi

echo "== 4. commit and push =="
cd "$PUB" || exit 1
git add -A
if git diff --cached --quiet; then
  echo "   nothing to commit"
else
  git -c user.name="Blueprint AI HQ" -c user.email="blueprintai.help1@gmail.com" \
      commit -q -m "publish: verified by the privacy gate (keyword + independent brain)"
fi
git push origin main 2>&1 | tail -2

echo "== 5. verify the PUBLIC download, not the working copy =="
sleep 3
rm -rf /tmp/publish_verify && mkdir -p /tmp/publish_verify
curl -sL -o /tmp/publish_verify.tgz "https://codeload.github.com/$REPO/tar.gz/refs/heads/main" \
  && tar xzf /tmp/publish_verify.tgz -C /tmp/publish_verify
"$PY" "$PROJ/tools/check_pii.py" /tmp/publish_verify --label "PUBLIC download after publish" | tail -12
verify_rc=$?
echo "   public scan exit: $verify_rc"
exit $verify_rc
