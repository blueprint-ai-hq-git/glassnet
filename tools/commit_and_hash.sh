#!/bin/bash
# Commit and print the REAL hash, so a message can never quote a hash that does not exist.
# Written 2026-11-21 12:15 after I twice typed a commit hash into a report from memory instead of reading it back.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1
git -c user.email=blueprintai.help1@gmail.com -c user.name="Blueprint AI" add -A || exit 1
git -c user.email=blueprintai.help1@gmail.com -c user.name="Blueprint AI" commit -q -m "$1" || { echo "NOTHING_TO_COMMIT"; exit 0; }
git log --oneline -1 | cut -c1-7
