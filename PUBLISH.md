# How publishing works now (after the 2026-11-09 privacy fix)

The working repository on this disk holds EVERYTHING: the readable core, the 1,100+ internal scripts, the
research notes, the run logs. It is NOT the public repository and it must never be pushed to one.

The public repository (github.com/blueprint-ai-hq-git/glassnet) is a curated subset: 95 files.

## Rule
- `origin-DISARMED-*` in this folder is the old remote and must not be re-enabled or pushed to.
- Public updates are made in the separate publish clone at `/home/yahya/glassnet-public-prep`, which holds
  the curated history and is the only folder with a live `origin`.
- Never `git push` from the working repository.

## Publish procedure
1. Make the change here, verify it with real output.
2. Copy only whitelisted files into the publish clone:
   README.md LICENSE LICENSING.md CLA.md STATUS.md pyproject.toml glassnet/ examples/ notebooks/ models/
   tests/ docs/assets/ docs/*.md lens/*.py
3. Scrub before copying: no personal name, no `/home/yahya`, no machine specs, no internal paths.
4. Commit and push from the publish clone only, then confirm the public tree count with:
   `gh api /repos/blueprint-ai-hq-git/glassnet/git/trees/main?recursive=1 --jq '[.tree[]|select(.type=="blob")]|length'`
5. If a release exists, re-create its tag on the new commit, or the download keeps serving the old tree.

## 2026-11-09 21:40 - the repo is PRIVATE until the old objects are gone
A force-push replaced the branch, but the pre-fix commit `afdd14d` was still fetchable by SHA from the public
API (verified: `gh api .../commits/afdd14d` returned it). So the repository was set private as a protective
step: anonymous access to the repo AND to the old SHA now returns 404 (verified). The curated 95-file tree is
still there, intact; it is simply not public until we choose how to finish:
 a) ask GitHub support to purge the cached/unreachable objects, then set public again (keeps stars and history
    of the curated branch),
 b) delete and recreate the repository (guaranteed clean, loses stars, clones and traffic records),
 c) leave it private.

## Pre-publish gate (added 2026-11-09 after the second check)
Run this and it must exit 0 before anything is pushed:

    python3 tools/check_pii.py <curated tree> --label release

It groups results by file ending, so an entire class of file cannot be missed. The first check missed the
disk label ("HARD DISK 4") everywhere and the project email in three documents; this one caught 18 hits in
16 files that the git-grep pass did not see.

## 2026-11-10 - public repo rebuilt clean, and two safety nets now run forever
- `tools/pii_audit_llm.py` = keyword pass + independent AI confirmation + second AI verification + removal.
- `tools/pii_audit_run.sh` + `glassnet-pii-audit.timer` = runs every 30 minutes, Persistent, logs to
  `lens/runs/PII-AUDIT.log`. A clean tree costs about a second because the AI is asked only about candidates.
- `tools/reopen_public.sh` = the pre-publish gate: it refuses to make anything public while a high-severity
  hit exists.
- The old repository was renamed to `glassnet-private-archive` and kept private; a NEW repository owns the
  old URL with only the 95-file curated history, so no old commit is reachable there at all.
- Proof of the public state comes from an anonymous download of the release, scanned by ending, not from the
  repository page.

## Contact address: kept on purpose (decision 2026-11-10)

`blueprintai.help1@gmail.com` stays as the project contact and as the commit author address. Yahya's decision:
"let just don't change it let it be". It is a project address, not his personal one, and it exists so people can
reach out.

Recorded so nobody "tidies" it later:
- `tools/check_pii.py` reports this address as **info**, never **high**, by exact match against `PROJECT_CONTACTS`.
  Tested both directions: the address alone -> info, exit 0; a private address alone -> HIGH, exit 1.
- `tools/pii_audit_llm.py` excludes it from the redaction rule.
- The Google Account email is **not** being changed: that is a sign-in identity behind the owner's password and
  2FA, not the agent's to touch.
- Commit authorship is **not** being rewritten.
