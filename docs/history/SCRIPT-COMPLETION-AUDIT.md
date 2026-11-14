# 41 of 46 runner scripts can report COMPLETE after a failing step

Found while fixing my own bug, and the count is worse than the one instance.

## How it surfaced
`lens/scripts/run_confidence_audit.sh` ran the audit, the audit exited **rc=1** with `FileNotFoundError` (wrong checkpoint
name), and the script still printed `CONFIDENCE-AUDIT COMPLETE`. The wake watching that chain therefore reported a
successful run of something that never ran. A wrapper that lies about failure is worse than no wrapper, because it turns
a loud error into a quiet false record - and this project's whole claim is that the record can be trusted.

## The count
`tools/check_script_completion.py` (static check, edits nothing):

```
scripts with a COMPLETE banner: 46 of 802 scanned in lens/scripts
  UNGUARDED  3      prints COMPLETE, never captures an exit code
  MIXED      38     captures a code somewhere, but the banner is not conditioned on it
  GUARDED    5      banner only printed after an explicit non-zero test
```

So **41 of 46 can print COMPLETE without a failure test.**

## What I did and did not do
- Fixed the five current-line scripts to capture `rc` and `exit "$rc"` before the banner:
  `run_confidence_audit.sh`, `run_failure_attribution.sh`, `run_calibration.sh`, `run_unk_audit.sh`, `run_dropunk_d1024.sh`.
  Verified the guard pattern separately with a deliberately failing script: it printed `TEST FAILED rc=1` and exited 1.
- **Did not mass-edit the other 41.** Changing dozens of arm scripts at once, none of which are running, is how quiet
  breakage happens. The check is now a tool, so each gets fixed as it is next used, and the linter can gate a release
  (`exit 1` while any unguarded script exists).

## A second bug, in the checker itself
Version 1 of the checker accepted any `|| exit` as a guard, which made every script starting with `cd "..." || exit 1`
look guarded: it reported **46 of 46 GUARDED**, a false all-clear. Fixed to require an explicit `[ "$rc" -ne 0 ]` style
test. Then my first patch attempt generated an invalid regex (`(rc|?)`) and crashed the checker with a traceback - caught
because the output was empty rather than a table.

Both mistakes are the same shape as the original defect: a check that passes when it should fail. Worth recording for that
reason alone.
