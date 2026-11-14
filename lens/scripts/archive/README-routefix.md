# Why run_routefix.sh is archived (2026-11-13)

It did its job and then told the truth about its own result, which is why it is kept rather than deleted.

- It patched `forward()` so the route base includes the direct path, syntax-checked, then tested behaviour: with `route` on, zeroing
  `dmix` must cost more than 1.0 point of language accuracy (it cost 0.00 before the patch).
- The measurement came back **language 0.25% with dmix intact, 14.75% with dmix zeroed** - a **-14.50** damage figure. The patch
  changed behaviour enormously, in the wrong direction for a checkpoint trained under the old ordering: its `dmix` is frozen at
  initialisation (drift exactly 0.0000), so enabling the term injects 8.4M untrained parameters.
- The script reverted itself and `model.py` is byte-identical to `lens/model.py.before-routefix` (verified with `diff`). Exit code 5
  was the designed "self-check failed, reverted" path, not a crash.
- Its verdict WORDING was wrong - it tested `full - zeroed > 1.0`, a signed condition that reports a catastrophic change as "no
  change". That is fixed in the archived copy, and the lesson is recorded in `docs/ROUTE-FIX-NEEDS-RETRAIN.md`.

**Do not re-run it.** The fix it implemented is now an opt-in switch in `lens/model.py` (`GLASSNET_ROUTE_DIRECT`, default off, verified
to leave existing checkpoints bit-identical in behaviour), and the valid test of the fix is a TRAINING arm, not a patch:
`lens/scripts/run_route_arm.sh`.
