# Incident: run 6 overwrote run 5's checkpoints (2026-11-09)

## What happened
Run 6 (6000 steps, started 18:26) wrote its checkpoints under run 5's filenames `scan5_ep*.npz`. Every one
of the 15 files in `lens/runs/chat/scan5_ep*.npz` has an mtime after 18:26, i.e. all of them were written
by run 6. **Run 5's checkpoints are gone, overwritten.** Its log, its published numbers (held-out loss
7.5663, accuracy 5.34%, KL 0.0102 nats) and its measurements all survive; only the weights do not.

## Root cause
The driver hardcoded the checkpoint prefix (`CK = f"lens/runs/chat/scan5_ep{SEED}"`). Run 6 was launched
with a different LOG path but the same driver, so its only distinct variable was the log file. Nothing
prevented two runs sharing a prefix.

## Fix
- The driver now takes `CK_PREFIX` from the environment (`CK_PREFIX=scan6`), so a run's checkpoint names
  follow its label rather than a constant baked into the file.
- **Correction to this document's first version:** it claimed the fix was already in when it was not. The
  first patch attempt changed the save path but never defined `CK`, which would have made the driver crash
  with a NameError on its next checkpoint. That was caught by verifying the patch instead of trusting it,
  and the definition is now in place and the file compiles.
- `run_scan6.sh` pins `CK_PREFIX=scan6`, and the comment records why it must never share a prefix.
- The 15 misnamed files were RENAMED (moved, not deleted) to `scan6_ep*.npz` with a sha256 receipt in
  `lens/runs/SCAN6-CKPT-RENAME.txt`.

## Still outstanding
Run 6's remaining saves (steps 4000-6000) will still land under `scan5_ep*` because the running process
loaded the old code. Those get renamed the same way when it finishes; the receipt file is where that is
recorded.

## What this teaches
The project rule is "never delete results". This incident broke the spirit of it without deleting
anything: a second run reused the same names and destroyed the first silently. Name collisions are a
deletion mechanism, so checkpoint prefixes are now per-run and explicit.
