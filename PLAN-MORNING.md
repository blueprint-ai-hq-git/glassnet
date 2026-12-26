# Morning plan — 2026-12-26 (written 2026-12-25 21:25)

Owner's order: fresh MoE code, heavy testing (not just a smoke test), fix everything,
default model everywhere + wake-up working, one more good SFT, then restart the 5-day countdown.

## 0. Model / wake (first thing)
- `hermes config get model.default` must be `deepseek-v4.1-flash` (already set 2026-12-25).
- Re-enable the wake timer: `systemctl --user enable --now glassnet-wake.timer`
  (was disabled 2026-12-25 because opencode-go balance was empty). It reads
  `hermes config get model.default` itself -> will use deepseek-v4.1-flash.
- Verify one manual wake: `bash ~/.local/bin/glassnet_wake.sh` and check WAKE-LOG.txt has no rc=2.

## 1. NEW MoE code (fresh file, do not touch glassnet_moe.py — frozen tag moe-v1-frozen-fbbc9bc)
- New file `glassnet_moe_v3.py` written from scratch (nothing copied from v1/v2).
- Same rules: no steering code in public files, no PyTorch nn modules in the
  from-scratch paths, VRAM <= 3.8 GiB, checkpoints, ONE change at a time.

## 2. Testing: NOT a smoke test — grow the data and watch for breakage
- Unit: shapes, dtypes, param count, save/load exactness, gradient checks on all new ops.
- Loop tests with increasing amounts of data (small -> mid -> full) to catch the
  bugs that only show up when the data amount goes up (index/off-by-one, memory,
  overflow, loss scale, accumulation boundaries).
- Different loop types: micro-batch loop, accumulation loop, resume-from-checkpoint
  loop, eval loop, edge-case loop (1 token, max-seq, empty batch).
- Any failure -> fix the code, log the fix, re-run the loop. No claiming pass without output.

## 3. One more SFT (tomorrow) — get one good model
- Base: `roll-CLEAN-CHAT-100M/best.pt` (CE 2.2775) is still the best talker.
- Lesson from 2026-12-25: RL collapsed twice (RL1 symbol spam, RL2 "6emothers." reward hack).
  Do SFT first: short clean answers that end in <eos> (fixes looping + EOS stop 0/5).
- Then the speech gate (`eval_speech.py`).

## 4. Restart the 5-day countdown when the good SFT lands.
