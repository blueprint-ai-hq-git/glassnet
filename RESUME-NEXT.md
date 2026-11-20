# RESUME NEXT SESSION - read this first

**ALSO READ `lens/runs/CHECKLIST.md` FIRST** - from 2026-11-20 the running list lives there (done / running with percent / not done),
and it is pasted into chat with every update. Agreed with Yahya on 2026-11-19 night.

Written 2026-11-19 ~17:50, immediately before the user force-shutdown the machine because it froze during a game.

## The machine will restart

A systemd **user** unit was enabled while it was still up:

```
systemctl --user is-enabled glassnet-afterboot.service   ->  enabled
runs: lens/scripts/run_after_boot.sh
```

On the next login it waits 60 s, then relaunches `lens/scripts/run_agekey_end2end.sh` (the age-key end-to-end arm, 6000 steps) and logs everything to
`lens/runs/AFTER-BOOT.txt`. Nothing else is needed from anyone. If it did not start, run by hand:

```
cd "/run/media/yahya/HARD DISK 4/GlassNet" && bash lens/scripts/run_after_boot.sh
```

## What was running when the machine was stopped

- `win6kage` (AGE_KEY=1, window bank K=8, tied readout, 6000 steps, seed 0) reached **step 5025 of 6000**.
  Checkpoints `lens/runs/chat/win6kage_K8_ep{RESUME}` - specifically `ep4750` and `ep5000` - are on disk and are KEPT as evidence.
- It did **not** reach its pre-registered endpoint (6000 steps), so it must not be graded as if it had.
- Everything else finished: `win6k` (the qualified-budget window-vs-control pair), `winseeds`, `winsrescore2`, `agekey`/`agekeyseeds` (the delayed-recall
  probe at 3 seeds), `draw10`.

## THE RESUME GAP: FIXED 2026-11-19 18:15 (verified in check mode)

`lens/scripts/train_tokmem_chat.py` had **no resume path** - passing `RESUME=` was silently ignored and it trained from step 0, and there was no schedule
restore either, so a weight load would have re-warmed `lr` from `LR0` (the bug fixed in `train_scan9.py` with `SCHED_START`/`SCHED_TOTAL`).

**Now implemented with the semantics that matter:**
- `STEPS` is the **absolute endpoint**; the step number is read from the checkpoint filename (`_ep{N}.npz`).
- `lr` is computed from the **absolute** step against that same endpoint, so a resumed run follows the schedule the uninterrupted run would have followed.
- It **refuses to run** if the file is missing, if **any** model or bank tensor is absent (naming them), if the filename has no step number, or if the
  checkpoint is already at/past the endpoint. No silent no-op.
- `RESUME_CHECK=1` validates and exits without training.

Verified output (the only claim made here):
```
RESUME: loaded 7 model + 4 bank tensors from lens/runs/chat/win6kage_K8_ep5000.npz; continuing steps 5001..6000;
        lr at first resumed step 0.007496 (absolute schedule, no re-warm); ema is NOT in the checkpoint so it restarts from this run's first loss,
        and the RNG/batch order is NOT restored - this continues the WEIGHTS faithfully but not the exact batch stream
RESUME CHECK OK: every tensor matched, schedule anchored, nothing trained (RESUME_CHECK=1)
```

**Not yet verified:** that a resumed run reproduces an uninterrupted run's trajectory. The batch stream differs by design (RNG not restored), so the test that
matters is a short resume followed by comparing its first logged loss against the original run's line at the same step, and treating any gap as the known
RNG difference rather than claiming bit-exactness.

The boot job now resumes from the furthest checkpoint instead of restarting: dry check prints `would resume from ...win6kage_K8_ep5000.npz (ep 5000)`.

## Where the work actually stands (all measured today, all published)

- **Age key is decisive on delayed recall**: delay 8, three seeds, **85.61% +/- 4.09** with the key vs **20.61% +/- 0.70** without (chance 3.12%), per-seed
  deltas **+63.4 / +69.5 / +62.1**. Cost: 1,024 params, 0.06% of a 1.68M model. Delay 16 is positive but variable (46.68% +/- 14.78) because it is the
  buffer's edge.
- **Root cause it fixes**: the window bank's read had no position/age term, so a full window read as a blend - measured, the nearest real token to a
  uniform 16-slot read is one of the 16 only **5.0%** of the time.
- **On real text the PLAIN window buys nothing**: +0.06 trainer / +0.32 independent at the qualified 6000-step budget (bar +0.5) - falsifier fired. Both arms
  beat the matched constant (13.14%) by **7.16 and 7.48 points**, the first properly qualified arms here.
- **Instrument facts established today**: draw noise at ~23% accuracy is **sd 0.93, range 2.77** (not the 0.41 published earlier - that came from a 12%
  checkpoint); the trainer's forward and the independent evaluator agree to **+0.06 points on identical windows**, so their ~2-point gap is window selection,
  not a code bug; **paired** comparisons on identical windows have SE **0.009** and are the only way to resolve sub-point effects.
- **FLAW 4 (`<unk>`) is worth ~0 points and its arm was cancelled before it cost 7 hours**: 83% of all accuracy comes from the top-20 tokens (45% of
  positions), and the model scores **0.00%** on both rare bands, so real tokens cannot rescue `<unk>` positions.
- **Where the headroom is**: the **r21-500 band is 36.08% of positions at only 8.13% accuracy**; moving it to 20% would add **+4.3 points**. That is the next
  architecture experiment, and it is a readout/capacity question, not a data question.

## Next three things, in order

1. Finish or faithfully repeat `win6kage` to 6000 steps and grade it on **both** instruments against `win6kon` (the paired control). Falsifier unchanged: no
   gain on both instruments means the key fixes synthetic recall only.
2. Design the r21-500 readout experiment (the ~4.3-point headroom), with its prediction and falsifier written before launch.
3. Fix the resume gap above so a shutdown never costs an arm again.

## Nothing was lost

`sync` was run on the disk, the public repo is clean at **9de4a58** (remote verified equal), and `lens/runs/AUTOPILOT-LOG.md` holds 12,470+ lines of this
session. Uncommitted local project files (`docs/history/EXPOSURE-BIAS.md`, `lens/api.py`, `lens/concepts.py`) are pre-existing edits from earlier work, left
untouched and flushed to disk.


# MACHINE DOWN FOR GAMING - 2026-11-20 10:58

Yahya is shutting the computer down and will play games afterwards. He reports the machine FREEZES
(mouse included) when he plays. Nothing heavy must start on the next boot until the GPU question is
answered.

## What is stopped
- untied6k stopped at step 3400/6000. 13 checkpoints kept, latest `lens/runs/chat/untied6k_K8_ep3250.npz`.
  Resume path exists and is verified: `RESUME=lens/runs/chat/untied6k_K8_ep3250.npz` via `lens/scripts/run_untied6k.sh`.
- `glassnet-afterboot.service` DISABLED by hand (it auto-ran training on every boot).
- `glassnet-wake.timer` DISABLED by hand (it wakes the agent every 15 min, which can launch work).
- Everything flushed with `sync`.

## GPU evidence captured while it was still up (lens/runs/FREEZE-EVIDENCE-2026-11-20-1056.txt)
- `nvidia-smi` -> **"Unable to determine the device handle for GPU0: 0000:01:00.0: Unknown Error / No devices were found"**
  while the machine was otherwise idle and healthy (load 5.7, 5.5 GB RAM free, swap untouched at 668K).
- The card IS still enumerated on the bus: `01:00.0 VGA ... TU116 [GeForce GTX 1660 SUPER] [10de:21c4]`, kernel driver `nvidia` in use.
- Kernel log at the moment of the query: repeated
  `NVRM: _issueRpcAndWait: rpcSendMessage failed with status 0x0000000f for fn 76 sequence ...`
  `NVRM: nvAssertFailedNoLog: Assertion failed: 0 @ rpc.c:2090`
  That is the driver failing to talk to the GPU's firmware channel - a wedged GPU, not a busy one.
- Machine: Gigabyte B550M DS3H, Ryzen 5 4650G (has integrated graphics), 14 GB RAM, 4 GB swap nearly unused.
  So this is NOT memory exhaustion and NOT swap thrash.

## Next-boot checklist, in order
1. Fresh boot, do NOT start any project training, do NOT run any model.
2. `nvidia-smi` immediately. If it reports "No devices were found" again on a COLD boot with nothing
   running, the card or its power/slot is the fault, not our software.
3. If it works on a cold boot and dies later, capture the Xid:
   `journalctl -k -b | grep -iE 'xid|nvrm'` and note the Xid number (13/31/43/62/79 mean different causes).
4. Check driver version: `nvidia-smi --query-gpu=driver_version --format=csv`. The 470 vs 535+ split matters
   for the 1660 SUPER.
5. Thermal and power while idle and under a short load: `nvidia-smi dmon` (temperature, power draw).
   A 1660 SUPER in a small OEM-style case with a weak PSU wedges exactly like this under game load.
6. Hardware suspects, cheapest first: reseat the card and its 8-pin, blow out the cooler, then test another PSU.
7. Only after the GPU reads healthy: re-enable the afterboot unit and resume untied6k from ep3250.

## Project state that is safe
- Public repo pushed and clean; organisation page rebuilt (profile README, description, website, 7 topics).
- Phase 1-4 light gates re-run today and passing: gradcheck PASS (worst 1.02e-10), library tests 7/7,
  ckpt guard 4/4, regressions 4/4, XOR gate PASS.
- verifier had a wrong-path bug (looking in tools/runs and tools/phase*.py); fixed to anchor on the project root
  and to use gates/. Full 13-step run NOT executed (it trains 3 seeds per phase and the machine is needed for games).
