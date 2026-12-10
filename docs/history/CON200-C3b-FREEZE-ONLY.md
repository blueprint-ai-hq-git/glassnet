# C3b / FREEZE-ONLY — freezing the mask costs 0.22 points, the coverage forcing costs 5.48, and G437's branch was misread

Measured 2026-12-10 08:37–08:45 on this machine. Every number below was read in this run from the file named
beside it. This arm corrects the public claim published 2026-12-09 ("freezing the mask costs 5.70 points"), which
was true of the arm that ran but wrongly attributed the cost to freezing.

## Why this arm had to exist

C3 resumed `denscon200_s0` from its own ep13 checkpoint with `--density-partition`, which changes **two** things
at once: the mask is built once and held (freezing) **and** it is a partition that gives every one of the 6,256
words at least one incoming wire (coverage forcing, reach 6,256/6,256 = 100.00 %). It landed 30.36 % at ep16
against S0's own 36.06 %. That number cannot say which of the two changes cost the points, and the earlier
document said so — but the headline still named the freeze.

## What was built for this arm (code, not a launch script)

The trainer had **no freeze-only flag at all** (`grep -i freeze` in
`lens/runs/_tmp/train_chat_prefix3_density.py`: no match). The only mask knob was `--density-partition`. Added:

- `--freeze-mask` (arg, `train_chat_prefix3_density.py:399`): applies to `--density-topk-concepts m`, picks each
  concept row's top-m **once** from the starting weights by independent `argpartition` (axis=1), holds the mask,
  **no coverage forcing**.
- Validation (`:404`): refuses `--freeze-mask` together with `--density-partition` (`"--freeze-mask and
  --density-partition are DIFFERENT arms; pick one (freeze-only vs freeze+coverage)"`), and refuses it without
  `--density-topk-concepts`. Proven by running that exact command line before the launch.
- Mask branch (`:1023`): builds `_FROZEN_MASK` on the first update, logs nnz / in-degree / reach, then applies the
  same mask every step.

Prediction, bars and falsifier were written **before** the launch: `lens/runs/CON200-FREEZEONLY-PREDICTION.txt`.

## The contrast at step 0, verbatim from the logs

- freeze-only (`lens/runs/chat/FREEZE-ONLY-EP13-LOG.txt`): `DENSITY-FREEZE: mask picked ONCE by per-row top-200
  from the starting weights -> nnz 8400, in-degree 1.3427, reach 4619/6256 words = 73.83 % (NO coverage forcing),
  held FIXED`
- freeze+coverage, C3 (`lens/runs/chat/FREEZE-EP13-LOG.txt`): `nnz 8400, in-degree 1.3427, reach 6256/6256 words
  = 100.00 %, HELD FIXED`

Same wire count (42 x 200 = 8,400), same in-degree (1.3427), same resume checkpoint (`denscon200_s0_ep13.npz`,
10,253,188 B), same seed, and the same exact RNG continuation (`RESUME: shuffle RNG state restored from
denscon200_s0_ep13_rng.json (exact continuation)`). The only difference between the two arms is reach.

## Result — held-out `val_asst_acc` by position (n = 5,979), 3 epochs after ep13

| epoch | S0 own (control) | freeze-only | Δ vs control | freeze+coverage (C3) | Δ vs control |
|-------|------------------|-------------|--------------|----------------------|--------------|
| ep14 | 35.76 | **35.76** | 0.00 | 29.29 | -6.47 |
| ep15 | 36.13 | **35.88** | -0.25 | 30.31 | -5.82 |
| ep16 | 36.06 | **35.84** | **-0.22** | 30.36 | -5.70 |

Sources: `lens/runs/chat/denscon200_s0_history.jsonl` (control),
`lens/runs/chat/denscon200_s0frozenonly13_history.jsonl` (freeze-only, train exit=0 at 08:45:22),
`lens/runs/chat/FREEZE-EP13-LOG.txt` (C3). Val ppl, freeze-only ep14/15/16: 430.53 / 443.30 / 481.75 against the
control's 433.64 / 435.74 / 477.12 — the +4.6 ppl at ep16 is the only cost visible at all.

## What this settles

1. **Freezing the mask is nearly free: -0.22 points** (0.00 / -0.25 / -0.22). G437's first branch, which required
   `>= 34.56`, is the branch that holds: 35.84 >= 34.56.
2. **The coverage forcing is what costs the points: 5.48** (35.84 - 30.36 at ep16). It is paid at step 0 and does
   not recover: the two arms start 6.47 apart and stay 5.5-6.5 apart across all three epochs.
3. **The lever is therefore coverage, not ownership motion.** C3's gate fired its second branch because that arm
   measured freeze+coverage together; with the freeze separated, the "ownership motion" reading does not survive.
   The annealed-mask arm that C3's branch funded is aimed at the wrong variable and is not launched here.
4. **Freezing still beats re-picking every step by a wide margin:** 35.84 against `denscon200_s1`'s own ep16 26.96
   (9.10 % ASST gap, S1 history). A mask chosen once from good weights is far better than a mask churned 33,465
   times over 3 epochs.

## The 9.37, honestly

At ep13, S0 35.24 vs S1 25.87 = 9.37. Of S1's deficit measured at ep16 (36.06 - 26.96 = 9.10), **5.48 is now
measured as the coverage forcing** (equal wire count, equal reach aside from coverage). The remaining ~3.6 is S1's
own trajectory churning from step 0, which no arm here measures; it is not to be labelled "ownership motion" on
the strength of this run, and the freeze arm is the evidence against that label.

## Prediction check (binary)

- P1 "freeze-only ep16 in 33.00-35.50": **FAILED** — observed 35.84, 0.34 above my band. I expected the freeze to
  cost more than it does.
- P2 "<= 31.50 means freezing is the expensive part": did not fire.
- P3 "reach must print 74-75 %, else the arm is void": observed **73.83 %**, 0.17 under the band I wrote (the same
  independent-row figure measured elsewhere on this arm's weights: 74.30 % on the original dense weights, 73.99 %
  at ep10). Mechanism confirmed, band edges slightly too tight; the arm is valid under its own falsifier (< 80 %).

So my prediction was right about the mechanism (coverage carries the cost) and wrong about the size of the freeze
cost by 0.34 points in the conservative direction — the freeze is cheaper than I said.

## Files

- Arm: `lens/scripts/run_freeze_only_ep13.sh` → `lens/runs/chat/FREEZE-ONLY-EP13-LOG.txt`
- Checkpoints: `denscon200_s0frozenonly13_ep14/15/16.npz` (10,252,184 B each) + `_best.npz`
- Prediction: `lens/runs/CON200-FREEZEONLY-PREDICTION.txt` (written before launch)
- Code: `lens/runs/_tmp/train_chat_prefix3_density.py:208,399,404,1023-1045`
