# C3 / FREEZE-EP13 — the joint arm (freeze + coverage) landed 5.70 below control

> **CORRECTED 2026-12-10 08:45.** This document's headline named the freeze as the cost. The freeze-only arm
> (`--freeze-mask`, same 8,400 wires, reach 73.83 %) lands **35.84 % at ep16 against the control's 36.06 %, i.e.
> freezing costs 0.22 points**, and the 5.48 gap to this arm's 30.36 is the **coverage forcing**. Read
> `docs/history/CON200-C3b-FREEZE-ONLY.md` for the measured split; the numbers below stand, the attribution does not.

Measured 2026-12-09 20:50–21:05 on this machine. Every number below was read from the files named beside it in
this run; none is copied from an earlier document.

## The question, written before the run

`denscon200_s1` (200 words per concept, coverage forced by a partition mask, re-picked every step) reaches
**29.90 % ASST at ep30**, 28.72 points below the matched-reach arm `densconmatch_s0` (58.62 %). `denscon200_s0`
— same 200-word budget, no coverage forcing — reaches **35.24 % at ep13** and **36.06 % at ep16**. So a 9.37-point
gap is open at ep13 between S0 and S1, and it can have two causes: the **coverage forcing** (paid immediately,
because 42 concepts x 200 wires must reach 6,256 words) or the **ownership motion** (paid every step, because the
mask is re-chosen from the current weights and the assignment never settles).

C3 isolates that by resuming **S0 from its own ep13 checkpoint** with `--density-partition`, 3 epochs. The control
is free and exact: S0's own ep14/15/16 from the same weights, same seed, and its saved RNG state.

## Prerequisites verified before launch, and two holes they exposed

- `denscon200_s0_ep13.npz` present (10,253,188 B) and `denscon200_s0_ep13_rng.json` present.
- Control re-read from `lens/runs/chat/denscon200_s0_history.jsonl` in this run: ep13 35.24, ep14 35.76,
  ep15 36.13, ep16 36.06.
- **`lens/sparse_assign.py` was absent from `HEAD`** (`git ls-tree -r HEAD`: 0 matches) although commit `46993ef`
  introduced it, 196 lines, with a self-test. Only `lens/__pycache__/sparse_assign.cpython-311.pyc` survived, and
  a `.pyc` inside `__pycache__` cannot be imported as a top-level module. Restored from source:
  `git show 46993ef:lens/sparse_assign.py > lens/sparse_assign.py`. Its self-test passes here:
  independent per-row top-200 → nnz 8400, in-degree 1.3427, **reach 74.30 %** (1,608 dead words);
  partitioned mask → nnz 8400, in-degree 1.3427, **reach 100.00 %**. That is the contrast CON200 rests on, now
  reproducible from source rather than from bytecode.
- **`chat_concepts_wide_all` exists only as bytecode** (1,879 B). Copied to `lens/scripts/chat_concepts_wide_all.pyc`
  so it imports as a sourceless module; verified by import, exports `FLOOR` and `build`. The missing-source debt
  stands and is not claimed otherwise.
- **Third defect, fixed in the trainer:** the resume RNG sidecar was looked up as `{--out}_ep{N}_rng.json`, but a
  resume continues a *different* arm, so a resumed run could never find the sidecar that belongs to the checkpoint
  it resumed — it logged "no RNG sidecar (it predates RNG saving)" while `denscon200_s0_ep13_rng.json` sat on disk.
  Now the sidecar is looked up under the resume checkpoint's arm name first
  (`lens/runs/_tmp/train_chat_prefix3_density.py:748-758`). This is what makes the arm an exact continuation and
  therefore what makes the free control valid.

## The run, and that it was not void

Launch log `lens/runs/chat/FREEZE-EP13-LOG.txt`, script `lens/scripts/run_freeze_ep13.sh`, `nice 19`, `ionice -c 3`,
3 threads, 0 MiB VRAM. Verbatim from that log:

    RESUME: loaded 5 parameter tensors from denscon200_s0_ep13.npz (epoch 13) -> continuing at epoch 14 of 16
    RESUME: shuffle RNG state restored from denscon200_s0_ep13_rng.json (exact continuation)
    DENSITY-PARTITION: mask built from step 0 weights -> nnz 8400, in-degree 1.3427, reach 6256/6256 words = 100.00 %, per-concept 200..200, HELD FIXED

G437's void conditions — resume epoch 13, nnz 8,400, control quoted from `denscon200_s0_history.jsonl` ep14-16 —
are all met, so the number counts.

## Result (`val_asst_acc`, by position, 5,979 held-out positions; `n=5,836` for the by-id column)

| epoch | frozen+coverage | S0 own (control) | delta | S1 own |
|---|---|---|---|---|
| 13 (resume point) | — | 35.24 | — | **25.87** |
| 14 | **29.29** | 35.76 | -6.47 | 26.34 |
| 15 | **30.31** | 36.13 | -5.82 | 26.14 |
| 16 | **30.36** | 36.06 | **-5.70** | 26.96 |

Best held-out of the run: 30.36 % at ep16 (`denscon200_s0frozenf13_best.npz`; ep14/15/16 checkpoints 10,252,184 B each).
Train acc rose 36.00 → 37.17 → 37.84 while held-out ASST went 29.29 → 30.31 → 30.36, and the VAL ppl rose
391.23 → 392.32 → 412.06: the last epoch is already paying held-out perplexity for a 0.05-point ASST gain.

## Gate G437, applied as pre-registered

Branches, fixed before this run (`lens/runs/PLANS.md:23808-23812`): **>= 34.56** freeze nearly free, the 9.37 is
coverage; **<= 31.06** ownership motion is the lever, fund one annealed-mask arm; **between** publish the split.

x = 30.36. **30.36 <= 31.06, so the second branch fires: ownership motion is the lever.**

What the same numbers also say, and must be printed beside that verdict:

- The frozen+coverage arm is **3.40 points ABOVE S1's own ep16** (30.36 vs 26.96) — i.e. a mask that is chosen once
  and held already beats a mask re-chosen every step at matched epoch. So "churning the mask is harmful" is measured;
  "freezing is cheap" is not: it still costs 5.70 against unfettered S0.
- The cost is **not** a one-off paid at step 0. It shrinks slowly (6.47 → 5.82 → 5.70) but is present at every epoch
  measured, which is why 3 epochs cannot settle whether it converges to ~0 or plateaus near 5.
- My prediction, on record before the run (PLANS.md:23779): ep16 lands **30-34 %**. Observed 30.36, inside the range
  and 0.70 below the branch boundary — the arm landed just far enough to fire the branch I did not expect.

## The arithmetic that is NOT available

S1 ep30 is 29.90 and this arm's ep16 is 30.36, but they are different epochs on different schedules: do not subtract
them and call the difference "the freeze". The only matched-epoch comparisons are the rows above. A decomposition of
the 9.37 into "freeze = 5.70, coverage = 3.67" would require the coverage-only arm at ep16 with the same 3-epoch
continuation, which has not been run.

## Next, per the branch that fired

One arm with an **annealed** mask (a schedule from free ownership to frozen ownership) rather than a mask chosen
once. Its bar, already written: `b >= 0.6` at no more than 1.5 points below the matched arm's 58.62. The 3-line
freeze-only arm (build the mask once by `argpartition` and reuse it, no coverage forcing) remains the cheaper
deliverable that separates freeze from coverage and is unimplemented as of this run.
