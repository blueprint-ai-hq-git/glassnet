# CON200 S1 - the full-coverage arm costs 28.72 points of ASST

Pre-registered as round 72 C1 (G435, `lens/runs/PLANS.md`). Bar written before the run, not after.
Measured 2026-12-09 19:33:21 IST, train exit=0, 3 h 15 m wall (start 16:18:09).

## What the arm is

`denscon200_s1`: 42 concepts x 200 word slots = **8,400 live wires** (`nnz`), `--density-partition`,
seed 0, 30 epochs, 356,940 train / 7,130 val windows, assistant-by-position targets.
`lens/runs/chat/denscon200_s1_log.json` `args`: `density_topk_concepts=200`, `density_partition=True`.

Control: `densconmatch_s0`, the same configuration with `density_topk_concepts=2980` and no partition.
The only two differing keys across the two `args` dicts are `density_topk_concepts` (200 vs 2980) and
`density_partition` (True vs absent) - plus `out`. That is the arm's own audit of its own identity.

## Void checks, from the arm's own artifacts

| check (G435's void clause) | required | measured | source |
|---|---|---|---|
| reach | 6,256 / 6,256 | **6,256 / 6,256 = 100.00%** | `lens/runs/chat/DENSITY-CONCEPTS200-S1-LOG.txt` (census 19:33:22) |
| in-degree | 1.3427 +- 0.02 | **1.3427** (min 1, max 7) | same census |
| dump epoch == accuracy epoch | equal | **ep30 == ep30** | `denscon200_s1_ep30.npz` vs history row 30 |

Not void. Note 100% reach is true **by construction** of `--density-partition`, not an achievement: the flag
rebuilds the mask from the weights, so every word is reachable unless a word has no incoming wire at all.

## The number

Held-out assistant accuracy by position, `val_asst_acc`, `lens/runs/chat/denscon200_s1_history.jsonl`:

    ep24 28.87   ep25 29.42   ep26 29.45   ep27 29.27
    ep28 29.84   ep29 30.01   ep30 29.90        best = 30.01 at ep29

Final epoch also: VAL ppl **994.24**, VAL acc **25.54%** (`DENSITY-CONCEPTS200-S1-LOG.txt`, "final VAL" line).
Its own concept audit at ep30: **32 of 42** concepts pass, coverage 100.00%.

Control, same split, same seed, `lens/runs/chat/densconmatch_s0_history.jsonl` row 30: **58.62%**.

    58.62 - 29.90 = 28.72 points

## Gate G435, branch 2 FIRES

G435's ASST branches: `>= 50.0` -> coverage is cheap; `<= 35.0` -> coverage costs `>= 23.6` points and the
claim is retired; `35.0 < x < 50.0` -> publish the ladder. **29.90 <= 35.0**, so branch 2: the cost is
**28.72** against the pre-registered floor of 23.6. Owning ~200 words per concept at full vocabulary
coverage is not cheap at this budget - it is the most expensive single knob measured on this trunk.

## What this does NOT say

- **Not attributed to word count alone.** Two knobs move together (200 vs 2,980 words per concept, and
  partition on vs off), so 28.72 is the joint cost of "own 200 words each at full coverage". A one-knob
  arm (2,980 words WITH partition, or 200 without) has not been run. Same caveat already recorded for S0 vs S1.
- **`b_200` and `n_pf` are measured as of 20:00** (`docs/history/NAME-AUDIT-CON200.md`,
  `lens/runs/NAME-AUDIT-denscon200_s1.json`): at the registered parameter-free gate (precision >= 0.5 and
  lift >= 1.25, PLANS §431.5) this arm names **14 of the 24 concepts with >= 30 positives**, against 19 of 25
  for the matched 2,980-wire arm on the same gate and same 4,000 held-out windows; the shipped constant-0.5 cut
  names 32 of 42, reproducing the trainer's own ep30 audit exactly. Firing law
  `logit(fires) = 0.3169 * logit(support) - 1.2749`, R^2 0.155, so the pre-registered intercept 0.70-0.95 was
  missed in sign. The trainer's own "32 of 42 concepts above its floor" is therefore not the same instrument as
  the gate and does not substitute for it.
- **The "retire" target was never public.** G435 branch 2 says retire "wires a reader can follow at full
  vocabulary coverage" from every surface. Searched `STATUS.md`, `README.md`, `docs/`: the phrase does not
  appear, so there is nothing to retract - the cost curve is published instead as a new measurement.
- **Not a comparison to S0.** `denscon200_s0` is VOID by its own guard (73.85% reach) per commit ba35e60,
  so its 35-36% ASST is not a control and is not used here.

## Reproduction, and the two files that had gone missing

The naming half was re-run from scratch in this tree on 2026-12-09 evening, not quoted from the 20:00 log,
and it printed the same numbers to the digit:

    PARAMETER-FREE p@k lift>=1.25 (full): 14 of 24 concepts with >=30 positives (42 total)
    shipped constant 0.5: 32 of 42
    firing law logit(fires) = 0.3169 * logit(support) + -1.2749   R^2 0.155  (n=42)

Command (from the repository root, 4,000 held-out windows, ~10 s of CPU, no GPU, no training):

    PYTHONPATH="$PWD:$PWD/lens:$PWD/lens/scripts:$PWD/lens/runs/_tmp" \
    TC_CONCEPTS=chat_concepts_wide_all CHAT_DATA_DIR="$PWD/data/chat/prepared_bpe" \
    .venv-gpu/bin/python3 lens/scripts/audit_names_density.py \
      lens/runs/chat/denscon200_s1_ep30.npz lens/runs/NAME-AUDIT-denscon200_s1.json --windows 4000

That command did not work when this result was first written, and the reason is worth recording: the audit
imports two project modules that were **not in the repository at all** - `chat_data` (the window/target
builder) and `chat_concepts_wide_all` (the 43 defined concepts this arm keeps 42 of at floor 0.0005). The
first was restored here from the 2026-11-20 safety copy `/home/yahya/glassnet-safety-20261120/code/lens/scripts/chat_data.py`
and is checked by the audit's own first line of output - it loads the same cached corpus, 15,770,075 tokens,
86,373 conversations, vocab 6,256. The second survives on this machine only as bytecode
(`lens/scripts/__pycache__/chat_concepts_wide_all.cpython-311.pyc`), which the run above loaded as a sourceless
module, so the audit is reproducible **here** but not yet from a fresh clone. Regenerating that module as source
is outstanding debt; until it is done, this document is the only record of what the 42 concepts are, and the
per-concept rows in `lens/runs/NAME-AUDIT-denscon200_s1.json` are the check that a regenerated module must match.
