# Can a readable model's REASONING be transparent? First answer: the steps can be, the competence can't be bought without losing them

**Date:** 2026-12-11 · **Script:** `probe/reasoning_transparency.py` · **Logs:** `probe/runs/REASONING-V2-LOG.txt`,
`REASONING-V3-LOG.txt` · **Results:** `probe/runs/REASONING-TRANSPARENCY.json`

## Why this experiment exists

Every GlassNet result until today had **one decision hop**: concept -> answer. One hop is not reasoning, and transparency
that only covers one hop cannot see a chain of thought. The book probe also showed that reasoning exists in models (a 4B model
solved 3 of 10 never-seen arithmetic expressions), so the question "is the reasoning readable?" is worth asking directly.

## The task

Add two 4-digit numbers **digit by digit**. Each step has an exactly known correct answer:
`total_i = a_i + b_i + carry_in_i`, `digit_i = total_i mod 10`, `carry_out_i = total_i >= 10`. Numbers are generated in-process
from a seed, so nothing is downloadable, memorisable or hand-labelled. The named neurons are the four distinct events
`produces_carry_step0..3` - what a human writes between the lines.

## Three versions, and what each one proved

| version | wiring | per-digit acc | step names established | verdict |
|---|---|---|---|---|
| v1 | answer reads concept outputs only; 7 concepts incl. duplicates | 10% (= chance) | 0/7 | **broken by construction**: 7 carry flags cannot encode which digits were added, and `carry_in_step1` duplicated `needs_carry_step0` so every audit margin was 0.000 |
| v2 | answer reads [4 carry flags + raw digits], hidden 64, lr 20, 150 epochs | 25-28% | **4/4** (own AUROC 0.932-0.987, margins +0.385..+0.418) | **steps transparent, arithmetic weak** |
| v3 | v2 + answer also reads the 64 hidden features | 27% -> 12% (degrades) | **0/4** (AUROC ~0.5) | **refuted**: giving the answer unnamed features destroys step transparency and does not even improve competence |

## The finding, stated plainly

**The reasoning steps of this model ARE transparent.** In v2 every named step neuron means exactly its arithmetic condition:
AUROC 0.93-0.99 against its own step, with a margin of about +0.40 over any other step. The state of the calculation at each
step is readable, per step, on numbers the model never saw.

**And the model still cannot add.** ~25-28% per digit and about 0.5% exact 4-digit sums. So we now have the uncomfortable but
honest picture: a readable chain of correct intermediate states that does not reliably add up to a correct answer.

**The obvious fix, competence via unnamed features, is refuted by measurement.** v3 let the answer layer read the hidden
features as well. Step faithfulness collapsed to 0/4 (concepts abandoned by the loss, AUROC back to chance) and accuracy got
*worse* over training. Transparency and competence are in direct tension here, not independent knobs.

## Own bugs found and fixed on the way (all caught by checks, not by luck)

1. The softmax backward was missing its `1/STEPS` factor, making every gradient 4x too large. Caught by the numeric gradient
   check that runs before training; now agrees to **1.27e-08** of the gradient scale.
2. v1 was unsolvable by construction (above) - found by printing the loss before training and seeing it converge to exactly
   log(10).
3. The learning rate was ~50x too small for a batch-mean loss (gradient ~1.7e-3). Found with a stripped one-layer diagnostic
   (`probe/diag_ce.py`) instead of guessing.
4. The concept set contained duplicate events (above).

## Next, in order of expected value

1. **Richer named steps.** The answer layer can only be faithful and competent if the named quantities are sufficient to
   compute the answer. Add named sum states (`sum_is_odd_step_i`, `sum_over_five_step_i`, the digit-sum itself as a small
   named code) so the answer can be computed from named quantities alone. This is the transparency-first fix.
2. **Curriculum or more epochs at a stable rate** with the v2 wiring: v2 was still improving on per-digit accuracy when the
   budget ran out, and the run at lr 20 was not stable (ce wandered 1.88-2.09).
3. Only after that, revisit capacity.
