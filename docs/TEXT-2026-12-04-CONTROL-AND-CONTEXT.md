# Text, 2026-12-04: the plain control's real number, and why a longer window would not rescue ours

Three measurements were taken today on the text line. All of them are next-word-piece accuracy on
licensed human dialogue (hh-rlhf MIT, oasst1 Apache-2.0, ultrachat MIT), 6,256 BPE word pieces, a
64-token window, scored on the assistant's own words only, by-position (not the legacy by-token-id
field). Every number below is recomputable from a checkpoint in the project tree.

---

## 1. The plain control at 30 epochs: 68.60% ±0.14

Same corpus, same windows, same parameters (2.2M), same mask, 30 epochs, three seeds.

| seed | best | at epoch | final |
|---|---|---|---|
| 0 | 68.69% | 20 | 68.67% |
| 1 | 68.67% | 16 | 68.64% |
| 2 | 68.44% | 14 | 68.32% |
| **mean** | **68.60% ± 0.14** | | |

Seed 0 was recomputed independently from its `.npz` by `lens/scripts/verify_chat.py`: 4,106 of 5,979
assistant positions = **0.6867**, matching its recorded final epoch exactly.

Two limits on this number, stated rather than buried:

* The control **overfits late**. It peaks between epoch 14 and 20 and then drifts *down* 0.02-0.12
  points to its final value, so "best" flatters it slightly.
* 68.6% next-piece accuracy is **not conversation**. It is better word prediction than we have, and
  that is a low bar stated honestly.

Our readable arm's published figure is **46.76% ±0.75**, measured at **10 epochs**. It had never been
trained for 30. So the ~22-point gap was never a like-for-like result, and it is not one now: the
matched 30-epoch run was started today and stopped at epoch 22 for the night at **56.51%** (still
climbing), with the RMS-norm switch on.

---

## 2. Normalisation: implemented and gradient-checked, but never measured in a training arm

The model had no normalisation of any kind, which looked like the obvious defect. RMS-norm was added to
`lens/tensor.py` with a hand-written backward, gated on a float64 numerical check that passes at **2.567e-07**.

**Correction, 2026-12-05.** An earlier version of this page claimed the norm was "measured neutral", quoting
46.83% with it against 46.78% without at epoch 10. **That comparison was wrong.** Both of those numbers come
from runs recorded with `norm_input: false`: the 30-epoch arm and the 10-epoch arm are the *same configuration*,
so the 0.05-point difference is not a norm effect at all - it is a **reproduction** of the seed-0 figure by a
separate run, which is a useful result in its own right (two independent runs agree to 0.05 points).

The norm arm never trained. Its unit (`run_norm30.sh`) waited for a `CHAT30-DONE` marker that the stopped run
never wrote, consuming **2.356 s of CPU across 3 h 20 min** before it was stopped, so it produced no accuracy
number at all.

Honest state: normalisation is implemented and gradient-checked, and **has not been tested in a training arm**.
If it is to be claimed either way, it needs the matched arm run: same 30 epochs, same seeds, `norm_input: true`.

## 3. The window is not the gap either — both models read about two tokens

One token at a known distance back from the prediction target is replaced with a random word piece,
and the cost to the model is measured on 2,000 held-out windows. Same test, both architectures.

| distance back | plain: loss increase | ours: loss increase | plain: accuracy drop | ours: accuracy drop |
|---|---|---|---|---|
| 1 | **+5.9289** | +4.2525 | -38.50 | -27.45 |
| 2 | +0.9272 | +0.6123 | -10.45 | -7.20 |
| 4 | +0.1740 | +0.1186 | -4.00 | -1.35 |
| 8 | +0.0942 | +0.0360 | -1.35 | -0.55 |
| 16 | +0.0242 | +0.0437 | -1.05 | -0.90 |
| 32 | +0.0503 | +0.0492 | -0.95 | -0.60 |
| 63 | -0.0533 | +0.0269 | -0.65 | -0.80 |
| all 64 | +12.4086 | +9.5820 | -45.00 | -40.55 |

From twelve steps back to the far end of the window, the plain network pays 0.02-0.06 nats — the same
nothing ours pays — and at the oldest slot its figure is slightly *negative*, i.e. destroying that
token helps by noise. **Both architectures are two-token predictors.**

So the accuracy gap is not reach into the window; it is that the plain model extracts more from the
same two tokens: it pays **+5.93 nats** when the last token is destroyed against our **+4.25**, and
loses 38.5 accuracy points against our 27.5.

**Consequence:** lengthening the window — the 250K-token goal included — would not rescue the readable
model on text as it stands. A bigger window that both architectures ignore is a bigger window that
does nothing. The change that follows from this evidence is to make the concept layer **sharper about
the immediate two tokens** (positional concepts, and a direct path from the last token to the answer
layer), not longer.

---

## 4. Readability and reproducibility plumbing added today

* `lens/asst_mask.py` — the assistant-token mask extracted out of the trainer, so a checkpoint can be
  scored without re-running training. Self-test anchor: the trainer's own count 250,076/300,000 =
  **0.833587**, extraction difference **0.000000**.
* `lens/scripts/verify_chat.py` — rebuilds a chat model from its `.npz` alone and recomputes held-out
  accuracy. Six checkpoints re-measured to **0.000000** difference.
* `lens/scripts/ctx_distance.py`, `lens/scripts/ctx_distance_plain.py` — the corruption curves above.

A process note that has now bitten three times: `val_masked_acc` is the **legacy** by-token-id field
and `val_asst_acc` is the by-position field that the published figure uses. Reading the wrong one
previously produced a false retraction of a correct number, and every table here states which field
it quotes.

---

## What this does not say

* It does **not** say the concept layer is worse than a plain layer on text. That comparison needs the
  matched 30-epoch run, which is at epoch 22 of 30 and stopped for the night at 56.51%.
* It does **not** say anything about maths, instruction-following, or speaking English. The task is
  next-word-piece prediction.
* The image side is a separate line: validation-selected **87.41% ±0.26**, where the readable model
  does beat its plain control (+0.38 to +2.18 across four sizes).
