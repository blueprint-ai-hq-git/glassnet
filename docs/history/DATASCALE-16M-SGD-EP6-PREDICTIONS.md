# 16M plain SGD, six epochs: is the head rung step-limited? (predictions, before the run)

2026-11-08 21:2x IST, written before `lens/scripts/run_datascale_16m_sgd_ep6.sh` is launched.

## Why

The ladder's best arm is 16M plain SGD at **28.30%**, three epochs (`lens/runs/DATASCALE-16M-NOGATE.txt:136`). Every arm in
this capped-window ladder has used three epochs, while the **headline d512 configuration uses six** - so "steps" is the one axis
never tested at the head rung with the winning rule.

What is known about the axis at a smaller rung: at 4M, doubling epochs under our rule bought **+0.18 pp** (23.74 -> 23.92,
`docs/history/NOGATE-4M-EP6-RESULT.md`) while ppl fell. So the prior is "small gain, better calibration", not "big gain".

## Predictions

E1  **SIX EPOCHS BEAT THREE at this rung**: VAL strictly above 28.30%.
    FALSIFIER: at or below 28.30% means the head rung is data-limited, not step-limited, and the honest next move is more
    distinct data (the corpus allows ~18.4M windows, so one 15% widening) rather than more passes over the same 16M.

E2  **THE GAIN IS SMALL**: lands **28.2 - 29.6%** (i.e. -0.1 to +1.3 pp). Larger than the 4M rung's +0.18 is plausible at
    higher data, but a jump of 2 pp would mean the 3-epoch arms have all been undertrained and every "data scaling" reading in
    this ladder inherits that bias.

E3  **ppl improves below 80.15** - the one thing doubling steps has done reliably at every rung measured so far.

E4  0 agreement-step / 0 gate-step lines (read from the log's MECHANICAL summary, not substring counting), METHOD standard,
    **lr 0.4 -> 0.2** (the default that produced 28.30; not the 0.2 arm that just bought nothing).

E5  concepts >= 36.

## Cost and limits

16M windows x 6 epochs, ~70-80 min at SGD's measured speed (36 min for 3 epochs at lr 0.2). One seed. Gates off, d=256. If E1
fails, that is a real finding about this ladder rather than a disappointment: it would say the remaining headroom is data, and
the corpus holds only one 15% widening.

## INTERIM 09:30 (three of six epochs) - and a confound this arm contains, recorded before the result

    6-epoch arm   ep1 27.27 (96.20)   ep2 27.81 (83.79)   ep3 28.17 (78.83)
    3-epoch twin  ep1 27.27 (96.20)   ep2 27.90 (84.62)   ep3 28.30 (80.15)  <- its final

Epoch 1 is identical to the twin, as it must be (same seed, same data order). From epoch 2 they diverge, and **the cause is the
schedule, not the model**: `--lr-decay 0.5` decays linearly *over the run*, so at epoch 3 the six-epoch arm is still at about
0.30 while the three-epoch arm has already reached 0.20. My two arms are therefore not "the same run stopped and continued";
they are **six epochs at a stretched decay versus three epochs at a compressed one**.

That matters for reading E1: if six epochs wins, the gain is "more passes at a gentler decay", not "more passes" alone. There is
no arm here that isolates the two - a constant-lr six-epoch run, or a six-epoch run that decays to 0.2 by epoch 3 and holds,
would be needed. I am not adding one now: the question this arm answers is whether *more training under the headline-like
schedule* helps at this rung, which is the practical question, but the write-up must say which question it answered.

The accuracy pattern so far is flat-ish (28.17 vs 28.30 at the shared epoch, -0.13) while ppl is already better (78.83 vs
80.15), which is the "calibration improves before accuracy does" shape seen at 4M. E1 remains genuinely open.
