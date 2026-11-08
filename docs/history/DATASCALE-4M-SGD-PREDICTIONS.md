# 4M windows, plain SGD: bracketing where the ordering flips (predictions, before the run)

2026-11-08 20:3x IST, written before `lens/scripts/run_datascale_4m_sgd.sh` is launched.

## Why this arm

The ladder's central open question is no longer the step - it is which rule wins, and that answer flips somewhere between
two rungs that both have both rules measured:

    500k    our rule (opt-lr 1.0)  22.05%      plain SGD  19.81%     ours +2.24 pp
    16M     our rule (opt-lr 1.0)  24.58%      plain SGD  28.30%     SGD  +3.72 pp

(both from `docs/history/DATASCALE-16M-SGD-RESULT.md`, `lens/runs/DATASCALE-16M-NOGATE.txt:136`). Nothing in between has both.
Our rule's best at 4M is **26.00%** (three seeds, `docs/history/NOGATE-4M-OPT05-SEEDS-RESULT.md:9`) and at 1.0 it is **23.97%**
(three seeds). So 4M is where the two curves are closest: a plain-SGD arm at the same rung, same corpus, seed, epochs and
batch, either lands under both of ours (crossing later) or above the 1.0 arm (crossing earlier).

This is a **different optimiser**, not a step probe: `--method standard` = plain SGD, lr 0.4 decaying linearly to 0.2, gates
off. Its number will be filed separately and never merged into the relgrad table.

## Predictions

T1  **SGD at 4M lands STRICTLY BELOW our rule's best at 4M (26.00%)**. Predicted 22.5 - 25.5.
    FALSIFIER: at or above 26.00% means SGD has already overtaken us by 4M, the crossing is below 4M, and the "our rule wins
    at small data" sentence in every public doc needs its boundary moved down to somewhere between 200k and 4M.

T2  **It lands ABOVE its own 500k figure (19.81%)** - the ladder is still climbing at 4M for both rules. Predicted 22.5-25.5
    covers it.
    FALSIFIER: below 19.81% would mean SGD's curve is non-monotone in data, which nothing so far suggests.

T3  **ppl below 96.0** (our 4M figure at opt-lr 1.0 is 95.99; a well-behaved SGD arm should not be worse on calibration than
    the rule it is competing with).
    FALSIFIER: ppl above 96 with higher accuracy would be a genuine trade-off worth naming.

T4  0 agreement-step / 0 gate-step lines, METHOD = standard (plain SGD).

T5  concepts >= 36.

## Cost and limits

4M windows, 3 epochs, seed 0 - the same ~25-30 min shape as the other 4M arms. One seed: this arm locates a crossing to
within a rung, it does not price either rule's spread. Gates off, width d=256, unchanged.
