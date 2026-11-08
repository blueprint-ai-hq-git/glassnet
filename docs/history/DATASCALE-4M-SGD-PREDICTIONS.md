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

## Comparability, verified against the 16M SGD arm before the result lands (20:30)

The crossing claim is only worth anything if this arm differs from the other loop's 16M SGD arm in the corpus size alone. Read
from both logs' own header blocks:

    field                         theirs (16M SGD)            mine (4M SGD)
    METHOD                        standard (plain SGD)        standard (plain SGD)
    STEP RULE                     plain SGD, lr 0.4 -> 0.2    plain SGD, lr 0.4 -> 0.2
    model                         d=256, K=36, 3,811,534       d=256, K=36, 3,811,534
    vocab / window                12,002 / 32                 12,002 / 32
    cached corpus                 294,225,090 tokens          294,225,090 tokens
                                      740,666 conversations       740,666 conversations
    assistant-only ratio (by pos) 71.0%                       71.0%
    window cap                    16,000,000                  4,000,000
    windows/val                   16,000,000 / 87,035         4,000,000 / 87,035

Every field matches except the window cap and the two quantities derived from it (turn-boundary count 10,023 vs 4,650, and
tokens/param 134.33 vs 33.58). So a difference between the two arms is a data-scale difference, not a config difference - which
is exactly what the crossing needs to be a fair comparison. Sources: `lens/runs/DATASCALE-16M-NOGATE.txt:75-131` (their block)
and `lens/runs/DATASCALE-4M-SGD.txt` (mine, started 20:25:02).
