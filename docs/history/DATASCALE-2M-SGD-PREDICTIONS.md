# 2M windows, plain SGD: where inside 500k-4M does the crossing sit? (predictions, before the run)

2026-11-08 20:4x IST, written before `lens/scripts/run_datascale_2m_sgd.sh` is launched.

## Why

Today's two arms moved the crossing from "between 4M and 16M" to "somewhere between 500k and 4M":

    500k   our rule (opt-lr 1.0) 22.05%   plain SGD 19.81%    ours +2.24 pp
    4M     our rule (opt-lr 1.0) 23.97%   plain SGD 26.51%    SGD  +2.54 pp
    16M    our rule (opt-lr 1.0) 24.58%   plain SGD 28.30%    SGD  +3.72 pp

(500k/16M SGD: `docs/history/DATASCALE-16M-SGD-RESULT.md`; 4M SGD: `docs/history/DATASCALE-4M-SGD-RESULT.md`.) Our rule's 2M
figure at the same step is **23.12%** (`lens/runs/DATASCALE-2M-NOGATE.txt:69`), single seed. Nothing at 2M has been run under
plain SGD. That is the only rung that can split the bracket in half, and at SGD's measured speed it costs about **6 minutes**.

Hallway estimate to be tested: the sign flip between 500k (-2.24) and 4M (+2.54) is roughly linear in log data, which puts the
crossing near **1M** - so by 2M plain SGD should already be ahead.

## Predictions

U1  **SGD at 2M lands 22.5 - 25.0%** - above its own 500k figure (19.81) and below its 4M figure (26.51).

U2  **THE CROSSING IS BELOW 2M**: SGD at 2M lands **strictly above 23.12%** (our rule's 2M figure).
    FALSIFIER: at or below 23.12% means the crossing is between 2M and 4M - later than the linear-in-log-data estimate - and
    "our rule wins only at the smallest rung" would need narrowing to "only at 500k and below".

U3  ppl **above 96.0** (our rule's 2M ppl is not quoted here because I have not re-read it; the 4M SGD arm showed SGD pays ~24
    ppl for its accuracy, so a well below-our-rule ppl here would break that pattern).
    Jointly with U1 this says: SGD wins on accuracy, not calibration, at every rung.

U4  0 agreement-step / 0 gate-step lines, METHOD standard.

U5  concepts >= 36.

## Limits

* One seed. This arm locates where the sign flips to within a rung; it does not price either rule's spread.
* Our 2M reference (23.12) is single-seed at `--opt-lr 1.0`; our rule at 2M has never been run at 0.5, so the like-for-like
  comparison is rule-vs-rule at the *same* (1.0) setting, and the 0.5 numbers are a separate, better column.
* Gates off, width d=256.
