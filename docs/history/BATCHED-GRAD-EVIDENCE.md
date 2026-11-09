# The batched embedding gradient is genuinely wrong, not noise (2026-11-09)

Follow-up to BATCHED-GRAD-DIAGNOSIS.md. Three tests, each ruling out an innocent explanation.

## 1. Is it finite-difference noise? NO
Perturbing emb[1,0] and halving eps five times:
```
analytic emb[1,0] = +0.00581498
eps 1e-04 numeric -0.00119500   abs diff 7.01e-03
eps 1e-05 numeric -0.00119500   abs diff 7.01e-03
eps 1e-06 numeric -0.00119500   abs diff 7.01e-03
eps 1e-07 numeric -0.00119500   abs diff 7.01e-03
eps 1e-08 numeric -0.00119501   abs diff 7.01e-03
```
The numeric gradient is stable to six digits across five orders of magnitude of eps while the analytic
value is a different number, with a different sign. That is an error in the analytic gradient.

## 2. Is it a relu kink? NO
`relu inputs near zero (|pre|<1e-3): 0 of 30` - no unit sits near the kink, so a subgradient artifact
cannot explain a 7e-3 discrepancy.

## 3. Which route is wrong?
With the direct path's matrix zeroed, the mismatch moves to `Wd` (0.0051) and `emb` agrees - which is the
kink artifact you would expect there (relu(0) has no gradient), so that case is a red herring. With the
direct path active, only `emb` disagrees while Wx, Wd, Wh, Wa and ba agree to about 1e-10.

## Conclusion and what stays true
The batched implementation of the direct path remains UNUSABLE - it is not trained on, and no number comes
from it. The single-chunk direct-path core is unaffected: it passes its own finite-difference check at
2.238e-10, and that is the version available for a run, at roughly 99 scored tokens/s instead of 792.

Next: rewrite the batched embedding gradient as TWO explicitly separate accumulations (readout term and
input-scatter term) summed at the end, then re-run `tools/diag_batched_grad.py`. If they still disagree,
the run goes ahead on the single-chunk path rather than waiting on this optimisation.
