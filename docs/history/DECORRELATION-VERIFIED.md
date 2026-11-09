# State decorrelation penalty: gradient verified before use (2026-11-09)

Run 6 measured state cosine 0.9716 at step 3750 against a 0.9 input-blindness bar, so the spectral
constraint alone does not hold over longer training. The named alternative was an explicit decorrelation
penalty. It is now implemented in `lens/scan_direct_batched.py` and verified.

## What it is
On the FINAL scored state of each chunk in the batch, with u_i = h_i / ||h_i||:
```
L_dec = lambda * (2 / (B(B-1))) * sum_{i<j} u_i . u_j          (mean pairwise cosine)
dL/du_i = lambda * (2 / (B(B-1))) * sum_{j != i} u_j
dL/dh_i = (dL/du_i - (u_i . dL/du_i) u_i) / ||h_i||
```
written by hand and injected into the backward pass at that position only.

## Gate
```
dec_lambda 0.0 seed  5: worst 1.684e-10 -> PASS
dec_lambda 0.0 seed 23: worst 2.648e-10 -> PASS
dec_lambda 0.5 seed  5: worst 1.018e-08 -> PASS
dec_lambda 0.5 seed 23: worst 1.009e-09 -> PASS
```
With the penalty off, the numbers match the pre-existing check exactly, so adding the term disturbed
nothing. With it on, finite differences agree to 1e-8, inside the 1e-6 bar.

## Two bugs I hit on the way, both mine
The first draft of `du` had two leftover expressions with mismatched shapes (a transposed ones-matrix),
which crashed on a broadcast error rather than silently - the check ran immediately after the edit, which
is why it surfaced at once. The cleaned version keeps only `du = G * (sum_j u_j - u_i)`.

## Next
Run 8 uses this together with the direct path. E1 asks state cosine below 0.5, E2 asks KL above 0.05.
