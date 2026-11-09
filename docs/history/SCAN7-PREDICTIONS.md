# Run 7: direct path + verified batched gradients. Predictions BEFORE the run

Setup: batched state core WITH the direct token-to-logits path (`lens/scan_direct_batched.py`, gradients
verified on four seeds at ~2e-10), batch 32, 1500 steps, radius 0.9, d128/H256, 4.7M+0.16M params,
held-out = last 500k corpus tokens.

Bar carried over from run 5 and the four eliminated causes: does the direct path make the output depend
on the input?
- D1: KL across the six prefix-free words above **0.05 nats** (run 5 was 0.0102). This is the test the
  whole line of work has been aiming at.
- D2: held-out accuracy above run 5's **5.34%**.
- D3: state cosine stays below 0.9.
- D4: no degenerate repetition loop - at least 3 of the last 5 generated tokens are distinct.
If D1 fails with a verified direct path AND 4x training (run 6), then neither structure nor length is the
limit and the next suspect is the readout target's tokenisation.
