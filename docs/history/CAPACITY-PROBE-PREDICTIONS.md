# Capacity probe: is the readout the limit, or the recurrence? (predictions BEFORE the run, 2026-11-09)

Run 5 measured, on a state core that now reads its input: output distribution cosine 0.991 and KL 0.0102
nats across six completely different words (docs/history/SCAN-RUN5-RESULT.md). The input arrives, the
readout barely reacts.

One knob: D 128 -> 512 (params ~4.7M -> ~9.5M), same H, same chunk, same 200 steps, same radius 0.9,
same clipping, same held-out words.

- C1: input sensitivity rises - KL across the six prefix-free words above **0.05** nats (5x run 5's
  0.0102). Falsified if KL stays at or below 0.05, which would mean capacity is not the limit.
- C2: state identity is preserved - pairwise state cosine stays below 0.9.
- C3: loss falls at least as fast per step as the d128 arm over the same 200 steps.

If C1 fails, the next suspect is the tied readout sharing the embedding matrix with input tokens, not
the width, and the test for that is an untied output head.
