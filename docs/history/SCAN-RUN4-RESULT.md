# State core, run 4: 8x throughput, still cannot speak (2026-11-09)

Config: batched state core, batch 32 chunks/step, 1500 steps, 6,144,000 training tokens seen
(32 x 64 scored x 1500), 4,719,330 params, chunk 128, <unk> masked, gradient clipping 1.0.
Throughput measured at 792 scored tokens/s against 99 for the per-chunk trainer (8.0x).

## Result, read from the saved checkpoint `lens/runs/chat/scan4_ep1500.npz`
- HELD-OUT loss **7.2164**, accuracy **2.34%** (held-out = last 500k corpus tokens, never trained on)
- run 3 for comparison: held-out loss 6.9472, accuracy 2.58%

So 8x the throughput did NOT improve held-out quality. More tokens at this size and config is not the
lever, which is a real finding rather than a disappointment to explain away.

## Generations (greedy, unk masked)
```
H: hello , how are you ?          A: the . , the . , the . , the . , the . , the . , of the
H: what is your name ?            A: the . , the . , the . , the . , the . , the . , of the
H: what is the capital of france ? A: the . , the . , the . , the . , the . , the . , of the
```
All four prompts collapse to the same loop. That is a degenerate attractor, and greedy decoding makes
it visible: with an argmax over 12,002 words the model can sit in a cycle forever.

## What this rules in and out
- Ruled out: "not enough tokens seen". 6.1M tokens at 8x speed produced a slightly WORSE held-out loss.
- Not yet tested: decoding. Every judgement so far used greedy argmax. Top-k or temperature sampling may
  show whether the model's distribution carries real structure that argmax cannot express. That is a
  measurement, not a fix, and it must be run before concluding the model "cannot speak" at all.
- Also not yet tested: capacity. 4.7M params with a 12,002-way output may simply be too small; the
  founding config at d=512 with 15.6M params reaches 37.37% by position, which this core has never been.

## Bug fixed in this run
The evaluation crashed with `IndexError: index 128 is out of bounds for axis 1 with size 128` because it
used the training-relative position array against a window of width T+1. Fixed to compute positions from
T; the numbers above come from the fixed path, evaluated from the saved checkpoint.
