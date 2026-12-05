# The state core was input-blind, and here is the proof (2026-11-09)

Every generation in runs 1-4 was identical for every prompt. That was not a decoding quirk. Measured on
`lens/runs/chat/scan4_ep1500.npz`:

```
prompt token counts: [8, 9, 7, 6]      unknown rate: [0.0, 0.0, 0.0, 0.0]
state norms: [15.96, 15.96, 15.959, 15.955]
pairwise cosine between the states of four DIFFERENT prompts:
   +1.0000 +1.0000 +1.0000 +1.0000
   +1.0000 +1.0000 +1.0000 +1.0000
   +1.0000 +1.0000 +1.0000 +1.0000
   +1.0000 +1.0000 +1.0000 +1.0000
state after 10 free-running steps (no input at all): cosine +1.0000 with every prompt state
```

The state is the same vector regardless of what was fed in, so the model cannot know its input. The
diagnosis is in the same numbers:

- **spectral radius of Wh = 3.406.** Above 1, so the recurrent loop amplifies on every step until the
  nonlinearity saturates.
- **tanh slope (1 - h^2) = 0.00516.** Essentially zero, i.e. the state sits in saturation.
- **state norm 15.96** against a tanh that bounds each unit at 1: the units are pinned at the rails.
- Tokenisation is fine (0.0 unknown rate), so the prompts are not the problem.

Classic exploding-activation failure. My gradient clipping (added in run 3) fixed the backward pass but
did nothing for the forward dynamics: the initialisation had radius ~1.0 by construction, and training
grew Wh to 3.4 because nothing constrained it.

## Why this matters beyond this arm
This explains all four failed runs with one cause, and it invalidates any conclusion drawn from their
generations: "the model cannot speak" was really "the model never saw its input". The held-out accuracy
numbers were real, but they were produced by a model reading a constant state.

## The fix, with its prediction written first
Constrain the recurrent matrix: renormalise Wh to a target spectral radius (1.0) after every update, or
add weight decay on Wh alone. One knob, everything else identical to run 4.
- P1: state norms fall to O(1) and the tanh slope rises above 0.1.
- P2: pairwise cosine between the states of different prompts drops below 0.9. This is the falsifier
  that matters: if the states stay identical, the constraint is not the answer.
- P3: generated text stops being identical across prompts.
No accuracy claim until P2 holds.
