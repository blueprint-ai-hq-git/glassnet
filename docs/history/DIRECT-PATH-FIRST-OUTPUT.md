# First non-degenerate output: the direct path changes behaviour immediately (2026-11-09)

Not a trained result. This is a 12-step smoke test of the run 7 driver, to check the new code path runs at
all. Its only purpose was "does the driver work", and it answered something bigger.

## What it printed, verbatim (12 steps, batch 4, lr 0.03, radius 0.9, direct path active)
```
H: hello , how are you ?          A: truffles sarcastic west escaped shortage worlds societies vincent too keep guns
H: what is your name ?            A: cos constitutes overweight 135 graham kylie feeling acquired chives elegant tackle constructed spots
H: what is the capital of france ? A: barcelona vietnamese titanium ahead exceptions feast aspect chopped oceans typography demonstrating amazon gravity
H: tell me about the sea .        A: fabrics defeat fatigue wondering 1996 definitive specifies eruption adjusting julia granola hips pancake
```

## Why this matters
Every earlier generation in this line of work - runs 1 through 5 - collapsed to the SAME loop for every
prompt (`the , . the , . the , .`), whether greedy or sampled, because the output distribution was nearly
input-independent (KL 0.0102 nats). With the direct token-to-logits path, four different prompts produce
four different strings after twelve steps, with no repetition loop and no punctuation attractor.

That is the first direct evidence in the whole series that input reaches the OUTPUT, not just the state.

## What this does NOT establish
- No accuracy claim: twelve steps is not training. The words are semantically noise.
- One prompt answered "barcelona" for the capital of France, which is the right domain and the wrong
  country. Interesting, not evidence - a 4.7M model twelve steps in cannot know facts.
- The KL measurement on this configuration is still PENDING. I attempted it at 60 steps and the job hit
  the 300s cell limit while competing with run 6, so there is no number yet, and no number means no D1
  verdict. The qualitative observation above stands on its own.

## Next
Run 7 launches with D1-D4 as written, and the KL measurement is the first thing it reports.
