# OUR architecture, built for 2,000,000 tokens from the start

His instruction (2026-11-23): "when we are building our own architecture, edit our architecture to work with that 2 million - don't tell
me you are adjusting a normal model." Correct. This is not a transformer with a patch on it. The long context is a property of the design.

## What a normal model does, and why it fails at 2M
  * a learned position table with exactly T rows -> position 300,000 has no row. Hard ceiling, cannot be trained past.
  * a KV cache that keeps every token forever -> 6,144 bytes/token means 2M tokens is 12 GB, and attention over 2M positions is
    2 x 10^12 comparisons per layer. That is why normal models cap their context.

## OUR design: three memory tiers, only one of them grows
  1. EXACT WINDOW (grows, but bounded by design, not by a limit)
       the last W tokens, W = 512, kept verbatim with keys and values.
       cost: W x 2 x d x 2 bytes (fp16) = 512 x 2 x 384 x 2 = 786 KB. FIXED.
  2. GLOBAL CONCEPT MEMORY (fixed, never grows with input length)
       K slots, each a real token's embedding (lens/winmem.py - the readable bank: slot j holds exactly one real token, replaced wholly,
       never blended, so it stays readable). K = 8,192 slots.
       cost: 8192 x 384 x 2 bytes = 6.3 MB. FIXED, FOREVER, whatever the input length.
  3. RUNNING SUMMARY (fixed)
       a decayed running state that carries what is not in the slots. cost: d numbers. FIXED.

## Therefore the memory cost of 2,000,000 tokens in OUR architecture
       exact window   786 KB
       concept memory 6.3 MB
       summary        ~1.5 KB
       ---------------
       TOTAL          about 7.1 MB, and it does not grow with input length.

  Compare a normal model at the same length: 12 GB of cache plus quadratic attention.
  This is the number that was meant a month ago when he was told a million tokens fit in 100 MB. It is true for the SLOT memory - a
  compressed, readable summary - and it was never true for verbatim keys and values. Both statements are now written down so this cannot
  be confused again.

## What "2M tokens" honestly means here
  * It DOES mean: the model reads 2,000,000 tokens of input in one stream, in constant memory, and can answer about it.
  * It does NOT mean: perfect verbatim recall of any word at position 1,500,000. Old material survives as slot content and summary.
    Those are different promises and the difference is stated, not blurred.

## The four build steps, in order
  1. REMOVE THE POSITION TABLE. No learned positions anywhere. Positions enter as a relative rotation applied inside attention, so
     position 2,000,000 is computed by the same code as position 3, and nothing has to be trained per position.
  2. THE THREE MEMORY TIERS above, wired into the forward pass: local exact attention, read/write to the concept slots, carry the summary.
  3. SAVE IN SHIP FORMAT so lens/stream.py can load a trained model and MEASURE peak RAM for a 2M stream, instead of quoting arithmetic.
  4. TRAIN with the memory on, from the start. A memory that is bolted on after training is dead weight; it has to learn to write to it.

## Bars, before any run
  P1 a 2,000,000-token stream completes with measured peak RSS below 200 MB.
  P2 answer quality on held-out text near the start of the stream is not destroyed by 1.9M tokens arriving after it (measured by probing
     a fact planted early and asking for it at the end).
FALSIFIER: if the concept-slot memory cannot retrieve an early planted fact above chance at 2M, then the memory does not work and the
  honest claim is "unlimited input, no long-range recall".
