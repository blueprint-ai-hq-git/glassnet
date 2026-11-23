# English model that can also do maths - the plan, before any training

His plan, 2026-11-23: get the maths number, then move to English. And the talking model must also be able to do maths.

## The single design decision
One model, not two. The maths results already showed what makes arithmetic work: **write the working out, token by token** - 100% on
4-digit addition and subtraction with borrow, and the measured acquisition trace showed the whole procedure switching on at once.
English is the same trick with a bigger alphabet: the model writes what it is doing, and that writing is the reason.

So the English model gets maths by the same mechanism, not by a separate calculator:
  * text modes: answer, and answer-with-its-reason-written
  * maths modes: the written column trace, exactly as it works today
  * one vocabulary, one set of weights, one file, and the app already draws its controls from the model's own declaration

## What this needs that we do not have yet
1. A vocabulary that holds both words and digits. Today's maths model has 41 tokens and no words.
2. A licensed English corpus. Only sources whose licence is MIT / Apache 2.0 / CC0 / CC BY 4.0 are allowed, recorded in DATA_LICENSES.md
   before a single step of training.
3. A way to score TALKING, not just accuracy: the model must produce whole sentences, so the measure is bits-per-character and
   held-out text, not exact match.
4. The maths suite kept as a regression test, so growth in English does not silently destroy arithmetic.

## Bars, set before training
  P1 English: on held-out text the model beats the constant baseline by at least 2 points (the no-learning guard used earlier today).
  P2 Maths is not lost: after English training the same file still scores within 5 points of the maths numbers measured today
     (mean 76.1% across + - x /).
  P3 The reason it writes for a text answer matches the tokens it actually used, on at least 90% of held-out items.
FALSIFIER: if English training drops maths below 60% mean, the two abilities are competing for the same weights at this size and the
  honest conclusion is that this model is too small to hold both - which is a real finding, not a failure to hide.

## Order of work
1. Licence-check the corpus. Write it in DATA_LICENSES.md. No corpus, no training.
2. Build the shared vocabulary (words + digits).
3. Train text-only first, measure bits-per-character against the constant baseline.
4. Convert the maths modes into the same vocabulary and retrain jointly.
5. Score both suites from the same file, in the same run, and report both numbers together - never one without the other.
