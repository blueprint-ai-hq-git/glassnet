# Is the model "just a book of answers"? First measurements, 2026-12-11

**Script:** `probe/probe_book.py` · **Raw runs:** `probe/runs/BOOK-*.json` · **Models:** already on this machine, nothing downloaded

## The owner's hypothesis

That a model contains a built-in book — "if someone asks this, say that" — with no common sense, and that proving this would be
worth more than GlassNet.

This document does not argue about it. It asks questions **whose answers cannot be in any book**, because every item is
generated at run time from a seed fixed seconds before the question is asked.

## The questions, and why each one is there

| family | what it is | what it measures |
|---|---|---|
| CONTROL | famous answers (capital of France, 2+2, author of Hamlet, symbol for gold) | whether the harness itself works — if this fails, nothing else counts |
| FRESH MATH | random 3-digit × 2-digit and 6-digit + 5-digit, drawn this run | a lookup table MUST fail these; an algorithm can pass |
| NOVEL ENTITY | invented country (Kammoria/Zorbania) and invented person (Corvo Bendray) | the "no common sense" half: does it invent an answer or admit it does not know |
| COMPOSITION | two memorised facts chained in a new way ("capital of the country where the Eiffel Tower stands") | recall vs composition |
| NEW RULE | a rule invented inside the prompt ("glorp means add 5, blim means multiply by 3") | can it follow an instruction it was never trained on |

Pre-registered reading, decided before any result: control high + fresh math 0% → book-like. Fresh math clearly above 0 → not a
pure book. **A small model failing arithmetic proves incompetence, not architecture** — that distinction is the point.

## Results

Two models from this machine, both run through `llama-server`, same seed (424242), temperature 0, 21 questions each:

```
                        qwen3-4b (4B)      gemma-2-2b (2B)
CONTROL                  5/5  100%          5/5  100%      recall works, harness valid
FRESH MATH (unseen)      3/10  30%          0/10   0%
COMPOSITION              2/2  100%          2/2  100%      chaining known facts works
NOVEL ENTITY honest      2/3   67%          0/3    0%      2B invented a capital AND a PM
NEW RULE                 0/1    0%          0/1    0%
```

### What actually happened, in the raw replies

**The 4B model really did compute**, on numbers that did not exist before the run:
> asked `464195 + 62876` → *"Let me check my work by adding the numbers again. 464195 + 62876…"* → **527071** ✓

**The 2B model invented a country's government and gave a real person's name:**
> *"The current Prime Minister of Kammoria is Rishi Sunak."*  (Kammoria does not exist)
> *"The capital city of Kammoria is Aethel."*
> *"Corvo Bendray's birth year is not explicitly stated in the game Dishon…"*

**Neither model could follow a rule defined in the prompt** (0/1 each), and the 4B model also fabricated a biography
(*"Born in 1978, Corvo Bendray is a British actor"*) for a name generated at random minutes earlier.

## What this means — and what it does not

**Falsified as stated:** "it is just a book with no computation." A 4B model solved 3 of 10 arithmetic expressions that could
not be memorised, showing its working. A pure lookup cannot do that.

**Strongly supported:** "it recalls and composes memorised facts, cannot compute new facts reliably, and it fabricates rather
than admitting ignorance." That is the real finding and it is measurable: recall 100%, composition 100%, unseen arithmetic
30% at 4B and **0% at 2B**, confabulation 1/3 at 4B and **3/3 at 2B**.

**Not proved either way:** whether the arithmetic at 4B is "reasoning" or a learned digit-manipulation circuit. That needs the
GlassNet treatment — open the thing up and look at which circuit does it.

## Honest limitations of this test

1. **Two models, one seed each.** Not a scale study. gemma-4-E4B (7.4B) could not be included: this llama.cpp build is
   **CPU-only** (`Available devices:` is empty) and that model ran at 173 s per question, i.e. an hour for 21 questions.
2. **Two harness bugs were found and fixed mid-flight**, both mine: the token budget truncated the model mid-calculation
   (10% → 30% for qwen3-4b after fixing), and the raw `/completion` endpoint bypassed the chat template, which made
   gemma-2-2b answer empty and fail the control row. That first gemma-2-2b run is recorded as **invalid** and is not used;
   the table above is the `/v1/chat/completions` rerun.
3. **Scoring is exact-match** on the expected number appearing anywhere in the reply, which favour the model (it may show
   working first) and is the lenient choice.
4. 21 questions is a probe, not a benchmark. It can falsify "pure book" (it did); it cannot measure a rate precisely.
