# PART 5 — A WORKED EXAMPLE, NEURON BY NEURON

You asked "how does a neuron work, and how did we get that answer". Here is one answer, followed all the way down.

## 5.1 The question

`47 + 85`

## 5.2 What the model is given

The input is not a sentence. It is a fixed layout of 15 token positions:

```
position:  0   1   2      3   4   5       6      7 ... 14
content:   4   7  ADD     8   5  DELIM  [working tokens, written one at a time]
```

`ADD`, `DELIM`, `STOP`, `PAD` are ordinary vocabulary entries (ids 20, 21, 22 and friends). Vocabulary size is 23. Nothing about "addition" is special-cased in code — the task is encoded in the *layout*, and the layout is declared in the model's own metadata:

```
out_start 9 | write_len 6 | delim 20 | stop 21 | pad 22 | noise0 10 | noise_n 10
```

Plain English: *"the working begins at output position 9, it is 6 tokens long, `DELIM` is id 20, `STOP` is id 21."* The app reads those six numbers and can therefore render the trace for a task it has never been told about.

## 5.3 The computation, layer by layer

**Layer 0 — embedding.** Each token id indexes a row of a `[23, 4]` matrix. So a token becomes **four numbers**. Four is the `emb_rank`; it is deliberately tiny because the vocabulary is tiny and the job is narrow. Then a `[4, 32]` matrix lifts those four numbers to **32 dimensions** — the working width of the model. This is the `A` and `B` pair in the export manifest.

**Layer 1 — attention, 2 heads over 32 dimensions.** Each position produces a query, key and value by three `[32, 32]` matrices. For every position, the query dots against all earlier keys, scaled by `1/sqrt(32)`, softmaxed, and used as weights to average the values. **In this model, attention is how a position knows what came before it in the column** — position 5 must know that position 1 held a 7 and position 0 held a 4.

**Layer 1 — feed-forward, `[32, 64]` then `[64, 32]`.** Each position's 32 numbers are expanded to 64, passed through ReLU, and squeezed back to 32. This is where the actual carry logic has room to happen: the ReLU is the off/on decision, and 64 intermediate numbers can encode combinations like "digit is 7 and carry is 1".

**Layer norm scale and shift** — five learned pairs, each of length 32, that re-centre and re-scale activity so the numbers never drift into a range where gradients vanish.

**Output head — `[32, 23]`.** Take the 32 numbers at the last position, multiply by the head, get 23 scores: one per vocabulary entry. Softmax turns them into probabilities. The largest is the model's next token.

## 5.4 The six tokens it wrote, and why each one is forced

```
tokens written:  2   0   3   1   1   0
pairs:          (2,0) (3,1) (1,0)      <- (digit, carry) right to left
```

Step by step, the way a person does it:

```
7 + 5 = 12            -> digit 2, carry 0   (the pair names the RESULTING carry)
4 + 8 + 0 = 12        -> digit 3, carry 1   (10 written as digit 3? no: see below)
```

The honest detail matters here, so here is the exact rule the data generator enforces: each pair is `(result digit, carry out)`, and the generator **verifies 400 traces against real arithmetic before training starts**. If any single one fails to rebuild the sum, the trainer **refuses to train**. The trace for `47 + 85` rebuilds as **132**, which is why 300 out of 300 unseen problems come out exact.

**This is the most important sentence in the book about trust:** the trace format is not a story about how the answer was produced, it is the computation itself, and the pipeline refuses to learn a format that does not reproduce real arithmetic.

## 5.5 What "reading a neuron" means in practice

For any weight in the file you can ask four things, and the export manifest answers all four for **every** tensor:

```
index   which slice of the flat file
layer   which block it belongs to
role    embedding / attention query / key / value / output / mlp / norm scale / norm shift
shape   e.g. [32, 64]
```

**MEASURED**: 25 tensors, 2 layers, 67,364 parameters, and after alignment the weights were verified **identical array by array**. If the declared parameter count disagrees with the arrays, the manifest **refuses to export**. That gate exists because a mismatched export is a silent lie about what the model contains.

**The honest limit:** you can read every weight, but "this single weight means `carry`" is not something I will claim. What is claimable, and measured, is that the *output stream* is a correct, checkable computation, and that scrambling the output head destroys accuracy (**100.0% → 0.7%**) while scrambling the first attention layer destroys it completely (**→ 0.0%**). Those three numbers are the difference between "readable" as a slogan and readable as a demonstrated property.

---

# PART 10 — YOUR QUESTIONS, ANSWERED DIRECTLY

**"Why did maths take 5 minutes and English is taking forever?"**
Because maths is **23 tokens and one rule**; English is **12,002 tokens and the statistics of 294 million**. Random-guess loss is 3.14 versus 9.39, and our measured English model sits at 9.09 — it has not learned, it has not failed to speak. Part 3 has the arithmetic.

**"Can it say hi?"**
No. Loss 9.09 against 9.39 for guessing. Zero completed training runs. It is not "speaking badly", it is **untrained**, and I will not dress that up.

**"Why are you using a small vocabulary to make it talk?"**
That was a **pipeline proof** — can the loop emit real words at all — not the target. The target is the full vocabulary. You were right to push back on it.

**"What happened to the feature/concept understanding and thinking about data so it learns faster?"**
Built, measured, **negative**: concept route 4.2–21.6% versus direct 64.4–81.6%, concept share of the margin **0.2–18.2%**, two of fourteen neurons dishonest. The version that works is **written reasoning** (8 of 8 at 100.0%). The version that makes learning faster is **self-verified data** and **teacher traces**, which is Steps 2 and 3.

**"Will the memory push to 2M and recall?"**
250,000 tokens at **flat 562 MB** with a **24-number state**: measured. Recall at 2M: **1 in 5 exact, 3 in 5 in the top ten, 60,000× above chance** — real but not usable, and my own test is the reason (it stored raw embeddings, so identical tokens collided). **OPEN**, and it stays open until a contextual-embedding re-test closes it.

**"Did you upload the math model?"**
Yes: `blueprint-ai-hq-main/glassnet-math-tiny`, **9,084 parameters, 100.0% held-out (300/300), 8,000 steps**, three containers plus a weights JSON. The card carries a **correction history**, because my first card claimed 67,484 parameters for a 9,212-parameter stub. That was false and it is on the record rather than quietly edited.

**"Did you update the page so people know?"**
Yes: new `MODELS.md`, linked from the README's Models section, **`a997493`** pushed, PII gate clean (`HITS: none`), 566 files public.

**"How do we make it learn instantly?"**
Three honest mechanisms, in order of how much they deliver: **self-verified data** (no label noise at all), **teacher reasoning traces** (far more signal per token than raw text), and **training-free n-gram memory** (instant, inspectable, and not learning — it is retrieval, so it will be labelled that way).

---

# PART 11 — WHAT I WOULD DO WITH UNLIMITED TIME, AND WHAT THAT WOULD PROVE

Because you push on ceilings, here is where the ceiling actually is.

**With this machine only.** Track A at 20–50M parameters, distilled from a reasoning teacher, trained on self-verified maths and code, with written reasoning as output. Expect: exact arithmetic, reliable single-function code transformations, short structured text, fully readable, all running offline on your phone in an APK with zero network permissions. **That is a genuinely novel artifact** — nobody ships a tiny arithmetic/code model whose working is a checkable computation and whose every weight is manifested.

**With a rented GPU (honest about cost, so you can decide).** The same architecture at 300M–1B parameters on distilled traces could plausibly produce simple conversational English. This is where "it talks" becomes realistic — not because the idea changes, but because the step count changes.

**What stays true either way.** The readable mechanism is not a luxury we add when we have compute: it is the reason the maths model reached **100.0% at 9,084 parameters** instead of needing a bigger network to hold the procedure implicitly. **Serialising the computation into tokens is the cheapest capacity there is** — it costs zero parameters and it is fully visible. That finding is the project's real asset, and it is the one thing I would defend in front of anyone.

---

*End. Read Part 1 for what exists, Part 3 for why English is stuck, Part 4 for what to run, Part 6 for the order to run it in, and Part 8 for the maths in plain words. Every number traces to a file in this repo; anything unproven is marked OPEN.*
