# PART 14 — OUR MODEL: HOW IT WORKS, HOW ITS BRAIN FORMS, AND THE FULL SOLUTION

This is the last part, and it is the one that answers three questions in plain order: **what is our model, how does it actually work, and how does a brain form inside it.** Then the solution, stated whole.

---

## 14.1 The answer in one paragraph

Our model is a **small writer**, not a knower. It has 9,084 adjustable numbers and one job: given a layout of tokens, write the next token. Because we place its *working* in the output stream rather than hiding it in hidden layers, the working is visible and checkable. Around that writer sit three organs that real brains also have: a **checker** (decides truth), a **memory** (stores what is already known), and a **router** (decides which organ answers). Training changes the writer. Experience grows the other three. That is the whole design, and it is deliberately small so that every part can be read.

---

## 14.2 The four organs

```
        ┌──────────────────────────────────────────────┐
        │                  THE ROUTER                  │  decides who answers
        │   (prints its source every single time)      │
        └───────┬──────────────┬───────────────┬───────┘
                │              │               │
          ┌─────▼─────┐  ┌─────▼─────┐  ┌──────▼──────┐
          │  WRITER   │  │  MEMORY   │  │   LIBRARY   │
          │  network  │  │  n-gram   │  │  verified   │
          │ 9,084 knobs│ │ + 24-state│  │   rules     │
          └─────┬─────┘  └─────┬─────┘  └──────┬──────┘
                │              │               │
                └──────────────┴───────────────┘
                               │
                       ┌───────▼────────┐
                       │    CHECKER     │  says yes or no. no opinions.
                       │ arithmetic /   │
                       │ code executor  │
                       └────────────────┘
```

Three of these exist right now. The library and router are the new work. **This is the map for the next session.**

---

## 14.3 HOW OUR MODEL WORKS — the complete walkthrough

### Stage 1: the layout

The input is not a sentence. It is a **fixed grid of 15 slots**. For `47 + 85`:

```
slot:   0    1    2      3    4    5       6   7   8  ... 14
value:  4    7   ADD     8    5   DELIM   STOP PAD PAD ...
                                              (working appears here as it is written)
```

Three things to notice, because they are the design:

1. **Digits are separate tokens**, one per slot. The model never sees the number "47" as a quantity; it sees 4 then 7. Everything it does is digit-level, which is why it can generalise to any width.
2. **`ADD` is a token, not a code path.** The same model handles subtraction because `SUB` is another token in the same vocabulary. Adding an operation does not add code.
3. **`DELIM` marks the boundary** between question and working. That is how the model knows "now I write the answer" rather than "now I keep reading".

### Stage 2: embedding — turning symbols into directions

```
A[23, 4]      each of 23 vocabulary entries -> 4 numbers
P[15, 32]     each of 15 slot positions   -> 32 numbers
B[4, 32]      lift the token's 4 numbers  -> 32 numbers
x = P[pos] + B[A[token]]        shape [15, 32]
```

**Why 4 numbers for a token?** Because the vocabulary is tiny and the job is narrow. Four dimensions is enough to distinguish 23 symbols with room to spare. This is not a compromise forced by hardware — it is the right size for the problem, and it is why the whole model fits in 9,084 numbers.

**Why position gets its own table?** Because "digit in the tens place" and "digit in the ones place" must be different things. A token at slot 0 is not the same evidence as the same token at slot 4. The position table supplies that context.

**Plain English:** *each symbol is a point in a small space of directions; add a direction for where it sits in the grid; now the model has 15 vectors of 32 numbers describing "what is here and where".*

### Stage 3: attention — the model looking back

```
q = x·Wq      k = x·Wk      v = x·Wv          each [15,32]
scores = q·kᵀ / sqrt(32)                      [15,15]
masked: score[i][j] = -inf for j > i           (cannot see the future)
weights = softmax(scores)                      rows sum to 1
attended = weights·v                           [15,32]
x = x + attended·Wo                            residual
```

**What this actually does for addition.** Slot 5 (where it is about to write) must know that slot 1 held a 7 and slot 0 held a 4. There is no wire connecting them — the only mechanism is attention. So the query at slot 5 learns to match the keys of the operand slots, and the values carry the digit information forward.

**Why the causal mask is not optional.** Without it, the write position could look at the working it is *about to produce* — training accuracy would look perfect and the model would produce nothing at inference. The mask is what forces it to only use what a person doing the sum would have.

**Why `sqrt(32)`.** Dot products of 32-dimensional vectors have spread proportional to `sqrt(32)`. Dividing keeps the softmax in a live range. Too-large scores saturate it to one-hot, and a saturated softmax has essentially zero gradient — the model would stop learning.

**Plain English:** *every position asks "what earlier information is relevant to me?", every earlier position advertises, agreement decides how much each contributes, and the result is a weighted mix of what they offered.*

### Stage 4: the feed-forward — where the arithmetic logic lives

```
h = relu(x·W1)          [15,32] -> [15,64] -> relu
x = x + h·W2            [15,64] -> [15,32], residual
```

This is the part that actually decides *"digit 7, carry 1 → write 2, carry 0"*. Sixty-four intermediate numbers per position, each either **off** (negative → zeroed by ReLU) or **on**. A pattern like "digit ≥ 5 AND carry = 1" can be one intermediate number being on. The ReLU is what makes these patterns possible — without it, stacking layers would still be a single straight line and the model could not represent "if".

**Measured proof that this layer matters:** scrambling the first attention layer dropped accuracy from **100.0% to 0.0%**. It is not decoration; it is the computation.

### Stage 5: normalisation and readout

```
x = x * lnf_scale + lnf_shift                 re-centre, re-scale, re-offset
logits = x[last] · Wout                      [32] -> [23] one score per token
token = argmax(logits)                       then APPEND and repeat
```

**The append-and-repeat is the most important line in the model.** Each predicted token is written into slot 6, then 7, then 8, and the whole forward pass runs again with the new token present. So when the model writes the second digit, it can see the first. **This is how six tokens of working produce one correct answer** — not one giant leap, but six small steps that can each read the previous ones.

### Stage 6: what training actually changed

Before training, the 9,084 numbers are random and the loss is about **3.14** — exactly `ln(23)`, i.e. guessing. After **8,000 steps**:

```
step    1     loss 3.2278   token accuracy 0.0%
step  800     loss 1.0324   (from a separate 4-digit run, shown for shape)
step 2400     loss 0.0025   token accuracy 100.0%
step 8000     loss 0.0001   token accuracy 100.0%
```

**What changed physically:** the readout head learned to map "position state" to "the right digit token"; the feed-forward block learned carry combinations; attention learned to route operand digits to the write position; embeddings moved so that digits with similar roles sit in similar directions. **None of that was programmed. All of it came from `w := w - η·(slope)` applied 8,000 times.**

### 14.3.7 Why it generalises rather than memorises

Three separate pieces of evidence, each measurable:

1. **300 unseen problems, 100.0% correct.** There are 10,000 possible two-digit pairs; a table would need them all.
2. **Scrambling destroys it** — 100.0% → 0.7% when the output weights are shuffled, → 0.0% when the first attention layer is. A lookup table would survive that.
3. **Noise hurts it** — varying filler drops it to **75.3%**. A calculator is immune to noise; a learned procedure is not.

---

## 14.4 HOW THE MEMORY WORKS

Two different memories, and they are for different jobs.

**The 24-number carried state.** For long documents, the model walks the text in chunks and, after each chunk, compresses everything so far into 24 numbers that travel forward. **Measured: 250,000 tokens at flat 562 MB** — 25× the document for +1.5 MB. The honest limit, in the tool's own words: gradients flow within a chunk; the carried state is a detached summary. So it **reads** arbitrarily far but **learns** locally.

**The attention read (content-addressable memory).** For recall, a slot store holds a vector per position. To read, the current token's vector is compared against every stored vector and used as weights to sum them. **Measured at 2,000,000 tokens: 3 of 5 planted items in the top ten, about 60,000× above chance, 1 of 5 exact.** Exact recall is unreliable, and the reason is now diagnosed: the test stored **raw** token vectors, so two occurrences of one word became identical and could not be told apart. Contextual vectors would differ — that is the open experiment.

**Plain English:** *one memory is a short note to yourself that survives a long book; the other is a filing cabinet you can search. The note is reliable and tiny; the cabinet is huge and approximate.*

---

## 14.5 THE BRAIN FORMING

This is the part you asked for, and it is the part I had not written down. Here is how a brain **forms** in this system — not "gets trained", but **grows organs in order**, each one physical, each one inspectable.

### Why this is formation, not training

Training changes one organ (the writer). Formation **adds new organs over time**, and each new organ is a file you can open:

```
organ            physical form                      grows by
reflex           weights in the .glassnet file       gradient steps
muscle memory    rules in library.jsonl              verified success
short-term       the 24-number state                 every chunk read
long-term recall n-gram index                        counting text
executive        router policy                       measurement of what wins
```

**A real brain is not one mechanism either.** It has reflexes, habits, working memory, long-term knowledge and an executive that chooses among them. Our system has the same five, and that is not decoration — it is the only way a small writer can behave like more than a small writer.

### Stage 0 — the blank block (minutes)

Random numbers, loss `ln(vocab)`. It has structure (layers, shapes, layout) but no content. **Analogy: a newborn's reflexes without calibration.** Nothing can be claimed yet. Our English model is stuck here at 9.09 vs 9.39.

### Stage 1 — reflex forms (minutes to hours)

Gradients turn the writer into a reliable pattern machine on one task. **Measured: 75 seconds to 100.0% on addition.** This is the reflex — fast, automatic, invisible in its depths, but verified by the checker.

**What forms physically:** attention learns where to look; the feed-forward block learns the carry combinations; the readout learns digit mapping. **What does not form:** any understanding of *why*. That is what the later stages are for.

### Stage 2 — the procedure gets externalised (same run)

The writer starts writing its working. This is the single most important structural event in the system, because **the computation moves out of the hidden layers and into the token stream**.

**Why this is brain-formation and not a formatting choice:** a computation that lives in weights can only be probed with difficulty and cannot be audited. A computation that lives in tokens **can be read, checked, stored, replayed and edited**. The brain grows a **scratchpad** — the same move a child makes when it starts writing down carrying instead of doing it silently.

**Measured: 8 of 8 reasoning tasks at 100.0%.** And the counter-example is equally clear: concepts forced onto hidden neurons carried only **0.2–18.2%** of the answer. Structure in the wrong place does not form anything useful.

### Stage 2.5 — the checker prunes wrong habits (continuous)

Every candidate trace is tested against reality before it is allowed to influence anything. Arithmetic rebuild, or executing code, or unit tests. **This is the immune system.** Without it, a system that grows by accumulation would accumulate errors. Ours cannot: the pipeline **refuses to train** on a trace format that fails real arithmetic, and **refuses to export** below the accuracy bar.

**Analogy:** a correction signal from the world, not from the self. A model grading its own confidence is how hallucination grows; a model graded by an executor is how skill grows.

### Stage 3 — muscle memory crystallises (adds a new organ)

Here is the step that does not exist yet, and it is the one that makes everything possible: **a verified trace becomes a named rule.**

```
experience   the writer solved 759 two-digit additions correctly
crystallise  store: shape [2d][ADD][2d] -> trace [(2,0),(3,1),(1,0)]
             checker arithmetic_rebuild, support 759, failures 0
result       next time, this shape is answered in ~0 ms, 0 gradients
```

**What this means biologically:** a skill practised until it is reliable stops needing conscious effort. The system stops asking the writer to re-derive something it has already proved. **This is why the brain can grow without the writer getting bigger** — new capability lands in the library (cheap, on disk), not in the weights (expensive, needs GPU hours).

**Cost comparison, on our actual hardware:**

```
one new skill via weights   hours of GPU time, global, risky
one new skill via a rule    one file append, local, reversible
```

### Stage 4 — the executive forms (the router)

Once there are several organs, something must choose. The router answers: is there a rule whose shape matches? Is there an n-gram hit? Otherwise the writer.

**It must print its source, every time.** `answered by rule 2d_add_carry, support 759` or `answered by network, held-out 100.0%`. **No silent sourcing.** Executive function without attribution is just confident guessing.

**This is the organ that turns a pile of parts into a mind-shaped thing**, because choosing *which* faculty to use is what makes behaviour coherent.

### Stage 5 — long-term recall (n-gram memory)

Counting the corpus gives instant knowledge with no training: *"after this 5-token sequence, token X appeared 4,112 times."* The count **is** the explanation.

**Honest boundary:** retrieval, not learning. It cannot generalise to unseen phrasing and it inherits whatever bias is in the counts. It gets shipped clearly labelled as its own organ, which is exactly what a brain does with recognition memory: you know you have *seen* something before, which is different from *reasoning* it out.

### Stage 6 — plasticity (test-time adaptation)

A few gradient steps on twenty examples of a new pattern, then score the same items before and after. **Measured honestly, both numbers quoted.** This is short-term learning: the system adapts now, and either the adaptation is useful or it is discarded.

### The formation timetable, stated honestly

| time | what exists | what can be claimed |
|---|---|---|
| **hour 1** | writer trained on maths; traces verified | arithmetic, 100.0% held-out, 9,084 params |
| **day 1** | GPU port; real English experiment at matched tokens | steps/hour, held-out loss vs 9.39 |
| **week 1** | self-verified code data; written reasoning on words | executed correctness on code |
| **week 2** | library + router (**the new organ**) | consultations drop, accuracy holds, every answer labelled |
| **month 1** | n-gram memory; test-time adaptation | instant facts; before/after deltas |
| **month 3+** | MoE upcycling; distilled product track | capacity growth; fluency in Track B |

**Read that table as a promise about order, not speed.** Each stage is gated by a measurement, and a stage that fails its gate does not get promoted.

---

## 14.6 THE SOLUTION, WHOLE

**The problem:** we need a model that talks, does maths and code, learns fast, and hides nothing. On 6 GB with no tensor cores.

**The solution, in five sentences.**

1. Keep the **writer small and readable** — it writes its computation instead of hiding it.
2. **Verify with an independent checker** — arithmetic rebuild and code execution — and never trust a trace that fails.
3. **Crystallise verified traces into a library of named rules**, so the brain grows on disk instead of costing GPU hours.
4. **Add retrieval memory and test-time plasticity** for knowledge that does not need reasoning and patterns that need adapting.
5. **Let a router choose and always announce which organ answered**, so transparency survives growth.

**Why this can actually reach the goal where raw training cannot:** training a 6 GB card on raw text needs step counts it cannot reach. This design reaches capability **per problem class** instead of per token — and for maths and code, the class is verifiable, so correctness is cheap to confirm and cheap to keep.

**What is proven, what is next, what is blocked** — the honest split:

```
PROVEN   written reasoning 8/8 at 100% · maths 100% held-out at 9,084 params
         verified-data gate works · alignment manifest works · 250K flat memory
NEXT     GPU port · teacher-trace distillation · self-verified code · library+router
BLOCKED  fluent English (needs steps, not ideas) · MATH-500/MMLU (vocabulary, not skill)
```

---

## 14.7 WHAT COULD GO WRONG, AND THE GUARD FOR EACH

| failure mode | what it looks like | guard |
|---|---|---|
| a wrong rule enters the library | accuracy silently drops | every rule stores its checker + support; a drop in accuracy fails the gate |
| the router lies about sourcing | confidence without provenance | unlabelled answer = test failure, not a warning |
| the writer memorises instead of learning | 100% train, 40% held-out | held-out score is mandatory beside every train score |
| the checker is wrong | confident nonsense admitted | checkers are independent code (executors), tested against known-good items |
| a result has no weights | "we got 100%" with nothing to load | **a result without a checkpoint does not exist** |
| the instrument is broken | 0.1% while the model answers fine | audit the instrument first — it has been the bug six times |
| growth without pruning | library bloats, conflicts multiply | append-only + retire flags; conflicting rules shadow each other and lose support |

---

## 14.8 The five commands that start all of this

```bash
cd "/run/media/yahya/HARD DISK 4/GlassNet"; unset PYTHONPATH PYTHONHOME

1. fix the checkpoint gap
grep -n "save" lens/carryN.py                     # there is no save flag. add one.

2. prove the GPU port
nice -n 19 taskset -c 11 .venv-gpu/bin/python3 -u lens/stream_train.py \
  lens/runs/chat/ship_gpu_d128.npz --doc-tokens 250000 --device gpu
nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader

3. build the new organ (library + recogniser + compiler + router, ~300 lines)
ls lens/ | grep -c library  || echo "to build"

4. the gate that can fail: consultations must drop, accuracy must hold, every answer labelled

5. then distillation data, self-verified code, n-gram memory
```

---

## 14.9 Closing

Our model is not a small copy of a big model. It is a **different kind of machine**: a writer that shows its working, a checker that cannot be argued with, a library that grows by proof, and a router that always says where the answer came from.

Three of those four exist and are measured. The library is the next thing to build, and it is the piece that makes the system get **faster every time it is used** — which is what "learning" was supposed to mean in the first place.

**What I will not claim:** that this will beat a large language model at conversation, or that fluent English is around the corner on this hardware. **What I will claim, with files behind it:** that a 9,084-number network which writes checkable computation can be exactly right on arithmetic, that its failures are documented rather than hidden, and that the design has a second growth path — the library — that does not require a bigger GPU, only more proof.

---

*End of Part 14 and end of the book. Read Parts 14.5 for the brain forming, 14.6 for the solution, and 12.4 for the skill compiler — those three sections are the plan. Everything else is either the evidence or the mathematics.*
