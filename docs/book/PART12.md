# PART 12 — WHAT IS INSIDE THE WHOLE THING, AND THE ONE IDEA THAT MAKES EVERYTHING ELSE POSSIBLE

You asked what it actually contains, how the network works, and what the *new* idea is that makes all of it possible. This part is the missing piece — the other parts describe what exists and what failed; this part describes **the machine as a whole** and **the mechanism that turns experience into instant skill**.

---

## 12.1 The complete inventory — everything the system contains

There are **five layers** of thing in this project, and only the middle one is "the neural network". Keep them separate or nothing makes sense.

```
LAYER 5   experience     traces, cached rules, n-gram counts, run logs
LAYER 4   verification   data checks, gradient checks, executors, accuracy bars
LAYER 3   the network    tensors, layers, forward, backward, optimiser
LAYER 2   the container  .glassnet / .safetensors / .gguf + metadata manifest
LAYER 1   the surface    app HTML, APK, launchers; reads metadata, knows no task
```

**LAYER 3, the network itself** — for the shipped model, exactly this and nothing else:

| tensor | shape | what it is |
|---|---|---|
| `P` | [15, 32] | position table: 15 input slots → 32 numbers |
| `A` | [23, 4] | token table: 23 vocabulary entries → 4 numbers |
| `B` | [4, 32] | lifts the 4 token numbers to the 32-wide working width |
| `Wq_0` `Wk_0` `Wv_0` `Wo_0` | [32, 32] ×4 | attention: query, key, value, output projections |
| `W1_0` | [32, 64] | feed-forward expand |
| `W2_0` | [64, 32] | feed-forward contract |
| `ln1_scale_0` `ln1_shift_0` | [32] ×2 | normalise attention output |
| `ln2_scale_0` `ln2_shift_0` | [32] ×2 | normalise feed-forward output |
| `lnf_scale` `lnf_shift` | [32] ×2 | final normalisation before the readout |

**15 tensors. 9,084 numbers. One layer.** That is the entire "brain" of the shipped model. Everything else that makes it appear intelligent is **layout, verification, and cached experience** — not weights.

**LAYER 2, the container** carries the interpretation, which is why the app can run a task it was never told about:

```
vocab 23 | context 15 | out_start 9 | write_len 6 | delim 20 | stop 21 | pad 22
noise0 10 | noise_n 10 | digits 2 | d_model 32 | layers 1 | heads 2 | d_mlp 64
params 9,084 | heldout_accuracy 100.0 | steps 8000
```

Read `out_start 9` and `write_len 6` plainly: **"the written working begins at output position 9 and runs 6 tokens."** That is the whole reason the trace is visible. The task lives in the **data layout**, not in special-case code.

**LAYER 4, verification** — the parts that decide whether anything above is true: the data check that refuses to train when a trace does not rebuild real arithmetic; the gradient check against a numerical nudge; the held-out re-score that refuses to export below the bar; the alignment manifest that refuses to export on a parameter-count mismatch. **These are not tests around the model, they are what makes the model's claims meaningful.**

**LAYER 5, experience** — the part almost nobody builds, and the subject of 12.5: run logs, verified traces, cached rules, and n-gram counts. This is where "learning instantly" actually lives.

---

## 12.2 The forward pass, in real shapes

Question: `47 + 85`. Six lines, no hand-waving.

```
1. LAYOUT      ids = [4, 7, ADD, 8, 5, DELIM] padded to 15 slots
               -> 15 integers

2. EMBED       P[15,32] gathers a 32-vector per slot
               A[23,4]  gathers a 4-vector per token, B[4,32] lifts it to 32
               -> x, shape [15, 32]

3. ATTEND      q = x·Wq, k = x·Wk, v = x·Wv          each [15,32]
               scores = q·kᵀ / sqrt(32)              [15,15]
               mask: position i may see only j <= i   (causal)
               weights = softmax(scores)              rows sum to 1
               attended = weights·v                   [15,32]
               x = x + attended·Wo                    residual add

4. THINK       x = layernorm2(x + relu(x·W1)·W2)      [32,64] then [64,32]

5. NORMALISE   x = x * lnf_scale + lnf_shift           [15,32]

6. READ OUT    logits = x[-1] · Wout                   [23]
               next token = argmax(logits)
```

Step 6 is run repeatedly: each chosen token is appended to the layout and the whole pass runs again, until `STOP`. That is how six working tokens and a final answer appear. **The model is not "thinking" in one shot; it is writing, one token at a time, and reading what it already wrote.**

**Plain English for the whole sequence:** *look at the layout, let every slot look back at earlier slots and decide what matters, mix what it found, normalize, and predict the single best next token. Then write that token down and do it again.*

**Where the intelligence is.** Not in any single weight. It is in this loop: layout → attend → think → write → append → repeat. Change the layout and the same 9,084 numbers do a different task. That is why the app is generic and the model file is small.

---

## 12.3 The five mechanisms already proven in this repo

1. **Write the computation, don't hope for it.** Reason as output tokens. 8 of 8 tasks at 100.0%.
2. **Refuse bad data.** The trainer will not learn a trace format that fails real arithmetic.
3. **Re-score before you ship.** Export gated on held-out accuracy.
4. **Manifest every tensor.** Export gated on count match; weights verified identical after alignment.
5. **Carry a fixed state.** 250,000 tokens at flat 562 MB with a 24-number state.

Proven mechanisms are the foundation. They are not enough on their own, which is what the next section is about.

---

## 12.4 THE NEW IDEA — THE SKILL COMPILER

**The problem it solves.** Training is slow because it changes weights, and weights are global: to learn one new pattern you nudge everything. Human learning is not like that — you solve a problem once, you remember *the method*, and the next time it is instant. Nothing in our stack did that. **This is the missing mechanism.**

**The idea in one sentence.** *When the model writes a correct trace and an independent checker confirms it, freeze that trace as a named rule. Next time the same shape of problem arrives, run the rule instead of the network — and let the network only handle what no rule covers yet.*

Call it the **skill compiler**. Experience compiles into rules. Rules run instantly and cost zero gradients.

### The loop, in five steps

```
   PROBLEM
      |
      v
1. RECOGNISE   is there a cached rule whose shape matches?
      |                                   yes -> run it, DONE (no network, instant)
      v no
2. WRITE       the network writes its working trace + answer
      |
      v
3. VERIFY      an independent checker decides: correct or not?
      |             (arithmetic rebuild / code executor / unit tests)
      |-- wrong --> discard the trace, count the attempt, try a different layout
      v correct
4. COMPILE     store the trace as a named rule: shape -> steps
      |        store the n-gram counts around it for instant lookup
      v
5. NEXT TIME   step 1 finds it. The network is consulted less and less.
```

**Why this makes the whole system get faster the more it is used** — and why it is honest:

- Every stored rule was **verified by an independent checker**, not by the model's confidence. A hallucinated rule cannot enter the library.
- Rules are **readable and editable**. A human can open the library, read `two_digit_add_with_carry: 3 steps`, and delete a bad one.
- Rules **never overwrite weights**. So a bad rule cannot silently corrupt the network; removing it restores behaviour exactly.
- The network **stays the teacher of last resort**: when a shape is new, it writes a candidate; when the candidate is wrong, nothing is learned.

**This is the difference between "learning" and "training".** Training is one mechanism (gradients on weights). Learning in the full sense is: *try, verify, remember the method, reuse it.* We built the try and the verify. The compile-and-reuse step is the new piece.

### What a cached rule actually is

Not a sentence. A small record with five fields:

```
name        two_digit_add_with_carry
shape       [2 digits][ADD][2 digits] -> 3 digit/carry pairs
trace       [(2,0),(3,1),(1,0)]          verified against arithmetic
checker     arithmetic_rebuild          759/759 correct when stored
support     759 successes, 0 failures
cost        0 parameters, 0 gradients, ~0 ms
```

**Plain English:** *"when you see two two-digit numbers being added, write these three pairs — we have done it 759 times and it has never been wrong."* The `support` count is the honesty. The `checker` name is the audit trail.

### Why this is the right answer for our hardware

```
changing weights       slow, global, risky, needs GPU hours
caching a verified rule instant, local, reversible, needs a file write
```

On a 6 GB card with no tensor cores, **the cheapest capacity in the system is the disk and the trace, not the FLOPs.** The same logic that made the 9,084-parameter model score 100% — serialise the computation — extends into a library of verified procedures. That is scaling by *organisation* instead of scaling by *compute*.

---

## 12.5 The full architecture this implies

Four modules, each doing one job, all readable:

```
1. THE WRITER      the network. Writes traces. Small, readable, manifested.
2. THE CHECKER     independent, not the model. Arithmetic rebuild, or a sandboxed
                   executor for code, or unit tests. Says yes or no. No opinions.
3. THE LIBRARY     verified rules + n-gram counts. Readable, editable, versioned.
                   Grows forever. Costs disk, not VRAM.
4. THE ROUTER      given a problem, pick: library rule, n-gram lookup, or the network.
                   Must print WHICH one answered, every time.
```

**Why the router must announce itself.** Because the failure mode that destroys trust is a system that quietly answers from a cached rule and lets you believe a neural network reasoned it out. Every answer prints: `answered by rule two_digit_add_with_carry, support 759, 0 failures` or `answered by network, held-out 100.0%`. **No silent sourcing, ever.**

**Where each piece already exists in this repo:**

```
writer    lens/math_app.py, the 15-tensor model                        EXISTS
checker   rebuild(trace) == a + b, refuses to train on mismatch        EXISTS
library   MISSING - this is the new work
router    MISSING - this is the new work
```

Two modules. That is the whole remaining gap to a system that **learns instantly, honestly, and visibly** — and it fits in the same app, because the app already reads its behaviour from a metadata file.

---

## 12.6 How to implement it, concretely

**Step 1 — the library file** (one JSONL, append-only, never edited in place):

```json
{"name":"2d_add_carry","shape":"[2d][ADD][2d]","trace":[[2,0],[3,1],[1,0]],
 "checker":"arithmetic_rebuild","support":759,"failures":0,"created":"2026-11-23"}
```

Append-only means a bad rule is *retired* with a flag, never deleted, so history is auditable.

**Step 2 — the recogniser** (a shape matcher, no learning): does the incoming layout match a rule's shape? Compare token classes, not strings.

**Step 3 — the compiler** (runs after every successful verified trace):

```
if checker_ok(trace):  library.append(record)  else:  counters[fail] += 1
```

**Step 4 — the router** (prints its source):

```
if shape in library:  answer, print("rule %s support %d" ...)
elif ngram_hit:       answer, print("ngram count %d" ...)
else:                 answer, print("network heldout %.1f%%" ...)
```

**Step 5 — the gate that decides whether the idea worked** — and it can fail:

> With the library enabled, **network consultations must drop** on a repeated task mix, **accuracy must not drop**, and **every answer must name its source**. If consultations do not fall, the router is broken. If accuracy falls, a bad rule entered the library. If a source is missing, the test fails outright.

Predictions written in advance: consultations **below 50%** by the second pass over the same mix; accuracy **≥** network-only; zero unlabelled answers.

---

## 12.7 How each piece is named in the literature (the PhD vocabulary)

So you can read papers with the right words.

| our plain name | the academic name | note |
|---|---|---|
| write the working | **scratchpad / chain-of-thought serialisation** | proven here at 8 of 8 |
| cache a verified trace as a rule | **skill compilation / procedural memoisation / case-based reasoning** | the new work |
| the checker decides | **verifier-in-the-loop / execution-guided decoding** | arithmetic and code both allow it |
| data that cannot be wrong | **self-verifying synthetic data** | removes label noise |
| read without training | **training-free retrieval / n-gram memory (infini-gram)** | instant, inspectable |
| a few steps at inference | **test-time adaptation / fast weights** | honest "learns instantly" |
| many specialists, one at a time | **sparse mixture-of-experts upcycling** | capacity without compute |
| the small state carried forward | **recurrent state / truncated BPTT** | 250K tokens at flat memory |
| several meanings per neuron | **superposition / polysemanticity** | why our concept layer failed |
| copy the teacher's thinking | **reasoning-trace distillation** | short traces can beat long |
| the router announcing its source | **provenance labelling / attribution** | non-negotiable for trust |

**The one-line thesis to defend in front of anyone:** *a small network that writes verifiable computations, stores the verified ones as readable rules, and announces which rule it used can beat a much larger network on narrow verifiable tasks — and you can audit every step.* That is not a claim about beating GPT; it is a claim about beating it **per parameter on tasks where correctness can be checked**, which is where our maths result already stands at 100.0% with 9,084 numbers.

---

## 12.8 What to build the moment work resumes

```
1. fix lens/carryN.py to save checkpoints        (results must not evaporate)
2. GPU port, prove steps/hour with nvidia-smi    (everything multiplies by this)
3. the library + recogniser + compiler + router   (the new idea, ~300 lines total)
4. the gate in 12.6, predictions written first   (does it actually get faster?)
5. then distillation data, self-verified code, n-gram memory
```

Items 3 and 4 are **days of work, not weeks**, because every prerequisite already exists: verified traces, an independent checker, a generic app, and a metadata-driven container. The missing parts are a file to append to, a shape matcher, and a router that tells the truth about where the answer came from.

---

*End of Part 12. This is the part that says what the system is: a small readable writer, a strict independent checker, a growing library of verified rules, and a router that always says which one answered. Three of those four exist. The library is the new idea, and it is what turns a model that can do maths into a system that gets faster every time it is used.*
