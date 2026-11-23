# THE GLASSNET BOOK
### How a transparent neural network is built, why it learns maths in 75 seconds and refuses to learn English, and exactly how we fix that

Written 2026-11-23. Every number in this book is either **MEASURED** (it happened in this project, with a file on disk that proves it) or **LITERATURE** (a published result I did not reproduce). Nothing is an estimate dressed as a fact. Where we failed, the failure is written down with its cause.

---

# PART 0 — THE WHOLE IDEA IN ONE PAGE

Imagine a machine that answers questions, and instead of hiding its reasoning in a black box, it writes its working down in the same ink as its answer. That is GlassNet.

Here is the smallest true example. You ask it `47 + 85`. It does not look up a table of 10,000 sums. It writes six tokens:

```
2   0   3   1   1   0
```

Those are **digit/carry pairs**, written right to left, the way a person does a column sum:

```
47 + 85
  7 + 5 = 12   -> write digit 2, carry 1     (tokens: 2, 0)
  4 + 8 + 1 = 13 -> write digit 3, carry 1   (tokens: 3, 1)
  nothing left, write final digit 1, carry 0 (tokens: 1, 0)

read the digits back to front: 1, 3, 2  ->  132  ✓
```

The model has **9,084 numbers** in it. It scores **100.0% on 300 addition problems it has never seen**. You can open the app, click any neuron, and watch those numbers produce those digits.

**Why this is different from a chatbot.** A chatbot's answer arrives with no visible cause. GlassNet's answer arrives with its cause already on the page, and because the cause is *output*, the model cannot cheat: if it writes the wrong working, it writes the wrong answer. Honesty is not a promise about this model, it is a structural property of it.

**Why maths came fast and English did not.** Addition is **one rule** applied to 10 symbols. English is **statistics over 294 million tokens of text**. Learning one rule in a small system is a different physical problem from learning the shape of a language. Numbers below explain both.

**The central finding of this book.** Teaching a small model by showing it raw text is the *slowest* way to teach it. There are three faster routes that are legal, affordable and — for two of them — already proven in this repo:

1. **Let it copy a teacher's thinking, not the teacher's answers.**
2. **Give it data that a machine can verify**, so every label is correct by construction (maths and code both allow this).
3. **Give it a memory it can read without training at all** (an n-gram index answers instantly and never touches a gradient).

Everything in Parts 6 and 7 is one of those three, plus the GPU port that makes all of them happen faster.

**What you can do after reading this book.** You will understand what a neuron computes, why a gradient is a slope, why backpropagation is the chain rule done efficiently, why the concept layer we built failed, why 250,000 tokens fit in 562 MB, why the model cannot speak yet, and precisely what to run next. The maths is college level and every formula is followed by a plain-English translation.

---

# PART 1 — WHAT ACTUALLY EXISTS, MEASURED

This is the honest inventory. Read it before believing anything else, including the marketing on our own page.

## 1.1 Maths — genuinely working

**MEASURED**, 2026-11-23, 75 seconds of training:

```
step 8000/8000   loss 0.0001   token accuracy 100.0%
HELD-OUT: 300/300 exact = 100.0% on 2-digit addition never seen in training
params 9,084 | steps 8,000 | vocab 23 | context 15
exported: safetensors 37,728 B | GGUF 37,529 B | JSON 49,454 B | 15 tensors
OUTCOME: MATH1_READY
```

The loss falling to 0.0001 means the model is not approximately right on its training data, it is exactly right. The held-out number is the one that matters: 300 fresh problems, zero errors.

**The scrambling test** — because a tiny model could secretly be a lookup table, we break it on purpose:

| what we did | accuracy |
|---|---|
| leave the weights alone | **100.0%** |
| scramble the output weights | **0.7%** |
| scramble the first attention layer | **0.0%** |

If it were a table, scrambling the output would not matter — the table would still hold the answers. It collapses, so the answers live in the interaction of the layers. Nine thousand numbers also cannot physically store ten thousand sums; that is arithmetic, not opinion.

**A second honest check:** under *varying filler* — random noise tokens mixed into the prompt — the same model drops to **75.3% (226/300)**. A calculator never gets a sum wrong because of noise. This model does. That is the difference between a calculator and a learned network, and we publish both numbers rather than the flattering one.

## 1.2 Four operations in one model

**MEASURED**, 1,000 draws per operation, one model of 67,364 parameters that carries four operation tokens:

| operation | accuracy |
|---|---|
| addition | 94.0 – 98.6% |
| subtraction | 98.5 – 99.2% |
| multiplication | **64.0 – 70.4%** |
| division | 83.0 – 89.2% |
| pooled | 93.4% |
| **per-operation mean** | **76.1%** |

Both bottom rows are the same runs. Pooled looks good because addition and subtraction are easy; the per-operation mean is the fair number. Quoting 93.4% alone would be dishonest, so we quote the pair.

Multiplication is the weak one, and the reason is now understood — see Part 5.4. Multiplying multi-digit numbers needs **intermediate results written down** (the partial product rows). When we gave the model the ability to write those rows down, training token accuracy climbed to **95.2%** at step 3,000 before the run was stopped on instruction.

## 1.3 Two-operator expressions

**MEASURED**: `2 + 2 × 4` style problems, one model applied twice, precedence handled outside: **69.7 – 74.6%** on 181 unseen two-operator expressions. The model is not taught composition; it is asked to do a single operation, then another.

## 1.4 The app — three platforms, zero internet

**MEASURED**:

```
app/index.html                 26,579 bytes, universal runner with a file picker
GlassNet-Runner.apk            20,994 bytes, 0 INTERNET permissions
app/run-linux.sh, run-windows.bat, run-windows.ps1
standalone GlassNet-Math1.html 374.8 KB, weights inlined, no server
```

The **app is deliberately separate from the model**. It ships no weights; you load a `.glassnet` or `.json` file into it. The app reads the model's own metadata (`vocab`, `context`, `out_start`, `write_len`, `delim`, `stop`, `pad`, `ops`, `digits`) and draws its own buttons from that. It knows no task by itself. That is why the same app runs the addition model and the four-operator model without a rebuild, and why the *next* model — a talking one — will load into the same app unchanged.

Verified no-network at the APK level: **0 occurrences** of `http`, `https`, `fetch`, `XMLHttpRequest`, and **0 INTERNET permissions** in the manifest, checked by extracting the page back out of the APK and counting.

## 1.5 Memory — 250,000 tokens in flat memory

**MEASURED**:

```
document tokens   chunks   mean loss   surprise   state size   peak RSS
250,000           7,812    9.0872      0.194      24           562.3 MB
```

At 10,000 tokens the same run peaked at **560.8 MB**. So **25× the document cost +1.5 MB**. The carried state is **24 numbers**, identical no matter how long the document is.

The mechanism: the document is walked in small chunks; after each chunk a fixed-size summary of 24 numbers is carried forward. Nothing grows with length. The tool prints its own honest bound:

> *"gradients flow within a chunk (truncated-BPTT style); the carried state is a detached fixed-size summary"*

So the model **reads** 250,000 tokens in one pass at flat memory, but learning only propagates within a chunk. That is the standard truncation trade-off, stated in the output rather than hidden in a paper.

## 1.6 Recall — what the memory can and cannot do

**MEASURED**, recall of items planted at the very start and queried at the very end:

| stream length | top-1 recall | top-10 recall | chance (top-10) |
|---|---|---|---|
| 5 | 5/5 | 5/5 | — |
| 100 | 5/5 | 5/5 | 10% |
| 1,000 | 3/5 | 4/5 | 1% |
| 10,000 | 3/5 | 3/5 | 0.1% |
| 100,000 | 3/5 | 3/5 | 0.01% |
| 1,000,000 | **1/5** | 3/5 | 0.001% |
| 2,000,000 | **1/5** | 3/5 | 0.0005% |

At 2 million tokens, a specific item in the top ten is about **60,000× better than chance**, but exact recall is **1 in 5** and that is not usable.

**And here is the honest diagnosis of my own test.** The ladder stored the model's **raw token embedding** for each position. Two occurrences of the same word therefore produce an **identical vector**, so once the stream is long enough that the planted word also appears elsewhere, several slots match equally well and "which occurrence" becomes a coin flip. **A trained model stores contextual embeddings** — the same word in two places gives two different vectors — so the ambiguity should largely disappear. That is why the claim "2M of verbatim recall" is marked **OPEN** rather than closed. We will not call a 1-in-5 a success.

## 1.7 Where the concept layer failed

**MEASURED**. We built exactly what the original spec asked for: a named concept layer, each neuron trained to match a concept label, feeding a sparse rule layer, feeding the answer. Then we measured how much of the answer the concepts actually carried:

| metric | value |
|---|---|
| accuracy when the answer may only use concepts | **4.2 – 21.6%** |
| accuracy with the direct route available | 64.4 – 81.6% |
| rank of the correct class among 12,002 using concepts | 1,021 – 2,092 |
| share of the winning margin from concepts | **0.2 – 18.2%** |
| share of the winning margin from bias + direct path | 81.8 – 99.8% |
| concept honesty ("does the neuron fire on its name?") | 12 of 14 honest; `corner_ink` 17%, `row_ink_std` misnamed |

**Read that carefully**, because it is the most important negative result in this project. The named concepts were not where the answers were. The network routed around them. Installing human-readable labels on the middle did not make the middle human-readable, and it did not make learning faster.

**What did work, and this is the pivot the whole plan rests on:** the model **writing its reason as output tokens**. Across **8 of 8** reasoning tasks it scored **100.0%**, including one where the trigger word was drawn from the *same* id pool as the decoys so no special cue token existed.

The lesson, in one line: **a reason attached to a model is a story it can ignore; a reason the model has to write is a constraint it cannot escape.**

## 1.8 Failures I have to record

Not shame, engineering. Every one of these cost real time and each has a rule attached now.

1. **The four-digit 100% run saved no weights.** It measured train 100.0% and held-out 100.0% (n=500, 420 requiring carries, `2706 + 9406`) and then threw its weights away because `lens/carryN.py` has no save flag. **Rule: a result without a loadable checkpoint does not exist.**
2. **The card claimed 67,484 parameters for a 9,212-parameter file.** The uploaded artifact was a 200-step, 0.0%-accuracy smoke stub. **Rule: every published number is read out of the uploaded file's own metadata, never from memory.**
3. **A benchmark printed 0.1%** while the same file answered 12 of 12 in the app, because the harness built an 8-slot input while the model was trained on a 5-slot layout. **Rule: audit the instrument before blaming the model.** This has now paid off six times.
4. **Wrong trainer for English.** Two full English runs used `width_trained.py`, a width *probe* whose only route to output is 8–72 word-presence switches. It structurally cannot produce fluent text. **Rule: check the trainer can express the output format before measuring anything.**
5. **Our own `lens/cuda/` folder shadowed cuda-python**, so `import cuda` resolved to us and cupy died with `No module named 'cuda.pathfinder'`. **Rule: training scripts live at the project root, never inside `lens/`.**
6. **The GPU was idle for days** because `GlassLM` is numpy — 45 numpy calls, 3 cupy references. Every "GPU run" in that period was a CPU run. **Rule: prove device use with `nvidia-smi` during the run, not from intent.**

---

# PART 2 — WHAT A NEURON ACTUALLY IS

No mystery, no magic. A neuron is a number box with a dial, and learning is turning the dial.

## 2.1 The computation

A single neuron receives some numbers, multiplies each by a weight, adds them, adds a bias, and passes the total through a small non-linear squashing function.

```
z = w1·x1 + w2·x2 + w3·x3 + b
y = max(0, z)            <- ReLU
```

Translated into English: **"score = weighted vote of the inputs, plus a personal starting opinion; if the score is negative say nothing, otherwise say the score."**

- The **weights** `w` are how much this neuron cares about each input.
- The **bias** `b` is its resting opinion before it sees anything.
- The **non-linearity** (`max(0, z)`) is the smallest possible decision: **off or on, and how strongly on**. Without it, stacking a thousand layers would still be one straight line — the whole network would collapse into a single matrix multiply.
- The **output** `y` is one number: how loudly this neuron shouts to the next layer.

That is the entire unit. A real layer is hundreds of these in parallel, which is a single matrix multiplication — one reason GPUs matter: they do thousands of these multiply-adds simultaneously.

**Why "how a neuron works" is answerable here when it usually is not.** In a large model one neuron often fires for several unrelated things — this is **superposition** (**LITERATURE**: *Feature Superposition in Neural Networks: From Theory to Practice*, and the mechanistic-interpretability surveys note that when a network needs more features than it has dimensions it packs several into one direction, producing polysemantic neurons). In our arithmetic models the job is narrow enough that a neuron's role is legible: you can read the weight that turns a carry into a digit. **Scale is what destroys readability, not neurons.**

## 2.2 Learning is slope-following

Define the **loss**: one number saying how wrong the model is. For our classifier over `C` classes with the true class `t`:

```
loss = -log( softmax(logits)[t] )
```

Plain English: **squash the scores into probabilities, then take minus the log of the probability the model gave the right answer.** Exactly right → probability 1 → loss 0. Confidently wrong → loss large. This is *cross-entropy*.

Now the only question that matters: **if I nudge weight `w` up a tiny bit, does the loss go up or down?** That is a derivative, `dLoss/dw`. If it is positive, nudge down; if negative, nudge up. Do that millions of times:

```
w := w - learning_rate · dLoss/dw
```

Plain English: **"take a small step downhill."** The learning rate is step size — too big and you leap over the valley, too small and you crawl.

**Why we never trust a gradient without checking it.** Calculus can be derived wrong. So for every operation we compute the slope two ways:

```
analytic:  dLoss/dw                      from our own backward code
numeric:   (loss(w+ε) - loss(w-ε)) / 2ε  by literally nudging the number
```

If those disagree, our code is wrong. Every gradient in this project is checked this way before training. A model with a subtly wrong gradient still learns *something*, which is exactly why an unchecked gradient is dangerous — it fails quietly, and the loss curve looks plausible.

## 2.3 Backpropagation, in one paragraph

A network is a chain of functions; the loss depends on the last layer, which depends on the one before, and so on back to the input. By the chain rule, the slope of the loss with respect to an early weight is the product of the slopes along the path to it. Backpropagation just walks the graph **backwards once**, reusing each intermediate slope instead of recomputing paths — it costs about the same as the forward pass, which is why big networks are trainable at all. That is the whole idea: **remember the intermediate values on the way forward, then multiply slopes on the way back.**

## 2.4 Why the reason-as-output design is not a gimmick

Look at the token stream for `47 + 85`: `2, 0, 3, 1, 1, 0`. The working is literally part of the sequence the model must predict. So training punishes a wrong *reason* exactly as hard as a wrong *answer*, and at inference, if the working is wrong, the answer is wrong.

Contrast with the usual approach — train on answers, then ask a separate model (or the same one, afterwards) to explain. In that design the explanation has no causal power over the answer; it is generated after the fact and can be fluent nonsense. **MEASURED here: concepts attached to the middle carried 0.2–18.2% of the margin. Reasons written as output were exact in 8 of 8 tests.** Same network family, opposite outcome, difference is *where the explanation sits in the computation*.

## 2.5 The four numbers that describe any neuron in our models

1. **shape** — how many inputs it listens to (e.g. a `[32, 64]` weight matrix).
2. **role** — where it sits: embedding, attention query/key/value/output, MLP, layer-norm scale/shift.
3. **layer index** — which block it belongs to.
4. **its exported index** — the exact offset in the flat weight file.

Every export writes an **alignment manifest** carrying all four for every tensor, and **refuses to export** if the declared parameter count does not match the actual arrays. That is how "we can see each neuron" survives the trip from training to your phone. **MEASURED**: 25 tensors, 2 layers, 67,364 parameters, weights verified identical array-by-array after alignment.
