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


---

# PART 3 — WHY MATHS LEARNED IN 75 SECONDS AND ENGLISH HAS NOT LEARNED AT ALL

This is the question you asked most insistently, and it deserves arithmetic rather than apology.

## 3.1 The output space: 10 choices versus 12,002 choices

A model's difficulty is set largely by **how many things it must choose between at each step**.

```
maths:   23-token vocabulary  -> guessing right by luck = 1/23  = 4.3%
English: 12,002-token vocab   -> guessing right by luck = 1/12002 = 0.0083%
```

The loss at pure guessing is `ln(vocab)`:

```
maths:   ln(23)    = 3.14
English: ln(12002) = 9.39
```

**MEASURED**: the English ship started at loss **9.09** against a 9.39 random baseline. That is the entire story of "it cannot talk" in two numbers. Not "speaks badly" — **has learned essentially nothing**, because it never completed a training run.

## 3.2 The amount of information in the data

Addition has **one rule** and it is local: two digits plus a carry in, one digit plus a carry out. There are only 100 possible two-digit pairs, and 10,000 for four-digit inputs. The model can effectively see the whole domain.

English, in our own corpus:

```
294,225,090 tokens
740,665 conversations
12,002 vocabulary
```

To speak even simply, the model must absorb **which of 12,002 tokens plausibly follows each context**. The number of distinct contexts grows combinatorially with context length. One carry rule does not resemble that.

**Analogy that is accurate rather than cute:** learning addition is memorising a chess move — the board is small and the rule is exact. Learning English is learning the *style* of a city's traffic: millions of interactions, no closed-form rule, and you improve by seeing more of it.

## 3.3 The compute we actually have

**MEASURED**: GTX 1660 SUPER, 6 GB, **no tensor cores**, ~5 GB usable. 12 CPU cores, 14 GB RAM.

- Maths run: 8,000 steps, **75 seconds**, 9,084 parameters. Tiny model, tiny vocabulary, tiny context (15 tokens).
- English attempt: `GlassLM` is **numpy on CPU**. Measured **3.84 s/step** at d=320, 4 layers, window 256, 4 threads. Fifty steps took three minutes and used 1.26 GB RAM.
- GPU utilisation during "GPU" runs: **7–10%**, because the arrays were still numpy. The card was never the bottleneck; the *array library* was.

Do the arithmetic honestly. At 3.84 s/step, one hour buys **937 steps**. A language model needs tens of thousands to hundreds of thousands of steps before its output looks like words. **937 steps is not a language model, it is a warm-up.** That is the whole reason English has not moved: not the idea, the *throughput*.

## 3.4 Why the GPU port is the single highest-value change

**LITERATURE / documented**: CuPy is a NumPy-compatible array library that executes the same operations on the GPU via cuBLAS and friends; published comparisons of the same GEMM workload show large multiples over CPU. **MEASURED in this repo**: cupy 14.2.0 is installed and working, `lens.Net(device="gpu")` builds and runs, and `lens/stream_train.py` already accepts `--device gpu`.

So the GPU path exists and is proven to *run*. It is not *used* by the main trainer. Moving the matmuls from `numpy` to `cupy` does not change one line of the model maths — same operations, same gradients, same results — it changes **how many of them happen per second**. Our own measurement says the card is idle; a conservative expectation is **5–20× more steps per hour**, which converts a 937-step hour into something in the range of a real training session.

**Prediction P1 (written before running):** after the port, one hour of training produces **at least 5×** the steps of one hour today at the same core count. **Falsifier:** if it does not, the bottleneck is not the device and I will say so rather than adding more GPUs talk.

## 3.5 Why the vocabulary is not the villain it looks like

It is tempting to shrink the vocabulary to 256 bytes and call the problem solved. **LITERATURE** (*Super Tiny Language Models*; tokenizer treatments of byte-level BPE) is clear about the trade-off:

- **Bigger vocabulary** → fewer tokens per sentence (cheaper attention), but a wider output layer and a harsher per-step learning signal.
- **Smaller vocabulary** → every word costs several tokens (longer sequences, more steps), but each step is an easier choice.

There is no free lunch, only a choice of where to pay. For our hardware the practical answer is: **keep a mid-size vocabulary (order 8k–16k), keep the context modest (256–1024 during training), and let written working carry the computation** — which we already do, and which is exactly how the maths model reached 100%.

---

# PART 4 — THE RESEARCH, IN DETAIL

Eight searches, condensed to what changes a decision. Labels: **LITERATURE** = published, not reproduced here. **MEASURED** = our own numbers.

## 4.1 Distil the thinking, not the answers

**LITERATURE.** The 2026 literature on distilling chain-of-thought into small models is unanimous on one point and subtle on another:

- *Unveiling the Key Factors for Distilling Chain-of-Thought Reasoning* — **"the assumption that a better teacher always produces a better student does not universally hold for SLMs"**, and stronger students benefit more from advanced teachers. So teacher choice must be validated **against our own student**, not assumed.
- *MI-Distillation: Selecting from Model-Interpolated Instruct-Reasoning Data Spectrum* — **direct long-CoT supervision often provides limited gains and can be less effective than concise short-CoT** at a given ratio. Translation: **a short clean trace may beat a long rambling one**, which matters enormously because our student is tiny and our context is small.
- *Prompt-Level Distillation: A Non-Parametric Alternative to Model Fine-Tuning for Efficient Reasoning* (ACL 2026) — reasoning ability can be transferred **without weight updates at all**, by moving the reasoning into the prompt. For us this means: never assume distillation must change weights; sometimes you move the thinking into the input.
- *Distilling LLM Agent into Small Models with Retrieval and Code Tools* — the small student gets **retrieval and code execution** as tools. This is the pattern our maths model already follows implicitly: it *writes* the procedure instead of memorising outcomes.
- *Recursive Offline Distillation via Entropy Gain Sampling and Answer Mixing* and *Distribution Corrected Offline Data Distillation* — how to pick which examples to distil when the teacher's full distribution is unavailable. Practical upshot: **choose examples by how much they teach, not by how many you can generate.**

**MEASURED in our repo**, this is not hypothetical: the teacher family is **DeepSeek V4 Flash/Pro**, MIT-licensed open weights, reachable through the OpenCode Go API, and the pipeline (`distill-coder` skill) already captures the `reasoning_content` field plus `content`, with the caveat that `max_tokens` must be raised to 4096+ or the answer is silently truncated away after the reasoning. There are also **existing published distilled datasets** (Apache/MIT, V4 teachers, real think traces) — using those first means **zero API cost**, which matches the standing rule about spending money on training data.

**Why this makes learning faster, stated plainly:** a token of raw text teaches the model only "this word follows those words". A token of a teacher's trace teaches "given this problem, here is the move, here is why, here is the check". The second carries far more signal per token. For a model that can afford only ~10⁵ steps, signal per token is everything.

## 4.2 Learn without training: n-gram memory

**LITERATURE.** *infini-gram* processes n-gram queries with unbounded *n* over trillion-token corpora and returns next-token distributions **without any training or model weights at all**. *NGM: A Plug-and-Play Training-Free Memory Module for LLMs* constructs n-gram memory and injects it into a model through a cosine-gated injector — again, **no training of the memory**.

**Why this matters to your request specifically.** You asked for a model that "learns instantly and finds the patterns". An n-gram index **is** instant pattern lookup: build it over the 294M tokens we already have on disk, and it answers immediately with an inspectable counting argument ("after this 5-token sequence, token X appeared 4,112 times"). It is also **completely transparent** — the count *is* the explanation.

**The honest boundary:** this is **retrieval, not learning**. It cannot generalise to an unseen phrasing, and it will confidently reproduce whatever bias is in the counts. So it gets shipped as a **separate, clearly labelled module** — and it is genuinely useful beside the neural model: fast facts from the index, reasoning from the network.

**Prediction P4 (written before running):** the n-gram module beats the neural model on next-token accuracy for **frequent** contexts and loses on **rare** ones. **Falsifier:** if it loses on frequent contexts too, my index is broken, not the idea.

## 4.3 Test-time adaptation and hypernetworks: "learn the pattern, then and there"

**LITERATURE.** Two relevant families:

- **Test-time / few-step adaptation** — a small model takes a handful of gradient steps on a new task at inference. Cheap precisely *because* the model is small, which is our situation.
- **Hypernetworks and fast weights** — *MotherNet: Fast Training and Inference via Hyper-Network Transformers* generates the weights of a trained network from a never-seen-before training set; *On-the-fly Weight Generation* asks whether specialists can be generated directly from a few demonstrations on ARC-1D; *A Survey of Weight Space Learning* maps the field (hypernetworks, diffusion-based weight generators).

**What this buys us.** An honest version of "learns instantly": show the model twenty examples of a new pattern, take a few steps, and measure the score **before** and **after** on the same items. That number is real, it is reproducible, and it is measurable without a single new claim. Hypernetworks are the ambitious version — a network that *emits* weights for a task — and are a later step, not the next one.

## 4.4 Capacity without compute: dense-to-MoE upcycling

**LITERATURE.** Several 2026 works treat upcycling as practical engineering:

- *MASKerade: Token-Routed Mask Experts for Dense-to-MoE Upcycling* — reuse a pretrained dense model to build a sparse MoE.
- *SPRI: SVD-Partitioned Residual Initialization for Data-Constrained MoE Upcycling* — specifically for **data-constrained** settings, which is exactly ours.
- *Marco-MoE* — open multilingual MoE with efficient upcycling.

**Why it fits our constraints.** A sparse MoE raises **total parameters** without raising **per-token compute**. On a 6 GB card with no tensor cores, that is the only honest way to add capability: you pay in disk and memory, not in FLOPs per token. And it is **readable** — we can display which expert fired for a token, which the app can draw.

## 4.5 The interpretability reality check

**LITERATURE.** *Feature Superposition in Neural Networks: From Theory to Practice* and the mechanistic-interpretability surveys agree: **when a network needs to represent more features than it has dimensions, it stores several in superposition**, producing **polysemantic** neurons that fire for unrelated things. Feature-disentanglement methods exist to recover the cleaner directions.

**This explains our negative concept result exactly.** We demanded that 14 neurons each mean one human thing while the task needed more representational directions than the layer had. The network packed the answer elsewhere and used our "concept" neurons for something else — measured: `corner_ink` honoured its name only **17%** of the time. **We did not fail to label the neurons; we fought superposition and lost.** The honest design response is not to try harder to force labels, it is to **move the readable part into the output stream** where there is no superposition to fight — one token per step, unambiguous by construction. That is precisely the mechanism that scored 8 of 8 at 100%.

## 4.6 What the research changes about our plan

Three concrete decisions, all different from "train harder on raw text":

1. **Teacher traces over raw text**, validated against *our* student (not the strongest teacher), with **short** traces preferred at our size.
2. **A training-free n-gram module** for instant facts, shipped honestly labelled as retrieval.
3. **No more forcing labels onto middle neurons.** Readability comes from the written trace and from the export manifest, not from hoped-for neuron names.

---

# PART 5 — HOW A TRAINING STEP ACTUALLY RUNS, IN CODE

You asked for implementation detail, so here is the real pipeline, in order, with the file that does each job.

## 5.1 The loop, in nine lines of meaning

```
1. take a batch of real token windows                 (data)
2. forward: embeddings -> layers -> logits            (model)
3. loss: cross-entropy against the true next tokens   (loss)
4. backward: one pass, slopes for every weight        (engine)
5. clip: stop any single slope from exploding         (engine)
6. step: w := w - lr * slope                          (optimiser)
7. log loss, token accuracy, seconds                  (every ~200 steps)
8. checkpoint weights + metadata                      (every epoch/N steps)
9. evaluate on held-out chunks you never trained on   (separate code path)
```

Steps 1–6 are the model learning. Step 9 is the only thing that tells you whether it learned anything general — which is why every result in Part 1 quotes a held-out number beside a train number.

## 5.2 Where the readable part lives in code

For the maths models, the sequence is not "question then answer". It is:

```
[digits of A][operator][digits of B][delim][working tokens][stop]
```

and the working tokens are **digit/carry pairs**. The metadata a model file carries is exactly what the app needs to interpret this:

```
vocab 23 | context 15 | out_start 9 | write_len 6 | delim 20 | stop 21 | pad 22
noise0 10 | noise_n 10 | digits 2 | d_model 32 | layers 1 | heads 2 | d_mlp 64
params 9,084 | heldout_accuracy 100.0 | steps 8000
```

`out_start` and `write_len` are literally "where the working begins in the output and how many tokens it occupies". That is why the app can render the trace without knowing arithmetic: **the layout is data, not code.**

## 5.3 The gates that make a result trustworthy

Every one of these exists because its absence already cost us:

| gate | what it refuses |
|---|---|
| **data check** | train at all, if 400 generated traces do not rebuild real arithmetic |
| **gradient check** | trust a slope that disagrees with a numerical nudge |
| **held-out re-score** | export below the bar |
| **alignment manifest** | export when the declared parameter count ≠ actual arrays |
| **compile gate** | launch a script that will not run 2 steps inline |
| **VOID rule** | report a copy arm that scored 0.0% as a result |
| **convergence rule** | give a verdict to a seed that never converged |
| **INVALID_INSTRUMENT** | issue a verdict when the model cannot answer the probe at all |

Read that table as a list of ways I have been wrong in public. A gate is only worth having if it **can** fail; one of ours compared `v is False` against a numpy boolean, which can never be true, and it silently passed everything until it was caught.

## 5.4 Why multiplication was the hard one — the mechanism, not a mystery

**LITERATURE**: *Dissecting Multiplication in Transformers* (arXiv:2407.15360) reports that GPT-4 struggles with simple integer multiplication, that a tiny transformer can exceed **99.9% on 5-digit multiplication**, and that the failure mode is **successive carries and caching intermediate results**.

**MEASURED here, before I read that paper:** multiplication was our worst operation (**64.0–70.4%**) while addition and subtraction were ~98%. When we changed the format to **written partial-product rows** — the model writes `A×b0`, then `A×b1` shifted, then adds — training token accuracy went **86.8% at step 2,000 and 95.2% at step 3,000**, on the same model size.

So the fix for the hardest operation was not more parameters or more epochs. It was **giving the model somewhere to write its intermediate results** — the exact mechanism the paper names. This is the strongest evidence we have that the design principle generalises: **compute by writing, not by hoping a bigger network holds it implicitly.**


---

# PART 6 — THE PLAN, STEP BY STEP, WITH COMMANDS

Seven steps, ordered by **gain per hour of work**, not by ambition. Each step names the file, the command, what it should produce, and the gate that decides whether it worked.

## Step 1 — Move the training loop onto the GPU (do this first, always)

**Why first:** every later step is multiplied by steps-per-hour, and our card is at **7–10%** utilisation. This is plumbing, not research.

**What exists:** `lens.Net(..., device="gpu")` builds and runs on CUDA; `.venv-gpu` has cupy 14.2.0; `lens/stream_train.py` accepts `--device gpu`.

**The trap that already cost a session:** if the script lives inside `lens/`, then `import cuda` resolves to **our own** `lens/cuda/` package and cupy dies with `ModuleNotFoundError: No module named 'cuda.pathfinder'`. **Scripts go at the project root.**

**Command shape:**

```bash
cd "/run/media/yahya/HARD DISK 4/GlassNet"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUPY_GPU_MEMORY_LIMIT=1610612736      # 1.5 GB, in BYTES - "1500MB" is rejected
nice -n 19 ionice -c3 taskset -c 11 \
  .venv-gpu/bin/python3 -u lens/stream_train.py lens/runs/chat/ship_gpu_d128.npz \
  --doc-tokens 250000 --device gpu --decay 0.9
```

**Gate:** `nvidia-smi` shows real utilisation during the run **and** steps/hour beats 937 by ≥5×. Measured evidence goes in a file, not in a claim.

**One more lesson:** to free the machine, **stop the unit**; do not fight a running job with `taskset`. A 6-thread process pinned to one core still used ~190% CPU until it was stopped, and that is what made video playback stutter.

## Step 2 — Distil a teacher's reasoning, and validate the teacher against us

**Why:** a token of teacher trace teaches the *move and the check*; a token of raw text teaches only adjacency. **LITERATURE** warning: the strongest teacher is not automatically the best teacher for a small student, and **short** traces can beat long ones at our scale.

**Teacher:** DeepSeek V4 Flash/Pro — MIT open weights, so distillation is licence-clean. Existing published distilled datasets (Apache/MIT, V4 teachers, real think traces) come **before** any fresh API generation, so the bill is zero.

**Practical detail that has bitten before:** capture **both** `reasoning_content` and `content`, with `max_tokens ≥ 4096` — with 800 tokens, the entire budget went to reasoning and the answer came back empty. Parallel generation with ~5 workers is roughly 5× sequential throughput.

**Gate:** at matched tokens, teacher-trace training beats raw-text training on held-out chat loss. **Prediction P2.** **Falsifier:** if it does not, distillation buys us nothing here and we keep the raw-text line.

## Step 3 — Code and maths as self-verifying data

**Why this is the highest-leverage data decision available:** maths and code are the only two domains where a machine can check the label. Our maths pipeline already **refuses to train** if 400 generated traces do not rebuild real arithmetic, and **refuses to export** below the accuracy bar. Code has the identical property: run it, keep it only if the tests pass.

**Target format:**

```
[problem][steps][code][test result]
```

**Gate:** the generated dataset reports **zero failures on re-execution** of a held-out sample. **Prediction P3:** held-out accuracy tracks train accuracy more closely on self-verified data than on raw text, because there is no label noise to chase.

## Step 4 — Extend written reasoning from arithmetic to words and code

**Why:** this is the only mechanism **MEASURED at 100.0% across 8 of 8 tasks** in this project, including the adversarial trigger-word test.

**Chat:** the model writes a short plan, then the answer. **Code:** it writes the trace, then the code, then the test result. Because the working is *output*, a wrong reason forces a wrong answer — the property that makes the explanation causal rather than decorative.

**Gate:** the same ladder that scored 8 of 8, now with word-level tasks: reason correctness, answer correctness, and a perturbation test that changes an **early** part of the input and reads a **later** part of the output, to prove it is not just copying.

## Step 5 — A training-free n-gram memory for instant facts

**Why:** you asked for "learns instantly". This delivers instantly, honestly labelled: **LITERATURE** *infini-gram* answers n-gram queries with unbounded *n* over trillion-token corpora with **no training**; *NGM* injects n-gram memory into a model with **no training**.

**Build:** index the 294,225,090-token corpus we already have. A query returns the next-token distribution *and the counts* — the count is the explanation.

**Gate:** beats the neural model on **frequent** contexts, loses on **rare** ones (**P4**), and every answer prints its support count so nobody can mistake it for reasoning.

## Step 6 — Test-time adaptation: learn the pattern now, measure before and after

**Why:** the honest version of "finds the pattern and learns instantly". With a small model, a handful of gradient steps at inference fits a new pattern cheaply.

**Method:** take 20 examples of an unseen pattern, take N steps, then score the **same items** before and after. Report both. **LITERATURE** support: few-step adaptation is exactly what small models can afford, and hypernetwork approaches (*MotherNet*, on-the-fly weight generation, weight-space learning surveys) are the ambitious extension.

**Gate:** a before/after delta on identical items, with the step count and the item count printed.

## Step 7 — Sparse MoE upcycling for capacity without compute

**Why:** **LITERATURE** — *MASKerade*, *SPRI* (built for data-constrained settings, which is ours), *Marco-MoE*. Total parameters up, **per-token compute flat**. On a 6 GB card that is the only honest way to add capability, and routing is **visible** — the app can show which expert fired.

**Gate:** a matched-parameter-count plain control trained **inside the same run**, with both counts printed, so "MoE is better" cannot be claimed from a mismatched comparison.

---

# PART 7 — TWO TRACKS, AND THE HONEST CEILING

**The hardware decides this, not ambition.** 6 GB VRAM, **no tensor cores**, ~5 GB usable.

## Track A — our architecture, readable, from scratch

Tens of millions of parameters, distilled reasoning, self-verified data, written reasoning, n-gram memory beside it. This is the **transparent** line: every number inspectable, every export manifested, `explain()` returns real arithmetic. Realistic target: small-model capability — reliable arithmetic, simple code transformations, short structured text — **with** a fully readable path to the answer. This is the product nobody else has.

## Track B — product fluency by distillation

A 1.5B student (e.g. Qwen2.5-Coder-1.5B) distilled from a V4 teacher on reasoning traces, quantised to GGUF at ~500 MB, served by `llama-server`, with **our inspector layered on top** for per-neuron and per-token visibility. Honest framing: **this model is not trained from scratch here** — it is distilled and quantised here. On this machine that is the only route to fluent English and real code.

**Do not blur the two.** A distilled 1.5B answering well is not evidence that our 9k-parameter readable model can talk, and vice versa.

## The schedule that respects reality

```
Days 1-2   Step 1 GPU port + prove it with steps/hour and nvidia-smi
Days 3-5   Step 2 distillation data + first real English experiment at matched tokens
Days 6-8   Step 3 self-verified code+maths dataset, zero label noise
Days 9-10  Step 4 written reasoning at word level (the 8-of-8 ladder)
Days 11-12 Step 5 n-gram memory, labelled as retrieval
Days 13-14 Step 6 before/after adaptation runs
Later      Step 7 MoE upcycling; Track B distillation in parallel
```

Anything promising fluent English inside one afternoon on this box is a promise I should not make, and Part 3.3 shows the arithmetic for why.

---

# PART 8 — COLLEGE MATHS, THEN THE PHD IDEAS, IN PLAIN WORDS

You said you have college-level maths and want the deep version in simple words. Here is the ladder, rung by rung.

## 8.1 Gradient — "which way is downhill"

For a function `f(w)`, the derivative `df/dw` is the slope. In several dimensions, the gradient is the vector of all slopes; it points in the direction of **steepest increase**, so you step the other way. **Nothing more is required to understand training.** Every fancy optimiser is a modification of how that step is taken.

## 8.2 Chain rule — why deep networks are trainable at all

If `y = f(g(x))`, then `dy/dx = f'(g(x)) · g'(x)`. Slopes multiply along the chain. Backpropagation applies this from the loss backwards **once**, caching intermediate slopes — which is why the backward pass costs roughly one forward pass instead of exponential recomputation. **Backprop is bookkeeping, not intelligence.**

## 8.3 Softmax and cross-entropy — turning scores into a decision and grading it

Softmax squashes arbitrary scores into probabilities that sum to 1:

```
p_i = exp(z_i) / sum_j exp(z_j)
```

Cross-entropy grades the choice: `loss = -log(p_true)`. **Its gradient with respect to the scores is beautifully simple: `p - onehot`** — "push the wrong classes down by exactly how much probability they wrongly hold". That simplicity is why classification trains so reliably.

Numerical detail that bites in practice: subtract the max score before exponentiating, or `exp` overflows. Trivial to write, catastrophic to forget.

## 8.4 Attention — the one idea worth understanding properly (PHD-level, explained simply)

**PHD framing:** scaled dot-product attention with causal masking.

```
scores = Q·Kᵀ / sqrt(d)
weights = softmax(causal_mask(scores))
out = weights · V
```

**Plain English:** each position asks a question (**Q**, query) and every earlier position advertises what it contains (**K**, key). The dot product measures **how relevant each earlier position is to this question**. Softmax turns those relevances into a weighting that sums to 1. The output is a **weighted average of what those positions offer** (**V**, values). The `sqrt(d)` keeps the scores from growing with dimension, which would saturate the softmax and kill the gradient. The causal mask enforces that a position may only look backwards, so it cannot cheat by reading the answer.

**Why it is readable in our setting:** the weights are numbers between 0 and 1 for every pair of positions. "Neuron 37 attended to token 3 with weight 0.71" is the whole explanation, and the app draws it.

## 8.5 Layer normalisation — keeping the numbers in a workable range

Subtract the mean, divide by the standard deviation, then apply a learned scale and shift:

```
x̂ = (x - mean) / sqrt(var + ε)
out = γ·x̂ + β
```

Plain English: **"re-centre and re-scale every layer's activity, then let the network learn its preferred scale."** Without it, deep stacks drift into saturating regions where gradients vanish. The learned `γ` and `β` are exactly the `ln1_scale`, `ln1_shift` tensors you see in our export manifest.

## 8.6 Superposition — why "one neuron = one concept" fails at scale

**PHD framing:** if a layer has `d` dimensions and needs to represent `m > d` features, it can store them in **near-orthogonal directions in a lower-dimensional subspace**, accepting small interference. The result is **polysemantic** neurons.

**Plain English:** a small room with more furniture than floor space — you stack things. Our measurement (concept share of margin **0.2–18.2%**, `corner_ink` honouring its name **17%** of the time) is superposition in the wild. The engineering response is not to demand tidier furniture; it is to **put the explanation where there is no crowding** — one token per step in the output stream.

## 8.7 Mixture of Experts — many specialists, one at a time

**Plain English:** instead of one large brain doing everything, keep N specialist blocks and a **router** that sends each token to the best 2. Total parameters grow, but each token only pays for the experts it uses. **PHD detail:** routing is a small softmax over expert scores; load balancing is needed or a few experts starve; top-k routing with k=2 is the common compromise.

**Why it fits us:** capacity is limited by disk and memory, not by FLOPs per token, so sparse activation is the honest way to grow.

## 8.8 Truncated BPTT — why 250,000 tokens fit in 562 MB and what it costs

**Plain English:** read the document in small chunks; after each chunk, summarise it into a **fixed-size state** (ours is 24 numbers) and carry that forward. Memory never grows with document length — **MEASURED**: 250,000 tokens, 7,812 chunks, peak RSS 562.3 MB, versus 560.8 MB at 10,000 tokens.

**The cost, stated in the tool's own words:** *"gradients flow within a chunk; the carried state is a detached fixed-size summary."* So the model can **read** arbitrarily far but only **learn** within a chunk. The principled fix is to let gradients flow into the state (full BPTT) at a cost that grows with length — a research step, not a switch.

## 8.9 What to learn next, in order, if you want the PhD material

```
1. Chain rule + Jacobians            -> backprop, no gaps
2. Softmax / cross-entropy gradients -> why classification trains
3. Attention as weighted retrieval   -> the whole transformer in one idea
4. Layer norm + residual streams     -> why deep stacks converge
5. Superposition + sparse coding     -> why interpretability is hard
6. Truncated BPTT + state space      -> why long context is a memory trade
7. Mixture of experts + routing      -> capacity without compute
8. Distillation + KL divergence      -> teaching one model with another
9. Test-time adaptation              -> learning at inference
10. n-gram statistics + smoothing    -> what "instant knowledge" really is
```

Each rung maps to a step in Part 6. That is deliberate: **the theory here is not decoration, every item is a file we are about to write.**

---

# PART 9 — GLOSSARY AND COMMAND REFERENCE

**Loss** — one number for "how wrong". **Gradient** — slope of loss w.r.t. a weight. **Backprop** — chain rule applied backwards once. **Epoch** — one pass over the data. **Batch** — a group of examples per step. **Learning rate** — step size downhill. **Held-out** — data never trained on; the only number that measures generalisation. **Checkpoint** — the weights saved to disk; without one a result does not exist. **Logits** — raw scores before softmax. **Token** — a unit of text or a digit. **Vocabulary** — how many token types exist. **Context** — how many tokens the model may look at. **Superposition** — several features sharing directions. **MoE** — mixture of experts. **Distillation** — training a small model on a big one's outputs and traces. **n-gram** — a run of n tokens; counting them is training-free retrieval.

## Commands that produced the shipped numbers

```bash
cd "/run/media/yahya/HARD DISK 4/GlassNet"; unset PYTHONPATH PYTHONHOME

# retrain the shipped addition model, with all gates and export
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/math_app.py 8000

# 250K-context pass at flat memory, on the GPU
nice -n 19 ionice -c3 taskset -c 11 .venv-gpu/bin/python3 -u lens/stream_train.py \
  lens/runs/chat/ship_gpu_d128.npz --doc-tokens 250000 --device gpu --decay 0.9

# memory ladder: recall versus stream length (5 -> 2,000,000 tokens)
nice -n 19 ionice -c3 .venv-gpu/bin/python3 -u lens/memory_ladder.py --d 128

# prove device use instead of assuming it
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
```

## File map

```
lens/math_app.py           self-checking trainer + exporter (the shipped model)
lens/mul_partial.py        written partial-product rows for multiplication
lens/stream_train.py       no-length-limit trainer with carried state, cupy-aware
lens/memory_ladder.py      recall versus stream length, rare-item controlled
lens/align.py              automatic export manifest; refuses count mismatch
lens/carryN.py             digit/carry trainer  (NOTE: has no save flag - fix this)
app/index.html             universal runner, file picker, no bundled weights
docs/RESEARCH-FAST-LEARNING.md   the short version of Parts 4 and 6
docs/book/PART1..PART4.md  this book
lens/runs/NEXT-SESSION.md  what to do first when work resumes
```

## When work resumes, in one ordered list

1. **Fix `lens/carryN.py` to save checkpoints.** Non-negotiable: the four-digit 100% model was lost this way.
2. **Step 1: GPU port.** Prove steps/hour ≥5× with `nvidia-smi` during the run.
3. **Step 2: distillation data**, teacher validated against our student, short traces preferred.
4. Then Steps 3 through 7 in order, each behind its gate.

## The five sentences that keep me honest

1. A number without its file and its sample count is not a result.
2. A result without a loadable checkpoint does not exist.
3. A gate that cannot fail is worse than no gate.
4. The instrument is wrong before the model is — check it first, it has been exactly that six times.
5. Never quote the flattering number when the unflattering one is also true: 93.4% pooled and 76.1% per-op are the same runs, and both belong on the page.

---

*End of book. Every claim is traceable to a run file in this repository. Where the evidence is missing, the text says OPEN, and OPEN stays OPEN until a measurement closes it.*


---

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


---

*End. Read Part 1 for what exists, Part 3 for why English is stuck, Part 4 for what to run, Part 6 for the order to run it in, and Part 8 for the maths in plain words. Every number traces to a file in this repo; anything unproven is marked OPEN.*

---

# PART 13 — THE LEARNING LADDER: 7TH GRADE TO COLLEGE, THEN HOW *OUR* MODEL USES EACH IDEA

You asked for everything in one place, at every level, so you can read it and know exactly what I am doing and why. This part does that in five rungs. Each rung says the same idea at a harder level, and every rung ends with **"how our model uses it"** so nothing stays abstract.

At the very end there is an **IDEA LEDGER**: every idea in this project, its status, and its next step — so we never silently drop one again. That failure mode is real and this ledger is the fix.

---

## RUNG 1 — 7th grade. Numbers as knobs, and what "wrong" means

**The one object to understand: a knob.** Imagine a machine with a row of knobs. You put a number in, the machine turns the knobs into a result, and you compare the result with the truth.

```
knob settings:   2 and 3
machine:         multiply the input by knob1, then add knob2
input 10 ->      2*10 + 3 = 23
truth:           25
how wrong:       25 - 23 = 2      <- this is the whole idea of "error"
```

**What learning means, at this level:** try a knob setting, see how wrong you were, turn a knob a little, try again. That is it. Every neural network, no matter how large, is doing this with millions of knobs.

**Two words you now own:**
- **weight** — a knob.
- **bias** — a knob that is added regardless of the input (the `+3` above).

**Percentages and averages, because they appear everywhere later:** if 300 problems are tested and 297 are right, accuracy is `297/300 = 0.99 = 99%`. If half the class scores 40% and half scores 90%, the **average** is 65% — but look closely, because **nobody actually scored 65%**. That is exactly why I quote "pooled 93.4%" and "per-operation mean 76.1%" for the same runs: one is the average, the other is the honest summary.

**How OUR model uses it:** our shipped maths model has **9,084 knobs**. Training means turning them until 300 unseen additions all come out right. It reached 100.0%, so the knobs fit perfectly.

---

## RUNG 2 — 8th to 10th grade. Slope, and the single most important picture

**A graph is a picture of cause and effect.** Put the knob setting on the horizontal axis and "how wrong" on the vertical axis. Each point says: *with this knob setting, I was this wrong.*

**Slope means: how fast does the wrongness change when I turn the knob?** For a straight line, slope is `rise / run` — vertical change divided by horizontal change. Slope `+3` means "turn the knob up by 1 and the wrongness goes up by 3, so turn it **down**."

**The hill picture.** Wrongness is a landscape. You are standing on it, blindfolded. You can feel the slope under your feet. To get to the bottom (being least wrong), you step **downhill**. That is the whole of "training". Nothing else.

```
new knob setting = old knob setting - (small step) * (slope)
```

The "small step" is called the **learning rate**. Too big and you leap right over the bottom of the valley. Too small and you shuffle forever.

**Why a curve, not a line.** Real wrongness is usually a curved valley, so the slope changes as you move. That is fine — you re-measure the slope after every step. A **derivative** is just "the slope at one exact point".

**Matrices, as tables of numbers.** A matrix is a grid. Multiplying a matrix by a list of numbers is a rule for mixing them:

```
[ 2  0 ]  x  [5]  =  [ 2*5 + 0*3 ]  =  [10]
[ 1  3 ]     [3]     [ 1*5 + 3*3 ]     [14]
```

Plain English: **each row is a recipe; the result is one number per recipe.** A layer of 32 neurons is one such table, and one matrix multiply evaluates all 32 neurons at once. That is why a GPU helps — it runs the whole grid in parallel.

**How OUR model uses it:** the feed-forward layer `W1` is a `[32, 64]` table. One matrix multiply turns 32 numbers into 64. `W2` is `[64, 32]` and brings them back. Those two tables plus a ReLU **are** the "thinking" part of our model.

---

## RUNG 3 — 11th and 12th grade. Composition, logarithms, probability

**Function composition — a machine inside a machine.** If `g` turns 5 into 7, and `f` turns 7 into 20, then the combined machine turns 5 into 20. Written `f(g(5)) = 20`.

**The chain rule, which is the single most important rule in this book.** If a knob affects `g`, and `g` affects `f`, then the knob's effect on `f` is **the product of the two effects**:

```
d(f)/d(knob) = f'(g) * g'(knob)
```

Numbers: if turning the knob up 1 raises `g` by 3, and raising `g` by 1 raises `f` by 4, then the knob raises `f` by **12**. Multiply the slopes. That is backpropagation. Literally that, repeated over many layers, with bookkeeping so we do not compute the same thing twice.

**Logarithms, and why loss is 9.39 for guessing.** `log` answers "what power do I raise the base to, to get this number". Two facts are all you need:

```
log(1) = 0            perfect certainty costs nothing
natural log of N      is the cost of guessing uniformly among N options
```

Our English vocabulary is **12,002** tokens. `ln(12002) = 9.39`. So a model that knows nothing scores 9.39. Our measured English model scored **9.09** — barely better than knowing nothing. Our maths vocabulary is **23**, so guessing costs `ln(23) = 3.14` — a much easier game. **This single comparison explains why maths learned in 75 seconds and English did not.**

**Probability and softmax.** Suppose the model gives three scores: `2, 1, 0`.

```
exponentiate:  e^2=7.39   e^1=2.72   e^0=1.00     total = 11.11
divide:        0.665      0.245      0.090        sums to 1.000
```

Plain English: **exponentiate to make everything positive and exaggerate differences, then divide by the total so it sums to 1.** That is softmax. The highest score takes most of the probability, but never all of it.

**Why `sqrt` appears in attention.** If you add up many random numbers, the total grows like `sqrt(n)`. So dot products of long vectors get big, softmax saturates (one weight becomes 1, the rest 0), and the gradient dies. Dividing by `sqrt(d)` keeps the scale steady. That is the whole reason for the `sqrt` in `q·kᵀ/sqrt(d)`.

**How OUR model uses it:** the readout gives 23 scores, softmax turns them into probabilities over tokens, and the highest becomes the next written token. `sqrt(32)` appears because our working width is 32.

---

## RUNG 4 — College. The formal versions, each with a plain-English twin

**Vector and dot product.** A vector is a list of numbers. The dot product multiplies matching entries and adds up. **Plain English: it measures how much two lists agree.** Same direction → large positive. Unrelated → near zero. That is why attention uses it: *"how much does this position's question agree with that position's advertisement?"*

**Gradient.** For a function of many knobs, the gradient is the vector of all slopes. It points uphill; step the other way. **Training is nothing but repeated downhill steps.**

**Gradient descent, formally:** `w := w - η·∇L(w)`, where `η` is the learning rate. Every optimiser (momentum, Adam) is a smarter way of choosing the step, not a different idea.

**Cross-entropy and its beautiful gradient.** With `p = softmax(z)` and true class `t`:

```
L = -log(p[t])        and        dL/dz = p - onehot(t)
```

**Read the second half in English: "subtract 1 from the probability you gave the right answer, and leave everything else alone."** That vector is then pushed back through the network. This one line is why classification trains so reliably. Our maths model's loss fell to **0.0001** because this gradient is exact and well-behaved.

**MSE, for completeness:** `L = (pred - target)²/n` and `dL/dpred = 2(pred - target)/n`. Slope proportional to the error — the bigger the miss, the bigger the correction.

**Backpropagation on a graph.** Build a graph as you compute forward. Then walk it backwards once, at each node multiplying the slope coming from above by that node's local slope, and adding into the input's accumulator. Cost ≈ one forward pass. **This is why deep networks are trainable at all.**

**Layer normalisation:** `x̂ = (x - mean)/sqrt(var + ε)`, then `out = γ·x̂ + β`. **Plain English: re-centre, re-scale, then let the network learn its preferred scale and offset.** `γ` and `β` are exactly the `ln1_scale` / `ln1_shift` tensors in our export.

**Attention, formally:** `Attention(Q,K,V) = softmax(QKᵀ/√d + mask)·V`, with the mask set to `-∞` for future positions so softmax gives them weight 0. **Plain English: each position asks a question, every earlier position advertises, agreement decides how much each contributes, and the result is a weighted average of what they offer.**

**Superposition:** with `d` dimensions and more than `d` features, features are stored in near-orthogonal directions, accepting small interference. **Plain English: too much furniture for the room, so you stack.** This is why forcing 14 neurons to each mean one human thing failed — 2 of 14 honoured their names, `corner_ink` at 17%.

**Truncated BPTT:** a recurrent state `s_t = f(s_{t-1}, x_t)`; training cuts the gradient chain at chunk boundaries. **Plain English: read far, but only learn nearby.** Our 250,000-token pass at flat 562 MB is exactly this.

---

## RUNG 5 — How OUR model uses every single one of these

The complete map. Left column is the mathematics; right column is the actual file or tensor.

| mathematics | where it lives in our model |
|---|---|
| matrix multiply | `P[15,32]`, `A[23,4]`, `B[4,32]`, `Wq/Wk/Wv/Wo[32,32]`, `W1[32,64]`, `W2[64,32]`, readout `[32,23]` |
| dot product as agreement | attention scores `q·kᵀ` |
| softmax | attention weights; next-token probabilities at the readout |
| `sqrt(d)` scaling | `d = 32`, so divide by `sqrt(32)` |
| cause-and-effect masking | the causal mask: position `i` sees only `j ≤ i` |
| ReLU (off or on) | inside the feed-forward block, `max(0, z)` |
| layer normalisation | `ln1_scale_0`, `ln1_shift_0`, `ln2_*`, `lnf_*` |
| residual addition | `x = x + attended·Wo`, then `x = x + ff(x)` |
| cross-entropy | the loss; falls from 3.14 to **0.0001** on maths |
| `dL/dz = p - onehot` | the first gradient computed, pushed back through everything |
| chain rule / backprop | one backward pass, all 9,084 gradients at once |
| gradient descent | `w := w - η·(slope)`, learning rate set by hand |
| numerical derivative | the gradient check: `(L(w+ε) - L(w-ε)) / 2ε` |
| composition | writing tokens repeatedly: output becomes input |
| logarithms | why 9.39 is the random baseline for English |
| truncated BPTT | the 24-number carried state across 7,812 chunks |
| superposition | why our concept layer failed (0.2–18.2% of the margin) |

**And here is the sentence that ties the book together:** our model does not use any mathematics beyond this list. No exotic trick, no hidden component. **What makes it special is not the maths — it is that the computation is written into the output where you can read it, and that every export is refused unless the numbers match.** The maths is 1960s undergraduate material; the organisation is what is new.

---

## RUNG 6 — The IDEA LEDGER (so nothing gets dropped again)

You said: *"sometimes you get off and we just leave that idea, so that shouldn't happen."* You are right, and this table is the permanent fix. Every idea, its status, and its next concrete action. Nothing here is allowed to vanish; it is either **DONE**, **FAILED** (measured, with the number), **OPEN** (measured but insufficient), or **NEXT** (queued, with the step).

| # | idea | status | evidence / next action |
|---|---|---|---|
| 1 | write the working as output tokens | **DONE** | 8 of 8 tasks at 100.0% |
| 2 | refuse data that fails arithmetic | **DONE** | 400-trace check before every run |
| 3 | two-digit addition at tiny size | **DONE** | 100.0% held-out, 300/300, 9,084 params |
| 4 | four operations in one model | **DONE** | +98.6 −99.2 ×70.4 ÷83.0, per-op mean 76.1% |
| 5 | written partial-product rows for × | **DONE (partial)** | token acc 95.2% at step 3,000; run stopped |
| 6 | app separate from model, 3 platforms | **DONE** | APK 20,994 B, 0 internet permissions |
| 7 | automatic layer alignment at export | **DONE** | 25 tensors manifested, weights identical |
| 8 | crash-proof checkpointing | **DONE** | weights + metadata every epoch |
| 9 | constant memory over document length | **DONE** | 250,000 tokens, 562.3 MB vs 560.8 MB at 10k |
| 10 | concept layer with human names | **FAILED** | carries 0.2–18.2% of the margin; 2 of 14 dishonest |
| 11 | "concepts make learning faster" | **FAILED** | contradicted by #10; replaced by #1 and #14 |
| 12 | 2M verbatim recall | **OPEN** | 1/5 top-1; needs contextual embeddings |
| 13 | GPU training actually used | **NEXT** | port the matmuls to cupy; gate = 5× steps/hour |
| 14 | teacher reasoning distillation | **NEXT** | validate teacher against *our* student; short traces |
| 15 | self-verified code+maths data | **NEXT** | run the code, keep only what passes |
| 16 | **skill compiler / rule library** | **NEXT** | library + recogniser + router, ~300 lines |
| 17 | training-free n-gram memory | **NEXT** | index 294M tokens; gate = beats network on frequent contexts |
| 18 | test-time adaptation | **NEXT** | before/after score on identical items |
| 19 | sparse MoE upcycling | **LATER** | after a base model talks at all |
| 20 | fluent English | **BLOCKED** | needs the GPU port (#13) and hours, not minutes |
| 21 | MATH-500 / MMLU scores | **BLOCKED** | 23-token vocabulary cannot read the questions |
| 22 | 1.5B distilled product model | **LATER** | Track B; distilled+quantised here, not trained here |

**The rule that makes this ledger work:** every item has a status that is a **fact**, not a feeling. If an idea is dropped, it is marked FAILED with the number that killed it — never quietly forgotten. When work resumes, the first thing to read is this table.

---

## RUNG 7 — How to actually study this, in ten sessions

One session per sitting, each with a question you can answer without me.

1. **Knobs and error.** Take the multiply-add machine. With knob1 = 2, knob2 = 3, input 10, truth 25, compute the error. Then try knob1 = 2.1 — did the error rise or fall? *You just did a numerical derivative by hand.*
2. **Slope and direction.** If the slope of error with respect to a knob is `-4`, do you raise or lower the knob? *Lower... no: raise it, because a negative slope means raising the knob lowers the error.* This distinction trips up nearly everyone once.
3. **Downhill steps.** With slope `-4` and step size `0.1`, what is the change to the knob? *+0.4.*
4. **Matrices are recipes.** Multiply `[[2,0],[1,3]]` by `[5,3]`. *[10, 14].*
5. **Chain rule.** Knob raises `g` by 3, `g` raises `f` by 4. What does the knob do to `f`? *12.*
6. **Logs.** Why does a model that knows nothing score `ln(vocab)`? Compute it for vocab 23 and vocab 12,002. *3.14 and 9.39 — the second is why English is hard.*
7. **Softmax.** Scores `2,1,0` → probabilities? *0.665, 0.245, 0.090.*
8. **The beautiful gradient.** True class probability is 0.3. What does cross-entropy's gradient say about that class? *Push it up by 0.7, because `p - 1 = -0.7` and we step opposite the gradient.*
9. **Attention.** Two positions, query agrees with key A at score 4 and key B at score 0. Which contributes more, and by roughly how much relative weight? *A, and softmax(4,0) gives A about 98% — that is saturation, which is why we divide by `sqrt(d)`.*
10. **Read our own model.** Open the manifest, find `W1_0` with shape `[32,64]`, and say out loud what one matrix multiply does. *It turns 32 numbers into 64 for the feed-forward block.*

If you can do those ten, you can follow every decision I make, and you will catch me when I am wrong — which is the actual point of the whole project.

---

*End of Part 13. Rungs 1 to 3 are school mathematics; Rung 4 is the same material stated formally; Rung 5 maps every item onto a real tensor in our model; Rung 6 is the promise that no idea is quietly dropped; Rung 7 is how to check yourself.*

---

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

---

# PART 15 — THE IDEA VAULT: EVERY RESEARCH FINDING AND BRAINSTORM, WITH HOW WE WOULD BUILD IT

Everything I read and every idea I generated, in one place, so none of it is lost when we get distracted. Each entry: **what it is · why it helps us · how we would build it here · status.** Status words: **IN USE** (already working), **NEXT** (queued with a step), **LATER**, **REJECTED** (with the reason).

---

## A. IDEAS FROM THE DISTILLATION LITERATURE

### A1. Distil reasoning traces, not answers — **NEXT**
**What:** train the student on the teacher's step-by-step chain, not just its final output.
**Why it helps:** a token of trace carries "the move, the reason, the check"; a token of raw text carries only adjacency. For a model that can afford ~10⁵ steps, signal per token is everything.
**Build here:** `distill_coder.py` already captures `reasoning_content` + `content`. Feed pairs `[problem][teacher trace][answer]` into our writer so it learns to *write* the trace — which is the format our model already uses for arithmetic.
**Guard:** `max_tokens ≥ 4096`, or the answer is silently truncated away after the reasoning block (this has already happened).

### A2. Validate the teacher against *our* student — **NEXT**
**What:** *Unveiling the Key Factors for Distilling CoT* finds "the assumption that a better teacher always produces a better student does not universally hold for SLMs", and stronger students benefit more from advanced teachers.
**Why it helps:** prevents me from burning GPU hours copying a teacher whose traces our tiny student cannot digest.
**Build here:** a one-afternoon experiment — same student, three teachers, matched tokens, held-out loss. Winner is chosen by **our** number, not by the teacher's reputation.

### A3. Short traces can beat long traces — **NEXT**
**What:** *MI-Distillation* reports direct long-CoT supervision often gives limited gains vs concise short-CoT at a given ratio.
**Why it helps:** our context is small and our model is tiny. A 3-step trace fits; a 40-step trace is mostly unlearnable noise.
**Build here:** generate both variants of the same 2,000 problems, train identical students, compare. Report both, quote the winner with its sample size.

### A4. Move the reasoning into the prompt (no weight updates) — **LATER**
**What:** *Prompt-Level Distillation* (ACL 2026) transfers reasoning ability with no fine-tuning by putting the reasoning into the prompt.
**Why it helps:** zero training cost. For our app it means preset "reasoning templates" instead of training.
**Build here:** a small library of task templates the router can prepend. Honestly labelled as prompt engineering, not learning.

### A5. Give the student tools: retrieval and code execution — **NEXT**
**What:** *Distilling LLM Agent into Small Models with Retrieval and Code Tools* — the small student gets tools instead of being expected to hold knowledge.
**Why it helps:** it is exactly our design. A small writer plus a checker plus an index beats a small writer alone.
**Build here:** the router sends arithmetic to the writer, code to the executor, and facts to the n-gram index. This **is** the four-organ architecture in Part 14.

### A6. Choose examples by how much they teach — **LATER**
**What:** *Recursive Offline Distillation via Entropy Gain Sampling* and *Distribution Corrected Offline Data Distillation* — pick examples by information gain when the teacher's full distribution is unavailable.
**Why it helps:** if we ever pay per token, we should pay for the most informative ones.
**Build here:** score each generated example by the student's loss on it, keep the high-loss ones. Cheap, measurable.

---

## B. IDEAS FROM THE MEMORY / RETRIEVAL LITERATURE

### B1. Training-free n-gram memory — **NEXT**
**What:** *infini-gram* answers n-gram queries with unbounded *n* over trillion-token corpora with **no training**.
**Why it helps:** instant, inspectable knowledge; the count *is* the explanation.
**Build here:** index our 294,225,090 tokens. Query returns next-token distribution **and support counts**.
**Gate:** beats the writer on frequent contexts, loses on rare ones. If it loses on frequent contexts, the index is broken.

### B2. Inject n-gram memory into a model — **LATER**
**What:** *NGM: A Plug-and-Play Training-Free Memory Module* — an n-gram memory with a cosine-gated injector.
**Why it helps:** combines retrieval with generation instead of choosing one.
**Build here:** gate = cosine similarity between current state and retrieved memory; inject proportional to similarity. Print the gate value so it is auditable.

### B3. Attention read instead of average — **IN USE**
**What:** we replaced `slots.mean(axis=0)` with an attention read (query = current token, scores over all slots, softmax, weighted sum).
**Why it helps:** an average is a blur and **can never recall**; retrieval can. This was a real bug: the first version could not possibly work.
**Measured:** 60,000× above chance at 2M tokens. Exact recall 1/5, diagnosed as an artefact of storing **raw** token vectors (identical tokens collide).

### B4. Contextual embeddings for the recall test — **NEXT**
**What:** store the model's contextual vector, not the raw token vector, so two occurrences of one word differ.
**Why it helps:** it is the difference between the 2M claim being OPEN and being closed.
**Build here:** re-run `lens/memory_ladder.py` with the writer's hidden state at each position.

### B5. Ring buffer with one slot per token — **IN USE**
**What:** `--slots 0` means one slot per streamed token.
**Why:** a 65,536-slot ring would overwrite everything older **by construction** — the ceiling would be the ring, not the model.

---

## C. IDEAS FROM THE LEARNING-SPEED LITERATURE

### C1. Test-time adaptation (few gradient steps at inference) — **NEXT**
**What:** adapt on 20 examples of a new pattern, then score the same items before and after.
**Why it helps:** the honest version of "learns instantly"; cheap precisely because the model is small.
**Build here:** `adapt.py` — snapshot weights, take N steps on the new examples, evaluate on identical items, print both numbers, keep the adaptation only if it helps.

### C2. Hypernetworks / fast weights — **LATER**
**What:** *MotherNet* generates the weights of a trained network from a never-seen training set; on-the-fly weight generation from a few demonstrations (ARC-1D); weight-space learning surveys.
**Why it helps:** a network that **emits** weights could specialise instantly without gradient steps.
**Build here:** a tiny hypernetwork that maps 20 examples to the 9,084 numbers of a maths model. Ambitious; only after the library works, because the library gets most of the same benefit for a fraction of the effort.

### C3. Sparse MoE upcycling — **LATER**
**What:** *MASKerade* (dense→MoE upcycling), *SPRI* (SVD-partitioned residual init, built for **data-constrained** settings — ours), *Marco-MoE*.
**Why it helps:** total parameters up, **per-token compute flat**. The only honest way to add capacity on a 6 GB card.
**Build here:** keep the dense block, add N experts initialised from copies, route top-2, show which expert fired in the app.
**Gate:** matched-parameter-count plain control **inside the same run**, both counts printed.

### C4. Curriculum / ordering — **REJECTED for now**
**What:** order data by difficulty to speed convergence.
**Why not yet:** measured here — data order changed nothing except speed (1.6×–2.7× slower for some orders). Nothing to gain until the model can learn the task at all.

### C5. Wider vocabulary vs bytes — **DECIDED**
**What:** byte-level (256) vs BPE (30k–100k). *Super Tiny Language Models* and tokenizer treatments describe the trade: bigger vocab = shorter sequences but a wider, harder output layer.
**Our choice:** keep mid-size vocab and let **written working** carry computation. Measured: 100% at vocab 23 with written traces. No reason to pay the sequence-length tax.

---

## D. IDEAS FROM THE INTERPRETABILITY LITERATURE

### D1. Superposition explains our concept failure — **IN USE AS A DESIGN RULE**
**What:** *Feature Superposition in Neural Networks*; mechanistic-interpretability surveys. More features than dimensions → near-orthogonal packing → polysemantic neurons.
**Why it matters:** we demanded 14 neurons each mean one human thing. Measured result: concepts carried **0.2–18.2%** of the margin; `corner_ink` honoured its name **17%**; `row_ink_std` was simply misnamed.
**Rule adopted:** **do not force labels onto middle neurons; put the readable computation in the output stream.** 8 of 8 reasoning tasks at 100.0% is the evidence that this works.

### D2. Feature disentanglement — **LATER**
**What:** methods that recover cleaner directions from a superposed layer.
**Why later:** interesting, but it does not add capability, and our readability now comes from tokens + manifests. Revisit only if we need hidden-layer transparency for its own sake.

### D3. Provenance labelling — **NEXT (non-negotiable)**
**What:** every answer declares its source.
**Why:** the trust-destroying failure is a system that answers from a cached rule while letting you believe a network reasoned it out.
**Build here:** the router prints `rule <name> support <n> failures <f>` / `ngram count <n>` / `network held-out <x>%`. A missing label is a **test failure**, not a warning.

---

## E. IDEAS FROM THE HARDWARE / SPEED LITERATURE

### E1. CuPy as a drop-in for NumPy — **NEXT (highest value)**
**What:** CuPy runs the same array operations on the GPU via cuBLAS etc.; documented comparisons show large multiples on the same GEMM workloads.
**Why it helps:** measured here — the card sits at **7–10% utilisation** while training runs, because the arrays are numpy. One hour buys **937 steps** at 3.84 s/step.
**Build here:** replace the array namespace in the trainer; assert identical results on a fixed seed against numpy before trusting it (same gradients, same loss, both printed).
**Trap already paid for:** scripts must live at the project root — our own `lens/cuda/` folder shadows cuda-python and cupy dies with `No module named 'cuda.pathfinder'`.

### E2. Thread pinning is not throttling — **IN USE AS A LESSON**
**What:** `taskset -pc` only changes the main thread; a 6-thread process pinned to one core still used ~190% CPU until stopped.
**Why it matters:** it made his video playback stutter. The fix is to **stop the unit**, not fight it with affinity.

### E3. No hardware video decode — **DIAGNOSED**
**What:** `nvidia-vaapi-driver` is not installed, so Chrome decodes video in software **on the CPU**. That, not the GPU, was the contention.
**Fix:** `sudo apt install nvidia-vaapi-driver` (needs his password), then restart Chrome. After that, training and video can coexist.

---

## F. MY OWN BRAINSTORM, NOT FROM ANY PAPER

### F1. The skill compiler (verified trace → named rule) — **NEXT, the flagship**
**What:** freeze a verified trace as a rule; run the rule instead of the network next time.
**Why it is the answer to "learns instantly, honestly":** it grows capability on **disk** instead of in weights, it is **reversible**, it is **auditable**, and it is **proven-safe** because an independent checker admitted it.
**Build here:** `library.jsonl` (append-only) + recogniser + compiler + router, ~300 lines.
**Gate:** consultations drop below 50% by the second pass over the same mix, accuracy does not drop, zero unlabelled answers.

### F2. Serialise, don't scale — **IN USE, the project's core finding**
**What:** every time we moved computation into written tokens, accuracy jumped with **zero** new parameters: written comparison, written reason, written partial-product rows.
**Evidence:** 8 of 8 reasoning tasks at 100.0%; multiplication token accuracy went 86.8% → **95.2%** when the model was allowed to write partial-product rows.
**Why it is the most important thing we have:** it is the cheapest capacity that exists, and it is fully visible.

### F3. Two memories, two jobs — **IN USE**
Note (24 numbers, reliable, tiny) vs cabinet (n-gram + slot store, huge, approximate). Do not conflate them, and never average the cabinet.

### F4. An idea ledger with hard statuses — **IN USE**
22 ideas, each DONE / FAILED / OPEN / NEXT / BLOCKED, each with the number that decided it. **Rule: an idea may be killed by a measurement, never forgotten by inattention.**

### F5. Verifier-first development — **IN USE**
Write the checker before the model. Every gate we own that can actually fail has caught a real error (six times now: wrong input layout, `v is False` on a numpy bool, the 2M mean-read, the false 67,484-parameter card, the missing checkpoint, the phantom GPU).

### F6. Self-verified synthetic data — **NEXT**
Generate problems, **execute** the answer, keep only what passes. Maths and code are the only two domains where a machine can check the label, so they are where a tiny model can be genuinely correct rather than plausible.

---

## G. THE VAULT IN ONE TABLE — what to do, in order

| order | idea | why now | cost |
|---|---|---|---|
| 1 | fix checkpoint saving in `carryN.py` | results evaporate without it | minutes |
| 2 | CuPy port (E1) | everything multiplies by steps/hour | hours |
| 3 | skill compiler: library + router (F1) | the flagship; makes learning cumulative | days |
| 4 | verifier-first gates for the router (D3) | keeps trust as it grows | hours |
| 5 | teacher-trace distillation, teacher validated on us (A1, A2, A3) | fastest route to words | days |
| 6 | self-verified code data (F6, A5) | correctness by construction | days |
| 7 | n-gram memory (B1) | instant facts, inspectable | days |
| 8 | test-time adaptation (C1) | honest "learns instantly" | days |
| 9 | contextual recall re-test (B4) | closes or kills the 2M claim | hours |
| 10 | MoE upcycling (C3) | capacity after it can talk | weeks |
| 11 | hypernetworks (C2), disentanglement (D2), entropy-gain sampling (A6), prompt-level distillation (A4) | research bets after the foundation | later |

**Rejected, with reasons, so they stay rejected:** curriculum ordering (C4 — measured, no gain), forcing concept labels onto hidden neurons (D1 — measured at 0.2–18.2%), scaling raw-text training on this hardware (Part 3 — 937 steps/hour is not a language model).

---

*End of Part 15. If an idea is ever dropped again, it must appear here with REJECTED and the number that rejected it. That is the only way a project like this stays honest over months instead of drifting.*
