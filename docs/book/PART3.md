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
