# How to make it talk, code, and learn fast - research and plan
Written 2026-11-23 while he was still awake. Every claim is labelled: MEASURED means it happened in this project with a file to show it;
LITERATURE means it is a published result I did not reproduce here.

## The honest starting point
MEASURED: maths converges to 100.0% held-out in 75 seconds at 9,084 parameters, because the task has 23 tokens and one rule.
MEASURED: English has never completed a training run. The 12,002-token vocabulary next-token objective over 294M tokens is a different
problem class, and on a CPU-bound numpy backend it does not converge in an afternoon.
MEASURED: attached concept layers do NOT carry the answer (concept route 4.2-21.6% vs direct 64.4-81.6%; concept share of the margin
0.2-18.2%). So "teach it concepts and it learns faster" is contradicted by our own data.
MEASURED: the model WRITING its reason as output tokens is exact - 8 of 8 tasks at 100.0%, including a trigger word drawn from the
same id pool as the decoys.
MEASURED: 250,000-token documents at flat 562 MB memory, 24-number state, GPU path works (cupy), only 7-10% GPU utilisation because
GlassLM is numpy.

## The key realisation about "learning fast"
Training on raw next-token text is the SLOWEST way to teach a small model, because most tokens carry almost no signal. Three literature
results point at much faster routes, and all three are legal for us:

1. LITERATURE - distilling REASONING TRACES beats distilling answers. Several 2026 works (agent-into-small-model distillation with
   retrieval and code tools; back-translated tool traces; offline distillation with entropy-gain sampling) show that the student learns
   from the teacher's step-by-step chain, not the final output. We already have the receiving end built: our models emit reasoning as
   tokens by construction.
2. LITERATURE - TRAINING-FREE n-gram memory. infini-gram answers n-gram queries over trillion-token corpora with unbounded n and no
   training, and NGM shows an n-gram memory module plugging into a model with no training. That is the literal meaning of "learn
   instantly": knowledge that never passes through gradient descent.
3. MEASURED here - SELF-VERIFIED data. Arithmetic and code are the only two domains where the label can be checked by a machine. Our
   maths pipeline already refuses to train when a trace does not rebuild real arithmetic, and it re-scores before export. Code has the
   same property: run it, keep it if it passes. A dataset that is 100% correct by construction removes the single biggest tax on
   learning speed.

## Plan, ordered by measured-or-expected gain per hour of work

### 1. GPU port of GlassLM (highest value, lowest risk)
MEASURED: our GPU is at 7-10% utilisation because the training loop is numpy. Moving the matmuls to cupy is not a research question,
it is plumbing, and lens.Net already proves the device switch works.
Expected: the same wall time buys roughly an order of magnitude more gradient steps. This single change moves everything else.

### 2. Distillation with reasoning traces, from DeepSeek V4 (legal: MIT open weights)
The teacher family is DeepSeek V4 Flash/Pro, MIT-licensed on Hugging Face, reachable through the OpenCode Go API. The pipeline exists
(distill-coder): capture reasoning_content plus content, then LoRA the student on it.
Cost control: prefer ALREADY-PUBLISHED distilled datasets (Apache/MIT, V4 teachers, real think traces) over fresh API calls, so the bill
is zero. That is the same policy he set for training data.
This is the route to fluency and code, not raw-text training on our own.

### 3. Code as self-verified synthetic data
Generate problems, run the code in a sandbox, keep only what passes, then write the trace as [problem][steps][code][test result].
Same shape as the maths pipeline that already works. Two of his four goals (maths, code) are executable-verifiable; that is where a tiny
model can genuinely be correct instead of plausible.

### 4. Written reasoning extended from arithmetic to words
The proven mechanism. For chat: the model writes its short plan as tokens, then the answer. For code: it writes the trace, then the
code. Because the reason is output, a wrong reason forces a wrong answer - which is the property that makes it honest and readable
rather than a post-hoc story.

### 5. Training-free n-gram memory for instant facts (answers "learn instantly")
Build an n-gram index over the 294M-token corpus we already have on disk. Lookup returns next-token distributions with no training at
all. Kept as a separate readable module, it can be queried and inspected, and it gives facts immediately. It is also honest: it is
retrieval, not learning, and should be labelled as such in the app.

### 6. Test-time adaptation (few-step learning on a new pattern)
With a 10-50M parameter model, a handful of gradient steps at inference time fits a new pattern cheaply. That is the closest honest
version of "finds the pattern and learns instantly" - and it is measurable: score before adaptation and after, on the same items.

### 7. Capacity without compute - sparse MoE upcycling
More total parameters, same per-token compute, and the routing is readable (we can show which expert fired). Later, once a base model
talks at all.

## The honest ceiling on this machine
6 GB VRAM, no tensor cores, ~5 GB usable. Realistic from-scratch ceiling: a 20-50M parameter model, well trained. A 1.5B model can be
run, quantized and inspected here, but it cannot be TRAINED here from scratch; it can only be distilled into from a teacher. Both tracks
are worth doing, and they are different products:
  Track A (our architecture, readable): tens of millions of parameters, distilled reasoning, self-verified data, written reasoning.
  Track B (product fluency): distilled 1.5B student quantized to GGUF, running locally, with our per-neuron inspector layered on it.

## Predictions to write BEFORE any run (his rule)
P1: after the GPU port, one hour of training produces at least 5x the steps of one hour today, at the same core count.
P2: a student trained on teacher reasoning traces reaches a lower held-out loss on chat text than the same model trained on raw text for
    the same number of tokens.
P3: a self-verified code dataset produces near-zero label noise, so held-out accuracy tracks training accuracy more closely than on raw
    text.
P4: the n-gram module beats the neural model on next-token accuracy for frequent contexts and loses on rare ones - if it does not, the
    index is wrong, not the idea.
Falsifiers: if P1 fails, the bottleneck is not the device. If P2 fails at matched tokens, distillation is not buying us anything here and
the raw-text line should continue instead.

## What would tell us it is working (not vibes)
- held-out loss on chat text, against the 9.39 random baseline, with the same evaluation chunks
- real-word rate and repetition rate in generated text, with the prompt count stated
- before/after scores for test-time adaptation on the same items
- for maths and code: executed correctness, not similarity to a reference string
