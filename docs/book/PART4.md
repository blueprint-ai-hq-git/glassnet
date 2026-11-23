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
