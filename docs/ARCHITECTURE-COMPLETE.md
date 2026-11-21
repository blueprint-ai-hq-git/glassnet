# THE COMPLETE ARCHITECTURE — all layers, defined before any training

**Written 2026-11-21 11:00. Rule for this phase, set by the owner:** finish and certify **every layer** first, then train
once. Nothing gets added to a model that has already been trained. Every layer below must reach **100%**: implemented,
named, readable, and certified by its own test. A layer that is not certified is marked `HANGING` and blocks training.

**Readability target: 100%.** For each layer the requirement is the same: every tensor has a name, the layer's output can be
read as words by a human, and its live decision can be printed for a specific input. "Readable in principle" does not count.

**Speed target: 10x faster training**, defined so it can be measured or failed: reach a fixed held-out accuracy in **one tenth
the steps** of the current baseline, on 3 paired seeds. A number is only accepted with its subject, step count and log file.

---

## Layer stack, top to bottom

### L0 · Input — tokens + position
- **What it does:** turns token ids into vectors, plus a learned position per slot.
- **Readable as:** the factored form `E = A @ B` (rank r) is inspectable: `A` is a token-to-concept table, `B` a
  concept-to-vector table. Every row keeps a token name.
- **Params:** factored **454,336** total model / full table **836,352** (measured: 46% saved, accuracy delta **-0.10**).
- **State:** `CERTIFIED` (accuracy reproduced from published bytes).
- **Hanging:** nothing.

### L1 · Memory — readable window bank
- **What it does:** holds recent real tokens so the model can read them back without decoding; slot age is explicit.
- **Readable as:** the bank stores **actual tokens**, so a human reads exactly what the model reads. No latent slots.
- **Params:** age key **1,024** (0.06% of the model).
- **State:** `CERTIFIED AS A MECHANISM` (gradient **4.334e-10**, batched == loop at **1e-16**, no slot collapse, age key
  **1.713e-09**, zeroed key a bit-exact no-op).
- **HANGING:** on **real text** it did not pay: bank K=8 **16.57%** vs K=0 **16.08%**, delta **+0.49** against a **+1.0**
  bar. It works but it does not earn its place yet. **Must be fixed inside this architecture, not after training.**

### L2 · Compute core — our own blocks
- **What it does:** multi-head causal attention + MLP + residuals + LayerNorm, with our own KV cache.
- **Readable as:** **544 parameters, every one named**; attention rows can be printed per head per token.
- **State:** `CERTIFIED` — forward vs hand reference **4.441e-16**, KV-cache equivalence **1.192e-07**, LayerNorm by hand
  **0.000e+00**; backward worst relative **8.815e-07**, input gradient **2.650e-09**, and after today's head hook the
  certification still passes at **4.633e-07**.
- **Hanging:** nothing.

### L3 · Salience — "what is important and what is not"  ← **NEW, BUILT TODAY**
- **What it does:** gives every token an importance score in [0,1] from the hidden state: how much this token is likely to
  change the answer. That is the piece that lets the model decide what to attend to, what to spend learning on, and what to
  ignore as noise.
- **Readable as:** one named vector `s` and one bias; the score is `sigmoid(h · s + b)`; the model can print "token 7
  mattered, token 2 did not" with the numbers.
- **Ground truth, not opinion:** importance is measured **by ablation** — remove a token, see how far the answer moves. The
  layer is then asked to predict that, so "knows what matters" is checkable against a real measurement.
- **Certificate:** AUROC(predicted importance, ablation-important tokens) **>= 0.90** on a probe where the important
  positions are known, plus its own gradient check.
- **State:** see `lens/salience.py`.

### L4 · Concepts — named, human words
- **What it does:** middle neurons that mean something ("has loop", "bright top region", "mentions a request").
- **Readable as:** each concept has a human name and an exact documented computation.
- **State:** `CERTIFIED` on the image line — **81.95% +- 0.53** at **10,166 parameters**, **1 of 12 concepts mislabelled**,
  `explain()` causal (**346.7%** of the margin from the top-2 named rules vs **10.8%** random).
- **HANGING:** in the chat model the concept layer answers by **cancellation** (17 of 36 supply margin, 19 oppose; top-8 supply
  **68.7%** against an 80% bar). **Must be fixed inside this architecture.**

### L5 · Self-assessment — thinking about its own answer  ← **BUILT TODAY**
- **What it does:** beside every answer the model outputs "how likely am I to be right", so it can catch itself.
- **Readable as:** a single score per answer position, printed with the answer.
- **State:** implemented, head **33 params (0.368% of the model)**, gradient through the same LayerNorm as the answer.
  Smoke at 200 steps: head AUROC **0.9119** vs the trivial max-softmax baseline **0.9457** — **the head ranked well and still
  lost**, so beating the free baseline is the gate, not "does it work".
- **Gate running now:** 3 seeds x 2 arms.

### L6 · Answer — tied output
- **What it does:** reads the answer off the same table used for input, so output words and input words are the same
  objects. No hidden extra matrix.
- **State:** `CERTIFIED` — **836,352 parameters in 24 named tensors**, held-out **12.32%** against a **4.08%** matched
  constant (**+8.24**).

---

## What "100%" means here, per layer

| requirement | how it is judged |
|---|---|
| implemented | the file exists and runs end to end |
| named | every tensor and every layer has a name a human can read |
| readable | the layer's live decision can be printed for a specific input, not just described |
| certified | its own test prints a number and passes, with the number in the log |
| not hanging | no item in the layer is marked HANGING |

**Training does not start until L1, L3 and L4 stop being HANGING.** That is the owner's order and it is the right one: a
feature added to a trained model cannot be told apart from the damage it does.

---

## The one thing in this plan that is not a layer

**Generalisation is not a layer, it is a property.** Measured: held-out **36.72%** against train **53.96%** (17.2-point gap),
more data **+1.45**, more capacity **+0.27 +- 0.31**. Two layers above are aimed exactly at it — L3 salience (learn what
matters, not every pixel of every pair) and L5 self-assessment (notice when unsure). If neither moves it, the next
pre-registered change is structural: a loop over output digits.

---

## Order of work from here (his rule: layers first)

1. **L3 salience** — build + certify (in progress today).
2. **L1 memory** — fix the reason it does not pay, inside the architecture.
3. **L4 concepts** — fix the cancellation so concepts carry the decision rather than cancelling.
4. **L5 self-assessment** — finish its gate; if it cannot beat the free baseline, close it honestly instead of patching.
5. **Then train once**, with the 10x-speed gate and the honest benchmark against the 4.08% constant, the 12.32% line and the
   81.95% readable image model.
