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
