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
